"""Contrastive "dynamics key" encoder: the query/document encoder for stage-1 retrieval.

Maps a short history window of motion to a unit vector that should capture
*how this world behaves* (its hidden physics), not *where things are*.

Self-supervised, no physics labels: two windows from the same episode (same
hidden physics) are positives, windows from other episodes in the batch are
negatives (InfoNCE, as in dense retrievers like DPR / Contriever). Positives are
taken >= GAP steps apart and the features are translation-invariant, so the
encoder can't match windows by position alone.

Usage:  python dynkey.py [--epochs 40]   -> checkpoints/dynkey.pt
"""
import argparse
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import load
from model import mlp

HIST = 8   # history window length (transitions)
GAP = 6    # min separation between the two positive windows
FEAT = 15  # per-step feature size
MOVING = 0.01  # object speed (normalized) above which it counts as moving


def step_features(S, A):
    """S: (..., h+1, 8) states, A: (..., h, 2) actions -> (..., h, FEAT).

    Translation-invariant on purpose: no absolute positions, which would let
    the encoder match windows of the same episode by where a resting object
    sits instead of by how the world behaves.
    """
    s, s1 = S[..., :-1, :], S[..., 1:, :]
    ov, ov1 = s[..., 6:8], s1[..., 6:8]
    speed, speed1 = ov.norm(dim=-1, keepdim=True), ov1.norm(dim=-1, keepdim=True)
    # Speed decay ratio: equals exp(-friction*dt) while the object slides freely.
    ratio = torch.where(speed > MOVING, (speed1 / speed.clamp(min=1e-6)).clamp(0, 2), torch.ones_like(speed))
    rel = s[..., 4:6] - s[..., 0:2]
    gap = rel.norm(dim=-1, keepdim=True)  # center distance, small => contact
    return torch.cat([ov, speed, ratio, ov1 - ov, s[..., 2:4], s1[..., 2:4] - s[..., 2:4], A, rel, gap], -1)


def informative(S_win):
    """A window carries physics information only if the object moves in at
    least half of its steps. S_win: (..., HIST+1, 8) -> bool (...)."""
    return (S_win[..., :-1, 6:8].norm(dim=-1) > MOVING).float().mean(-1) >= 0.5


class DynKey(nn.Module):
    def __init__(self, dim=32, hidden=256):
        super().__init__()
        self.dim = dim
        self.net = mlp(HIST * FEAT, hidden, dim)
        self.register_buffer("mu", torch.zeros(FEAT))
        self.register_buffer("sd", torch.ones(FEAT))

    def forward(self, S, A):
        f = (step_features(S, A) - self.mu) / self.sd
        return F.normalize(self.net(f.flatten(-2)), dim=-1)


def history_windows(S, A, t):
    """Windows ending at time t (exclusive of the future): states t-HIST..t, actions t-HIST..t-1."""
    return S[:, t - HIST:t + 1], A[:, t - HIST:t]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--iters", type=int, default=200, help="batches per epoch")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--out", default="checkpoints/dynkey.pt")
    args = ap.parse_args()
    torch.manual_seed(0)

    d = load("data/train.npz")
    S, A = torch.from_numpy(d["states"]), torch.from_numpy(d["actions"])
    N, T = A.shape[:2]
    # Positive pairs: two informative windows of the same episode, >= GAP apart.
    ends = torch.arange(HIST, T + 1)
    ar0 = torch.arange(HIST + 1)
    info = informative(S[:, ends[:, None] - HIST + ar0])            # N, R
    pairs = []
    for e in range(N):
        ts = ends[info[e]].tolist()
        pairs += [(e, a, b) for a in ts for b in ts if b - a >= GAP]
    pairs = torch.tensor(pairs)
    pair_ep = pairs[:, 0]
    eps_ok = pair_ep.unique()
    print(f"informative windows: {info.float().mean():.2f}, episodes with pairs: {len(eps_ok)}/{N}")

    cnt = torch.bincount(pair_ep, minlength=N)
    lo = torch.cumsum(cnt, 0) - cnt  # pairs are grouped by episode (built in order)

    def sample_pairs(bs):
        # one pair per distinct episode so in-batch negatives are true negatives
        e = eps_ok[torch.randperm(len(eps_ok))[:bs]]
        r = pairs[lo[e] + (torch.rand(len(e)) * cnt[e]).long()]
        swap = torch.rand(len(e)) < 0.5
        t1, t2 = torch.where(swap, r[:, 2], r[:, 1]), torch.where(swap, r[:, 1], r[:, 2])
        return r[:, 0], t1, t2

    model = DynKey()
    with torch.no_grad():
        f = step_features(S, A)
        model.mu.copy_(f.mean((0, 1))); model.sd.copy_(f.std((0, 1)) + 1e-6)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * args.iters)

    t0 = time.time()
    for ep in range(args.epochs):
        tot, acc = 0.0, 0.0
        for _ in range(args.iters):
            eps, t1, t2 = sample_pairs(args.bs)
            ar = torch.arange(HIST + 1)
            Sa = S[eps[:, None], t1[:, None] - HIST + ar]
            Aa = A[eps[:, None], t1[:, None] - HIST + ar[:-1]]
            Sb = S[eps[:, None], t2[:, None] - HIST + ar]
            Ab = A[eps[:, None], t2[:, None] - HIST + ar[:-1]]
            qa, qb = model(Sa, Aa), model(Sb, Ab)
            logits = qa @ qb.T / args.tau
            lbl = torch.arange(len(eps))
            loss = (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); acc += (logits.argmax(1) == lbl).float().mean().item()
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"ep {ep:2d} infonce={tot / args.iters:.3f} in-batch top1={acc / args.iters:.3f} | {time.time() - t0:.0f}s")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)
