"""Set-level dynamics key: one vector per *set* of history windows.

The window key (dynkey.py) is trained to match single windows, but stage 1
actually compares a whole history (many windows) with a whole episode. A
single window says little about the physics (probe R^2 0.2-0.65), so this key
learns to pool evidence across windows (DeepSets: per-window MLP, masked mean,
MLP head) and is trained on the task stage 1 really does:

    view A  a small random subset of informative windows from the *early* part
            of an episode (like a query: a short history so far)
    view B  the informative windows from the *rest* of that episode (like a
            document: a whole stored episode)

The two views share no transitions. InfoNCE with in-batch negatives, still no
physics labels. Also:
  - D4 augmentation (90-degree rotations and reflections, applied to each view
    independently): the physics is isotropic, so the key should be too.
  - 8000 extra unlabeled normal-range episodes (data/key_unlabeled.npz):
    the key is self-supervised, so more unlabeled experience is fair game.

Retrieval: query embedding . episode embedding (one dense vector per episode).

Usage:  python setkey.py [--epochs 40]   -> checkpoints/setkey.pt
"""
import argparse
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import load
from dynkey import FEAT, HIST, informative, step_features
from memory import all_windows
from model import mlp


class SetKey(nn.Module):
    def __init__(self, dim=32, hidden=256, h_dim=128, attn=False):
        super().__init__()
        self.dim = dim
        self.phi = mlp(HIST * FEAT, hidden, h_dim)
        if attn:
            # Pooling by multihead attention (Set Transformer PMA): 4 learned seeds
            # attend over the windows, so informative windows can be weighted up.
            self.seeds = nn.Parameter(torch.randn(4, h_dim) * 0.02)
            self.att = nn.MultiheadAttention(h_dim, 4, batch_first=True)
            self.rho = mlp(h_dim * 5, hidden, dim)
        else:
            self.att = None
            self.rho = mlp(h_dim, hidden, dim)
        self.register_buffer("mu", torch.zeros(FEAT))
        self.register_buffer("sd", torch.ones(FEAT))

    def forward(self, S, A):
        """Per-window representations (not yet pooled): (..., h_dim)."""
        f = (step_features(S, A) - self.mu) / self.sd
        return self.phi(f.flatten(-2))

    def pool(self, h, mask):
        """h: (B, W, h_dim), mask: (B, W) -> unit vectors (B, dim)."""
        m = mask.float()[..., None]
        mean = (h * m).sum(-2) / m.sum(-2).clamp(min=1)
        if self.att is None:
            return F.normalize(self.rho(mean), dim=-1)
        lead = h.shape[:-2]
        hf, mf = h.reshape(-1, *h.shape[-2:]), mask.reshape(-1, mask.shape[-1])
        empty = ~mf.any(1)
        mf = mf | empty[:, None]                        # avoid all-masked rows (NaN)
        q = self.seeds.expand(len(hf), -1, -1)
        out, _ = self.att(q, hf, hf, key_padding_mask=~mf)
        out = out.masked_fill(empty[:, None, None], 0).reshape(*lead, -1)
        return F.normalize(self.rho(torch.cat([mean, out], -1)), dim=-1)


# D4 group acting on 2-D vectors: 4 rotations x optional reflection.
_R = torch.tensor([[[1., 0.], [0., 1.]], [[0., -1.], [1., 0.]], [[-1., 0.], [0., -1.]], [[0., 1.], [-1., 0.]]])
D4 = torch.cat([_R, _R @ torch.tensor([[1., 0.], [0., -1.]])])


def augment(S, A, g):
    """Apply group element g (B,) to every 2-D vector of states and actions.
    Translation-invariant features make rotating positions about the origin fine."""
    M = D4[g]                                                            # B, 2, 2
    S = torch.einsum("bij,b...kj->b...ki", M, S.unflatten(-1, (4, 2))).flatten(-2)
    A = torch.einsum("bij,b...j->b...i", M, A)
    return S, A


def load_key(path="checkpoints/setkey.pt"):
    sd = torch.load(path)
    k = SetKey(attn="seeds" in sd)
    k.load_state_dict(sd)
    return k.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--max_q", type=int, default=12, help="max windows in the query view")
    ap.add_argument("--data", nargs="+", default=["data/train.npz", "data/key_unlabeled.npz"])
    ap.add_argument("--no_aug", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None, help="start from this key checkpoint (fine-tuning)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--attn", action="store_true", help="attention pooling instead of mean")
    ap.add_argument("--out", default="checkpoints/setkey.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    ds = [load(p) for p in args.data]
    S = torch.cat([torch.from_numpy(d["states"]) for d in ds])
    A = torch.cat([torch.from_numpy(d["actions"]) for d in ds])
    N, T = A.shape[:2]
    ends = torch.arange(HIST, T + 1)                                     # window end times, R of them
    Sw_all, Aw_all = all_windows(S, A)                                   # N, R, HIST+1, 8
    info = informative(Sw_all)                                           # N, R
    print(f"{N} episodes, informative windows {info.float().mean():.2f}")

    model = SetKey(attn=args.attn)
    if args.init:
        model.load_state_dict(torch.load(args.init))   # keep its feature standardization too
    else:
        with torch.no_grad():
            f = step_features(S, A)
            model.mu.copy_(f.mean((0, 1))); model.sd.copy_(f.std((0, 1)) + 1e-6)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * args.iters)

    def views(bs):
        """Sample episodes and a split time; A = <= max_q informative windows ending
        before the split, B = informative windows starting after it."""
        e = torch.randperm(N)[:bs * 2]
        split = torch.randint(HIST + 4, T - HIST - 4, (len(e),))
        mA = info[e] & (ends[None] <= split[:, None])
        mB = info[e] & (ends[None] - HIST >= split[:, None])
        # random subset of size 1..max_q for the query view
        k = torch.randint(1, args.max_q + 1, (len(e), 1))
        rank = torch.where(mA, torch.rand(mA.shape), 2.0).argsort(1).argsort(1)
        mA = mA & (rank < k)
        ok = mA.any(1) & mB.any(1)
        return e[ok][:bs], mA[ok][:bs], mB[ok][:bs]

    t0 = time.time()
    for ep in range(args.epochs):
        tot, acc = 0.0, 0.0
        for _ in range(args.iters):
            e, mA, mB = views(args.bs)
            Sw, Aw = Sw_all[e], Aw_all[e]
            if args.no_aug:
                SA, AA, SB, AB = Sw, Aw, Sw, Aw
            else:
                (SA, AA), (SB, AB) = (augment(Sw, Aw, torch.randint(0, 8, (len(e),))) for _ in range(2))
            qa, qb = model.pool(model(SA, AA), mA), model.pool(model(SB, AB), mB)
            logits = qa @ qb.T / args.tau
            lbl = torch.arange(len(e))
            loss = (F.cross_entropy(logits, lbl) + F.cross_entropy(logits.T, lbl)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); acc += (logits.argmax(1) == lbl).float().mean().item()
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"ep {ep:2d} infonce={tot / args.iters:.3f} in-batch top1={acc / args.iters:.3f} "
                  f"| {time.time() - t0:.0f}s", flush=True)

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print("saved", args.out)
