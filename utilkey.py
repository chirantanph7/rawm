"""Utility-supervised retrieval key (REPLUG-style "LM-supervised retrieval",
with the world model in place of the LM).

Higher nDCG (physics-param relevance) did not give a better world model, so here
relevance is defined by what the retrieved episode actually does for prediction:

  1. For each training query (episode e, start time t0), take the top-C
     candidates from the set key (leave-one-out).
  2. Utility label: the frozen RA[memory] head's 16-step latent loss when its
     evidence and situation kNN come from that one candidate only. Lower loss =
     more useful episode. No physics labels used.
  3. Fine-tune the set key so its score distribution over the C candidates
     matches softmax(-standardized loss / beta) (KL), plus the original
     self-supervised InfoNCE at a small weight to keep the space from drifting.

Usage:  python utilkey.py [--C 32 --epochs 10]   -> checkpoints/utilkey.pt
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from data import load
from dynkey import informative
from eval_ra import load_ra
from evaluate import load_model
from memory import Memory, all_windows, param_dist
from setkey import load_key
from train_ra import ra_inputs, stage1_cache

T0S = (12, 20, 28, 36, 44)


@torch.no_grad()
def utility_labels(ra, mem, S, A, cand, H, k, n_ev, bs=2048):
    """cand: {t0: (N, C)} -> {t0: (N, C)} latent rollout loss using one candidate as memory."""
    out = {}
    for t0, c in cand.items():
        N, C = c.shape
        e = torch.arange(N)[:, None].expand(N, C).reshape(-1)
        cc = c.reshape(-1)
        L = torch.empty(len(e))
        for i in range(0, len(e), bs):
            b, eps = e[i:i + bs], cc[i:i + bs, None]
            s, a = S[b, t0:t0 + H + 1], A[b, t0:t0 + H]
            ctx, ev, evm = ra_inputs("memory", mem, eps, None, None, t0, k, n_ev)
            pred = ra.rollout(s[:, 0], a, ctx_fn=ctx, evidence=ev, ev_mask=evm)
            L[i:i + bs] = ((pred - ra.target_encoder(s[:, 1:])) ** 2).mean((1, 2))
        out[t0] = L.view(N, C)
    return out


def spearman(x, y):
    rx, ry = x.argsort(-1).argsort(-1).float(), y.argsort(-1).argsort(-1).float()
    rx, ry = rx - rx.mean(-1, keepdim=True), ry - ry.mean(-1, keepdim=True)
    return ((rx * ry).sum(-1) / (rx.norm(dim=-1) * ry.norm(dim=-1) + 1e-9)).mean().item()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", default="checkpoints/setkey.pt")
    ap.add_argument("--head", default="checkpoints/ra_memory_sk.pt")
    ap.add_argument("--C", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--beta", type=float, default=0.5, help="target temperature on standardized loss")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--w_nce", type=float, default=0.1)
    ap.add_argument("--out", default="checkpoints/utilkey.pt")
    args = ap.parse_args()
    torch.manual_seed(0)

    base = load_model("checkpoints/wm_core.pt")
    ra, ra_args = load_ra(base, args.head)
    key = load_key(args.key)
    d = load("data/train.npz")
    S, A, P = (torch.from_numpy(d[k]) for k in ("states", "actions", "params"))
    N = len(S)
    t_start = time.time()
    mem = Memory([d], key, wm=base)
    cand = stage1_cache(mem, S, A, T0S, args.C, exclude=torch.arange(N))
    labels = utility_labels(ra, mem, S, A, cand, ra_args["H"], ra_args["k"], ra_args["n_ev"])
    for t0 in T0S:
        pd = param_dist(P[:, None], P[cand[t0]])
        print(f"t0={t0}: Spearman(utility loss, param distance) = {spearman(labels[t0], pd):+.3f}, "
              f"(loss, key rank) = {spearman(labels[t0], torch.arange(args.C).float().expand(N, -1)):+.3f}")
    print(f"labels done in {time.time() - t_start:.0f}s", flush=True)

    Sw_all, Aw_all = all_windows(S, A)
    info = informative(Sw_all)
    ends = torch.arange(Sw_all.shape[1]) + (Sw_all.shape[2] - 1)          # window end times
    opt = torch.optim.AdamW(key.parameters(), lr=args.lr, weight_decay=1e-4)
    iters = N // args.bs * len(T0S)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * iters)
    key.train()
    for ep in range(args.epochs):
        tot_kl, tot_nce, agree = 0.0, 0.0, 0.0
        for _ in range(iters):
            t0 = T0S[torch.randint(len(T0S), (1,)).item()]
            b = torch.randperm(N)[:args.bs]
            qmask = info[b] & (ends[None] <= t0)
            ok = qmask.any(1)
            b, qmask = b[ok], qmask[ok]
            c = cand[t0][b]                                                   # B, C
            q = key.pool(key(Sw_all[b], Aw_all[b]), qmask)                    # B, D
            h = key(Sw_all[c].flatten(0, 1), Aw_all[c].flatten(0, 1))         # B*C, R, h
            dvec = key.pool(h, info[c].flatten(0, 1)).view(len(b), args.C, -1)
            logits = (q[:, None] * dvec).sum(-1) / args.tau
            L = labels[t0][b]
            target = F.softmax(-(L - L.mean(1, keepdim=True)) / (L.std(1, keepdim=True) + 1e-9) / args.beta, -1)
            kl = F.kl_div(F.log_softmax(logits, -1), target, reduction="batchmean")
            # Self-supervised regularizer: query view vs rest of the same episode.
            own = key.pool(key(Sw_all[b], Aw_all[b]), info[b] & (ends[None] - 8 >= t0))
            has = (info[b] & (ends[None] - 8 >= t0)).any(1)
            nl = (q[has] @ own[has].T) / args.tau
            nce = F.cross_entropy(nl, torch.arange(has.sum()))
            loss = kl + args.w_nce * nce
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot_kl += kl.item(); tot_nce += nce.item()
            agree += (logits.argmax(1) == L.argmin(1)).float().mean().item()
        print(f"ep {ep} kl={tot_kl / iters:.4f} nce={tot_nce / iters:.3f} "
              f"top1-agrees-with-best-utility={agree / iters:.3f} | {time.time() - t_start:.0f}s", flush=True)

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(key.state_dict(), args.out)
    print("saved", args.out)
