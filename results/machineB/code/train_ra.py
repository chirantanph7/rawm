"""Train the retrieval correction head on top of the FROZEN base model.

Variants (--variant): memory | self | both. See ra_inputs().

- The whole base model (encoder, predictor, decoder) is frozen. Only the
  correction head that reads retrieved memories is trained (see RAWorldModel).
- Memory items carry the base model's one-step errors on past transitions.
- The head's last layer is zero-initialized, so at step 0 the model equals the
  base model, and any gain comes from using the retrieved memories.
- Memory = training episodes. Retrieval is leave-one-out: an episode never
  retrieves itself.

Usage:  python train_ra.py [--epochs 15 --m 8 --k 16]  -> checkpoints/wm_ra.pt
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from data import load
from evaluate import load_model
from memory import Memory, load_dynkey
from setkey import load_key
from model import RAWorldModel

T0S = (12, 20, 28, 36, 44)   # rollout start times used for training
VARIANTS = ("memory", "self", "both")


def ra_inputs(variant, mem, eps, self_mem, self_ids, t0, k, n_ev, stage2=True):
    """Build the RA model's inputs for one batch of rollouts starting at t0.

    variant  "memory": long-term memory only (situation kNN + evidence from retrieved episodes)
             "self":   only the current episode's own history before t0 (no retrieval)
             "both":   memory situation kNN + evidence from retrieved episodes AND own history
    eps      (B, m) stage-1 episodes in `mem`; self_ids (B,) episode ids in `self_mem`.
    Returns ctx_fn, evidence (B, N, D) or None, evidence mask.
    """
    ctx_fn, ev, mask = None, [], []
    if variant in ("memory", "both"):
        ctx_fn = mem.ctx_fn(eps, k, stage2=stage2)
        e, m_ = mem.sample_evidence(eps, n_ev)
        ev.append(e); mask.append(m_)
    if variant in ("self", "both"):
        e, m_ = self_mem.sample_evidence(self_ids[:, None], n_ev, t_max=t0)
        ev.append(e); mask.append(m_)
    return ctx_fn, torch.cat(ev, 1), torch.cat(mask, 1)


@torch.no_grad()
def stage1_cache(mem, S, A, t0s, m, exclude=None, mode="dynkey", P=None):
    """Top-m episodes for every (episode, t0) query. Returns {t0: (N, m)}."""
    out = {}
    for t0 in t0s:
        q = mem.query_key(S[:, : t0 + 1], A[:, :t0])
        out[t0], _ = mem.search_episodes(q, m, mode=mode, exclude=exclude, q_params=P)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/wm_core.pt")
    ap.add_argument("--key", choices=["dynkey", "setkey"], default="setkey", help="stage-1 retrieval key")
    ap.add_argument("--key_path", default="checkpoints/setkey.pt")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--variant", choices=VARIANTS, default="both")
    ap.add_argument("--n_ev", type=int, default=64, help="evidence items per source")
    ap.add_argument("--m", type=int, default=16, help="stage-1 episodes")
    ap.add_argument("--k", type=int, default=16, help="stage-2 transitions")
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--split", action="store_true", help="separate evidence pooling per source (variant both)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ev_enc", choices=["mean", "attn"], default="mean", help="evidence encoder")
    ap.add_argument("--train_mode", choices=["dynkey", "oracle", "mix"], default="dynkey",
                    help="stage-1 retrieval used while TRAINING the head (oracle uses true physics; mix = 50/50 per batch)")
    ap.add_argument("--data", nargs="+", default=["data/train.npz"], help="episodes for head training (and its memory)")
    ap.add_argument("--out", default="checkpoints/wm_ra.pt")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    base = load_model(args.base)
    ds = [load(p) for p in args.data]
    S = torch.cat([torch.from_numpy(x["states"]) for x in ds])
    A = torch.cat([torch.from_numpy(x["actions"]) for x in ds])
    N, T = A.shape[:2]

    t0 = time.time()
    mem = Memory(ds, load_key(args.key_path) if args.key == "setkey" else load_dynkey(), wm=base)
    P = torch.cat([torch.from_numpy(x["params"]) for x in ds])
    cache = stage1_cache(mem, S, A, T0S, args.m, exclude=torch.arange(N))
    ocache = stage1_cache(mem, S, A, T0S, args.m, exclude=torch.arange(N), mode="oracle", P=P) \
        if args.train_mode != "dynkey" else None
    print(f"memory: {mem.K.shape[0]} indexed windows, stage-1 cache built in {time.time() - t0:.0f}s")

    ra = RAWorldModel(base, mem.item_dim, sources=2 if args.split else 1, ev_enc=args.ev_enc)
    params = [p for p in ra.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    iters = N // args.bs * len(T0S)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * iters)

    for ep in range(args.epochs):
        tot, n = 0.0, 0
        for _ in range(iters):
            t0s = T0S[torch.randint(len(T0S), (1,)).item()]
            b = torch.randperm(N)[: args.bs]
            s, a = S[b, t0s: t0s + args.H + 1], A[b, t0s: t0s + args.H]
            # Self-history evidence comes from the same training episode (leave-one-out
            # only matters for long-term memory, which excludes the episode itself).
            use_o = args.train_mode == "oracle" or (args.train_mode == "mix" and torch.rand(1).item() < 0.5)
            eps = (ocache if use_o else cache)[t0s][b]
            ctx, ev, evm = ra_inputs(args.variant, mem, eps, mem, b, t0s, args.k, args.n_ev)
            preds = ra.rollout(s[:, 0], a, ctx_fn=ctx, evidence=ev, ev_mask=evm)
            with torch.no_grad():
                tgt = ra.target_encoder(s[:, 1:])
            loss = F.mse_loss(preds, tgt)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); n += 1
        print(f"ep {ep:2d} loss={tot / n:.5f} | {time.time() - t0:.0f}s")

    os.makedirs("checkpoints", exist_ok=True)
    head = {k: v for k, v in ra.state_dict().items() if not k.startswith("base.")}
    torch.save({"state_dict": head, "item_dim": mem.item_dim, "sources": ra.sources, "ev_enc": ra.ev_enc, "args": vars(args)}, args.out)
    print("saved", args.out)
