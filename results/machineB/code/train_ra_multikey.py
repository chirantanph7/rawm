"""One RA[memory] head trained on stage-1 retrieval from several keys: each batch
uses a randomly chosen key's retrieval. Memory items [z, a, base-error] don't
depend on the key, so only the retrieved episodes differ. At test time the head
can be run with every key's retrieval and the predictions averaged (ens_multikey.py).

Usage: python train_ra_multikey.py --seed 0 --out checkpoints/ra_memory_multikey_s0.pt
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from data import load
from evaluate import load_model
from memory import Memory
from setkey import load_key
from model import RAWorldModel
from train_ra import T0S, ra_inputs, stage1_cache
from ens_eval import KEYS

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--n_ev", type=int, default=64)
    ap.add_argument("--m", type=int, default=16)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    base = load_model("checkpoints/wm_core.pt")
    d = load("data/train.npz")
    S, A = torch.from_numpy(d["states"]), torch.from_numpy(d["actions"])
    N = len(S)
    t0 = time.time()
    mems = [Memory([d], load_key(p), wm=base) for p in KEYS.values()]
    caches = [stage1_cache(m, S, A, T0S, args.m, exclude=torch.arange(N)) for m in mems]
    mem = mems[0]
    print(f"{len(mems)} keys, stage-1 caches built in {time.time() - t0:.0f}s", flush=True)

    ra = RAWorldModel(base, mem.item_dim)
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
            eps = caches[torch.randint(len(caches), (1,)).item()][t0s][b]
            ctx, ev, evm = ra_inputs("memory", mem, eps, mem, b, t0s, args.k, args.n_ev)
            preds = ra.rollout(s[:, 0], a, ctx_fn=ctx, evidence=ev, ev_mask=evm)
            with torch.no_grad():
                tgt = ra.target_encoder(s[:, 1:])
            loss = F.mse_loss(preds, tgt)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item(); n += 1
        print(f"ep {ep:2d} loss={tot / n:.5f} | {time.time() - t0:.0f}s", flush=True)

    head = {k: v for k, v in ra.state_dict().items() if not k.startswith("base.")}
    a_ = dict(vars(args), variant="memory")
    torch.save({"state_dict": head, "item_dim": mem.item_dim, "sources": 1, "ev_enc": "mean", "args": a_}, args.out)
    print("saved", args.out)
