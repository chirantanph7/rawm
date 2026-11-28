"""Train the base (no-retrieval) JEPA world model.

Usage:  python train.py [--epochs 30 --H 8 --out checkpoints/wm_base.pt]
"""
import argparse
import os
import time

import torch

from data import load, windows
from model import WorldModel

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--H", type=int, default=8, help="training rollout horizon")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--z", type=int, default=32)
    ap.add_argument("--out", default="checkpoints/wm_base.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/train.npz")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    s, a, _ = windows(load(args.data), args.H)
    vs, va, _ = windows(load("data/test.npz"), args.H)
    print(f"train windows: {len(s)}")

    model = WorldModel(z_dim=args.z)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(s) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=steps)

    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(s))
        agg = {}
        for i in range(len(s) // args.bs):
            b = perm[i * args.bs:(i + 1) * args.bs]
            loss, logs = model.loss(s[b], a[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            model.update_target()
            for k, v in logs.items():
                agg[k] = agg.get(k, 0) + v
        n = len(s) // args.bs
        model.eval()
        with torch.no_grad():
            preds = model.rollout(vs[:4096, 0], va[:4096])
            val = torch.nn.functional.mse_loss(model.decoder(preds), vs[:4096, 1:]).item()
        print(f"ep {ep:2d} " + " ".join(f"{k}={v / n:.4f}" for k, v in agg.items())
              + f" | val state-mse@H={val:.5f} | {time.time() - t0:.0f}s")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "args": vars(args)}, args.out)
    print("saved", args.out)
