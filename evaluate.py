"""Evaluate open-loop prediction error at several horizons.

Compares the JEPA world model against two physics-free baselines:
  - no_change:  s_{t+k} = s_t
  - const_vel:  positions extrapolated with current velocity, velocities held

Reports MSE over the full state and over the object position only (the part
whose motion depends on the hidden physics), on test (normal physics) and
shifted (held-out physics).

Usage:  python evaluate.py [--ckpt checkpoints/wm_base.pt]
"""
import argparse
import json

import torch

from data import load, windows
from model import WorldModel
from sim import ARENA, DT, MAX_SPEED

HORIZONS = (1, 5, 10, 20)
OBJ_POS = slice(4, 6)


def const_vel(s0, H):
    out, s = [], s0.clone()
    for _ in range(H):
        s = s.clone()
        s[:, 0:2] += s[:, 2:4] * MAX_SPEED * DT / ARENA
        s[:, 4:6] += s[:, 6:8] * MAX_SPEED * DT / ARENA
        out.append(s)
    return torch.stack(out, 1)


def errors(pred, true):
    return {
        f"h{h}": {"state": ((pred[:, h - 1] - true[:, h - 1]) ** 2).mean().item(),
                  "obj_pos": ((pred[:, h - 1, OBJ_POS] - true[:, h - 1, OBJ_POS]) ** 2).mean().item()}
        for h in HORIZONS
    }


@torch.no_grad()
def evaluate(model, path, H=max(HORIZONS)):
    s, a, _ = windows(load(path), H)
    s, a = s[::5], a[::5]  # subsample overlapping windows
    true = s[:, 1:]
    preds = model.decoder(model.rollout(s[:, 0], a))
    return {
        "world_model": errors(preds, true),
        "const_vel": errors(const_vel(s[:, 0], H), true),
        "no_change": errors(s[:, :1].expand_as(true), true),
    }


def load_model(ckpt):
    ck = torch.load(ckpt)
    m = WorldModel(z_dim=ck["args"]["z"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/wm_base.pt")
    ap.add_argument("--out", default="results/base_eval.json")
    args = ap.parse_args()
    model = load_model(args.ckpt)
    res = {split: evaluate(model, f"data/{split}.npz") for split in ("test", "shifted")}

    for split, r in res.items():
        print(f"\n== {split} ==   (MSE x1e3, object position | full state)")
        print(f"{'method':12s}" + "".join(f"{'h=' + str(h):>18s}" for h in HORIZONS))
        for m, e in r.items():
            print(f"{m:12s}" + "".join(
                f"{e[f'h{h}']['obj_pos'] * 1e3:9.3f}|{e[f'h{h}']['state'] * 1e3:8.3f}" for h in HORIZONS))

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("\nsaved", args.out)
