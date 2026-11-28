"""Fine-tuning with replay: the standard fix for forgetting. Fine-tune the base predictor on the
n shifted episodes mixed 50/50 with normal train episodes (same steps/lr as base-FT), then score on
both shifted_big and test_big. Compare with base-FT (no replay) and RA + adapted key.

Usage:  python replay_eval.py -> results/replay_eval.json
"""
import argparse
import json

import numpy as np
import torch

from adapt import finetune_base
from data import load
from eval_ra import bootstrap
from evaluate import load_model


def score(base, model, q):
    S, A = torch.from_numpy(q["states"]), torch.from_numpy(q["actions"])
    eb, ef = [], []
    with torch.no_grad():
        for t0 in (12, 24, 36):
            s0, a, true = S[:, t0], A[:, t0:t0 + 20], S[:, t0 + 1:t0 + 21]
            eb.append(((base.decoder(base.rollout(s0, a)) - true) ** 2)[:, -1].mean(1))
            ef.append(((model.decoder(model.rollout(s0, a)) - true) ** 2)[:, -1].mean(1))
    return bootstrap(torch.cat(eb), torch.cat(ef))


if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, smem = load("data/train.npz"), load("data/shifted_memory.npz")
    qs, qn = load("data/shifted_big.npz"), load("data/test_big.npz")
    rng = np.random.default_rng(0)
    out = {}
    for steps in (300, 1000):
        args = argparse.Namespace(steps=steps, bs=64, lr=1e-4, H=16)
        for n in (10, 50, 300):
            sub = {k: smem[k][:n] for k in ("states", "actions", "params")}
            # replay: as many normal episodes as needed for a 50/50 mix (at least n)
            idx = rng.choice(len(train["states"]), size=max(n, 50), replace=False)
            reps = max(1, len(idx) // n)
            mix = {k: np.concatenate([np.repeat(sub[k], reps, 0), train[k][idx]]) for k in sub}
            res = {}
            for name, d in (("base-FT", sub), ("base-FT + replay", mix)):
                ft = finetune_base(base, d, args)
                res[name] = {"shifted": score(base, ft, qs), "normal": score(base, ft, qn)}
            out[f"steps={steps} n={n}"] = res
            print(f"steps={steps:4d} n={n:3d}  " + "  ".join(
                f"{m}: shifted {x['shifted']['rel']:+.1%} normal {x['normal']['rel']:+.1%}" for m, x in res.items()), flush=True)
    json.dump(out, open("results/replay_eval.json", "w"), indent=2)
