"""Sample efficiency of key adaptation on unseen physics, n ∈ {10, 50, 300} inserted episodes.
For each n, on data/shifted_big.npz (2000 episodes), memory = train + n shifted episodes:
  RA (10k head) + original key            insertion only
  RA (10k head) + key adapted on the n    self-supervised key fine-tuning, no labels, world model frozen
  RA (10k head) + oracle retrieval        upper bound for this memory
  base-FT                                 fine-tune the base predictor on the n episodes (adapt.py recipe)

Usage:  python adaptn_eval.py -> results/adaptn_eval.json
"""
import argparse
import json

import numpy as np

from adapt import finetune_base
from data import load
from eval_ra import bootstrap, load_ra, run_setting
from evaluate import load_model, errors
from setkey import load_key

import torch

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, smem, q = load("data/train.npz"), load("data/shifted_memory.npz"), load("data/shifted_big.npz")
    head = "checkpoints/ra_memory_10k_s0.pt"
    keys = {10: "checkpoints/setkey_adapt10.pt", 50: "checkpoints/setkey_adapt50.pt", 300: "checkpoints/setkey_adapt300.pt"}
    ft_args = argparse.Namespace(steps=300, bs=64, lr=1e-4, H=16)
    S, A = torch.from_numpy(q["states"]), torch.from_numpy(q["actions"])
    out = {}
    for n, kp in keys.items():
        sub = {k: v[:n] for k, v in smem.items()}
        res = {}
        r = run_setting(q, [train, sub], base, {"memory": load_ra(base, head)}, load_key("checkpoints/setkey.pt"))["_vs_base"]
        res["original key"], res["oracle"] = r["RA[memory]"]["h20_state"], r["RA[memory]-oracle"]["h20_state"]
        r = run_setting(q, [train, sub], base, {"memory": load_ra(base, head)}, load_key(kp))["_vs_base"]
        res["adapted key"] = r["RA[memory]"]["h20_state"]
        ft = finetune_base(base, sub, ft_args)
        eb, ef = [], []
        with torch.no_grad():
            for t0 in (12, 24, 36):
                s0, a, true = S[:, t0], A[:, t0:t0 + 20], S[:, t0 + 1:t0 + 21]
                eb.append(((base.decoder(base.rollout(s0, a)) - true) ** 2)[:, -1].mean(1))
                ef.append(((ft.decoder(ft.rollout(s0, a)) - true) ** 2)[:, -1].mean(1))
        res["base-FT"] = bootstrap(torch.cat(eb), torch.cat(ef))
        out[n] = res
        print(f"n={n:3d}  " + "  ".join(f"{k} {v['rel']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]" for k, v in res.items()), flush=True)
    json.dump(out, open("results/adaptn_eval.json", "w"), indent=2)
