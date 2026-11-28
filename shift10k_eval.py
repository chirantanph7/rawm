"""Unseen (shifted) physics with the data-rich heads (trained on 10k normal episodes).
Query: data/shifted_big.npz (2000 episodes). Memory: train (+0) or train + 300 shifted_memory
episodes (+300, insertion only, no gradient steps). Compared with the 2k-trained final head.

Usage:  python shift10k_eval.py -> results/shift10k_eval.json
"""
import json

import numpy as np

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

RUNS = [("head 10k, key s0", "checkpoints/setkey.pt", "checkpoints/ra_memory_10k_s0.pt"),
        ("head 10k, key s1", "checkpoints/setkey_s1.pt", "checkpoints/ra_memory_10k_s1.pt"),
        ("head 2k (final), key s0", "checkpoints/setkey.pt", "checkpoints/ra_memory_long.pt")]

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, q, smem = load("data/train.npz"), load("data/shifted_big.npz"), load("data/shifted_memory.npz")
    out = {}
    for name, kp, hp in RUNS:
        for n in (0, 300):
            mems = [train] + ([{k: v[:n] for k, v in smem.items()}] if n else [])
            r = run_setting(q, mems, base, {"memory": load_ra(base, hp)}, load_key(kp))
            res = {m: {h: r["_vs_base"][k][f"h{h}_state"] for h in (10, 20)}
                   for m, k in (("learned", "RA[memory]"), ("random", "RA[memory]-random"), ("oracle", "RA[memory]-oracle"))}
            res["frac_new"] = r["_frac_retrieved_from_new_experience"]
            out[f"{name} | +{n}"] = res
            print(f"{name:24s} +{n:3d}  picks-from-new {res['frac_new']:.0%}  " + "  ".join(
                f"{m} h10 {x[10]['rel']:+.1%} h20 {x[20]['rel']:+.1%} [{x[20]['ci95'][0]:+.1%}, {x[20]['ci95'][1]:+.1%}]"
                for m, x in res.items() if m != "frac_new"), flush=True)
    json.dump(out, open("results/shift10k_eval.json", "w"), indent=2)
