"""Head-seed variance: is a better retrieval key a better world model once
head-training noise is averaged out? Normal test, memory = train, RA[memory].

Usage:  python seeds_eval.py -> results/seeds_eval.json
"""
import json

import numpy as np

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

KEYS = {  # key name: (key checkpoint, head checkpoints for seeds 0, 1, 2)
    "set key, 40 ep": ("checkpoints/setkey.pt", ["checkpoints/ra_memory_sk.pt", "checkpoints/ra_memory_sk_s1.pt",
                                                 "checkpoints/ra_memory_sk_s2.pt"]),
    "set key, 80 ep": ("checkpoints/setkey_e80.pt", ["checkpoints/ra_memory_e80.pt", "checkpoints/ra_memory_e80_s1.pt",
                                                     "checkpoints/ra_memory_e80_s2.pt"]),
}

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test.npz")
    out = {}
    for name, (kp, heads) in KEYS.items():
        key = load_key(kp)
        rows = {"learned": [], "random": [], "oracle": []}
        for h in heads:
            r = run_setting(test, [train], base, {"memory": load_ra(base, h)}, key)["_vs_base"]
            for mode, k in (("learned", "RA[memory]"), ("random", "RA[memory]-random"), ("oracle", "RA[memory]-oracle")):
                rows[mode].append(r[k]["h20_state"]["rel"])
        out[name] = {m: {"per_seed": v, "mean": float(np.mean(v)), "std": float(np.std(v))} for m, v in rows.items()}
        print(name, {m: f"{x['mean']:+.1%} ± {x['std']:.1%}  {[round(y * 100, 1) for y in x['per_seed']]}"
                     for m, x in out[name].items()}, flush=True)
    json.dump(out, open("results/seeds_eval.json", "w"), indent=2)
