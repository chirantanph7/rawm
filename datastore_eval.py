"""Datastore scaling (RETRO-style): does a bigger memory give a better world model,
with no retraining of anything?

Memory = the first n episodes of train (2000) followed by key_unlabeled (8000
more normal-range episodes; unlabeled, already used only for self-supervised key
training). Heads were trained with memory = train. Test: normal physics.
Each of the 3 set-key seeds is used with its own RA[memory] head.

Usage:  python datastore_eval.py -> results/datastore_eval.json
"""
import json

import numpy as np
import torch

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

SIZES = (500, 1000, 2000, 5000, 10000)
PAIRS = [("checkpoints/setkey.pt", "checkpoints/ra_memory_sk.pt"),
         ("checkpoints/setkey_s1.pt", "checkpoints/ra_memory_k40s1.pt"),
         ("checkpoints/setkey_s2.pt", "checkpoints/ra_memory_k40s2.pt")]

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    pool = [load("data/train.npz"), load("data/key_unlabeled.npz")]
    pool = {k: np.concatenate([d[k] for d in pool]) for k in ("states", "actions", "params")}
    test = load("data/test.npz")
    heads = [(load_key(kp), load_ra(base, hp)) for kp, hp in PAIRS]
    out = {}
    for n in SIZES:
        mem = {k: v[:n] for k, v in pool.items()}
        rows = {"learned": [], "random": [], "oracle": []}
        for key, ra in heads:
            r = run_setting(test, [mem], base, {"memory": ra}, key)["_vs_base"]
            for mode, k in (("learned", "RA[memory]"), ("random", "RA[memory]-random"), ("oracle", "RA[memory]-oracle")):
                rows[mode].append(r[k]["h20_state"]["rel"])
        out[n] = {m: {"per_key_seed": v, "mean": float(np.mean(v))} for m, v in rows.items()}
        print(f"memory {n:5d} episodes: " + "  ".join(
            f"{m} {x['mean']:+.1%} {[round(y * 100, 1) for y in x['per_key_seed']]}" for m, x in out[n].items()), flush=True)
    json.dump(out, open("results/datastore_eval.json", "w"), indent=2)
