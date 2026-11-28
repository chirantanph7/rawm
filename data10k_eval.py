"""Heads trained on 10k episodes (train + 8000 unlabeled; memory = the same 10k, leave-one-out),
evaluated on the 2000-episode test with memory = train (2k) and memory = all 10k.
Reference: final heads trained on 2k, memory 2k: −14.5% ± 1.0 (long_eval.py).

Usage:  python data10k_eval.py -> results/data10k_eval.json
"""
import json

import numpy as np

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

PAIRS = [("checkpoints/setkey.pt", "checkpoints/ra_memory_10k_s0.pt", "checkpoints/ra_memory_long.pt"),
         ("checkpoints/setkey_s1.pt", "checkpoints/ra_memory_10k_s1.pt", "checkpoints/ra_memory_long_k40s1.pt")]

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, unl, test = load("data/train.npz"), load("data/key_unlabeled.npz"), load("data/test_big.npz")
    big = {k: np.concatenate([train[k], unl[k]]) for k in ("states", "actions", "params")}
    out = {}
    for kp, h10k, h2k in PAIRS:
        key = load_key(kp)
        for hname, hp in (("head 2k", h2k), ("head 10k", h10k)):
            for mname, mem in (("memory 2k", train), ("memory 10k", big)):
                r = run_setting(test, [mem], base, {"memory": load_ra(base, hp)}, key)["_vs_base"]
                res = {m: r[k]["h20_state"] for m, k in (("learned", "RA[memory]"), ("random", "RA[memory]-random"),
                                                         ("oracle", "RA[memory]-oracle"))}
                out[f"{kp} | {hname} | {mname}"] = res
                print(f"{kp.split('/')[-1]:14s} {hname:9s} {mname:11s} " + "  ".join(
                    f"{m} {x['rel']:+.1%} [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]" for m, x in res.items()), flush=True)
    json.dump(out, open("results/data10k_eval.json", "w"), indent=2)
