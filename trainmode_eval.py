"""Head trained with oracle (or mixed) stage-1 retrieval, tested with each learned key.
Note: oracle training uses physics labels for the head (the key stays label-free).

Usage:  python trainmode_eval.py -> results/trainmode_eval.json
"""
import json

import numpy as np

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

KEYS = ["checkpoints/setkey.pt", "checkpoints/setkey_s1.pt", "checkpoints/setkey_s2.pt"]
HEADS = {"oracle-trained": "checkpoints/ra_memory_oracletrain.pt", "mix-trained": "checkpoints/ra_memory_mixtrain.pt"}

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test.npz")
    out = {}
    for hn, hp in HEADS.items():
        ra = load_ra(base, hp)
        rows = {"learned": [], "random": [], "oracle": []}
        for kp in KEYS:
            r = run_setting(test, [train], base, {"memory": ra}, load_key(kp))["_vs_base"]
            for mode, k in (("learned", "RA[memory]"), ("random", "RA[memory]-random"), ("oracle", "RA[memory]-oracle")):
                rows[mode].append(r[k]["h20_state"])
        out[hn] = {m: {"per_key_seed": [x["rel"] for x in v], "ci95_per_key_seed": [x["ci95"] for x in v],
                       "mean": float(np.mean([x["rel"] for x in v]))} for m, v in rows.items()}
        print(hn, "  ".join(f"{m} {x['mean']:+.1%} {[round(y * 100, 1) for y in x['per_key_seed']]}"
                            for m, x in out[hn].items()), flush=True)
    json.dump(out, open("results/trainmode_eval.json", "w"), indent=2)
