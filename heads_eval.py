"""Compare RA head variants on the normal-physics test (memory = train), set-key retrieval.

Usage:  python heads_eval.py -> results/heads_eval.json
"""
import json

import torch

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

HEADS = {  # name: (variant, checkpoint)
    "memory (default)": ("memory", "checkpoints/ra_memory_sk.pt"),
    "memory, m=32 n_ev=128": ("memory", "checkpoints/ra_memory_big.pt"),
    "memory, 30 ep H=20": ("memory", "checkpoints/ra_memory_long.pt"),
    "self": ("self", "checkpoints/ra_self_sk.pt"),
    "both, shared pooling": ("both", "checkpoints/ra_both_sk.pt"),
    "both, split pooling": ("both", "checkpoints/ra_both_split.pt"),
}

if __name__ == "__main__":
    base, key = load_model("checkpoints/wm_core.pt"), load_key()
    train, test = load("data/train.npz"), load("data/test.npz")
    out = {}
    for name, (variant, path) in HEADS.items():
        r = run_setting(test, [train], base, {variant: load_ra(base, path)}, key)
        for mode in ("", "-random", "-oracle"):
            k = f"RA[{variant}]{mode}"
            if k in r["_vs_base"]:
                out[f"{name}{mode}"] = {"h20_state": r[k]["h20"]["state"], **r["_vs_base"][k]["h20_state"]}
        out["base"] = {"h20_state": r["base"]["h20"]["state"]}
    for name, x in out.items():
        ci = f"{x['rel']:+7.1%} [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]" if "rel" in x else ""
        print(f"{name:34s}{x['h20_state'] * 1e3:8.3f}   {ci}")
    json.dump(out, open("results/heads_eval.json", "w"), indent=2)
