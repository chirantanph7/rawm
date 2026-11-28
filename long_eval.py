"""Longer head training (30 epochs, 20-step rollouts) across all 5 key seeds, plus a
45-epoch / 24-step head, on the 2000-episode test. Reference: default head −11.3% ± 0.5.

Usage:  python long_eval.py -> results/long_eval.json
"""
import json

import numpy as np

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

KEYS = ["checkpoints/setkey.pt"] + [f"checkpoints/setkey_s{s}.pt" for s in (1, 2, 3, 4)]
LONG = ["checkpoints/ra_memory_long.pt"] + [f"checkpoints/ra_memory_long_k40s{s}.pt" for s in (1, 2, 3, 4)]

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test_big.npz")
    out = {"long": [], "xlong": None}
    get = lambda r: {m: r[k]["h20_state"] for m, k in (("learned", "RA[memory]"), ("random", "RA[memory]-random"),
                                                        ("oracle", "RA[memory]-oracle"))}
    for s, (kp, hp) in enumerate(zip(KEYS, LONG)):
        out["long"].append(get(run_setting(test, [train], base, {"memory": load_ra(base, hp)}, load_key(kp))["_vs_base"]))
        x = out["long"][-1]
        print(f"long head, key seed {s}: " + "  ".join(f"{m} {v['rel']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]"
                                                   for m, v in x.items()), flush=True)
    out["xlong"] = get(run_setting(test, [train], base, {"memory": load_ra(base, "checkpoints/ra_memory_xlong.pt")},
                                   load_key(KEYS[0]))["_vs_base"])
    print("45 ep / H=24 head, key seed 0: " + "  ".join(f"{m} {v['rel']:+.1%}" for m, v in out["xlong"].items()))
    for m in ("learned", "random", "oracle"):
        v = [x[m]["rel"] for x in out["long"]]
        out[f"{m}_mean_std"] = (float(np.mean(v)), float(np.std(v)))
        print(f"long head, 5 seeds, {m}: {np.mean(v):+.1%} ± {np.std(v):.1%}")
    json.dump(out, open("results/long_eval.json", "w"), indent=2)
