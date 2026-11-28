"""Final main table on a large test set (data/test_big.npz: 2000 normal-physics
episodes, 6000 rollouts), so CIs are about 2.5x tighter than on the 300-episode test.
RA[memory]: 5 key seeds, each with its own head. RA[self]: 3 head seeds.
Per-seed paired-bootstrap CIs, plus mean ± std over seeds.

Usage:  python final_eval.py -> results/final_eval.json
"""
import json

import numpy as np

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from memory import load_dynkey
from setkey import load_key

MEMORY = [("checkpoints/setkey.pt", "checkpoints/ra_memory_sk.pt")] + \
         [(f"checkpoints/setkey_s{s}.pt", f"checkpoints/ra_memory_k40s{s}.pt") for s in (1, 2, 3, 4)]
SELF = ["checkpoints/ra_self_sk.pt", "checkpoints/ra_self_s1.pt", "checkpoints/ra_self_s2.pt"]

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test_big.npz")
    out = {"memory": [], "self": [], "window_key": None}
    pick = lambda r, k: {"rel": r[k]["h20_state"]["rel"], "ci95": r[k]["h20_state"]["ci95"],
                         "h10_rel": r[k]["h10_state"]["rel"], "h10_ci95": r[k]["h10_state"]["ci95"]}
    for s, (kp, hp) in enumerate(MEMORY):
        full = run_setting(test, [train], base, {"memory": load_ra(base, hp)}, load_key(kp))
        r = full["_vs_base"]
        row = {m: pick(r, k) for m, k in (("learned", "RA[memory]"), ("random", "RA[memory]-random"),
                                          ("oracle", "RA[memory]-oracle"), ("kNN-correct", "kNN-correct"))}
        row["base_h20_state"] = full["base"]["h20"]["state"]
        out["memory"].append(row)
        print(f"key seed {s}: " + "  ".join(f"{m} {x['rel']:+.1%} [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]"
                                           for m, x in row.items() if isinstance(x, dict)), flush=True)
    for s, hp in enumerate(SELF):
        r = run_setting(test, [train], base, {"self": load_ra(base, hp)}, load_key(MEMORY[0][0]))["_vs_base"]
        out["self"].append(pick(r, "RA[self]"))
        x = out["self"][-1]
        print(f"self head seed {s}: {x['rel']:+.1%} [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]", flush=True)
    r = run_setting(test, [train], base, {"memory": load_ra(base, "checkpoints/ra_memory.pt")}, load_dynkey())["_vs_base"]
    out["window_key"] = pick(r, "RA[memory]")
    x = out["window_key"]
    print(f"window key (old): {x['rel']:+.1%} [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]", flush=True)

    summary = {}
    for m in ("learned", "random", "oracle", "kNN-correct"):
        v = [r[m]["rel"] for r in out["memory"]]
        summary[f"memory_{m}"] = (float(np.mean(v)), float(np.std(v)))
    v = [r["rel"] for r in out["self"]]
    summary["self"] = (float(np.mean(v)), float(np.std(v)))
    out["summary"] = summary
    print("\nSUMMARY (mean ± std over seeds, Δ full-state h20 vs base):")
    for k, (mu, sd) in summary.items():
        print(f"  {k:22s} {mu:+.1%} ± {sd:.1%}")
    json.dump(out, open("results/final_eval.json", "w"), indent=2)
