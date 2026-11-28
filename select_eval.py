"""Key-seed model selection on a validation split, plus 5-seed statistics.

Key seed is the biggest source of variance (each key with its own RA[memory]
head). Protocol: pick the key seed with the lowest *validation* 20-step error
(data/val.npz, normal physics, never used for training), then report its *test*
score. Also reports mean ± std over all seeds, and RA[self] over head seeds.

Usage:  python select_eval.py -> results/select_eval.json
"""
import json

import numpy as np

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

MEMORY = [("checkpoints/setkey.pt", "checkpoints/ra_memory_sk.pt")] + \
         [(f"checkpoints/setkey_s{s}.pt", f"checkpoints/ra_memory_k40s{s}.pt") for s in (1, 2, 3, 4)]
SELF = ["checkpoints/ra_self_sk.pt", "checkpoints/ra_self_s1.pt", "checkpoints/ra_self_s2.pt"]
MODES = (("learned", "RA[memory]"), ("random", "RA[memory]-random"), ("oracle", "RA[memory]-oracle"))


def rel(r, k):
    return r[k]["h20_state"]["rel"], r[k]["h20_state"]["ci95"]


if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, val, test = load("data/train.npz"), load("data/val.npz"), load("data/test.npz")
    out = {"memory": [], "self": []}
    for s, (kp, hp) in enumerate(MEMORY):
        key, ra = load_key(kp), load_ra(base, hp)
        row = {"key_seed": s}
        for split, q in (("val", val), ("test", test)):
            r = run_setting(q, [train], base, {"memory": ra}, key)["_vs_base"]
            for m, k in MODES:
                row[f"{split}_{m}"], row[f"{split}_{m}_ci"] = rel(r, k)
        out["memory"].append(row)
        print(f"key seed {s}: val {row['val_learned']:+.1%}  test {row['test_learned']:+.1%} "
              f"(oracle {row['test_oracle']:+.1%}, random {row['test_random']:+.1%})", flush=True)
    for s, hp in enumerate(SELF):
        ra = load_ra(base, hp)
        row = {"head_seed": s}
        for split, q in (("val", val), ("test", test)):
            r = run_setting(q, [train], base, {"self": ra}, load_key(MEMORY[0][0]))["_vs_base"]
            row[split], row[f"{split}_ci"] = rel(r, "RA[self]")
        out["self"].append(row)
        print(f"self head seed {s}: val {row['val']:+.1%}  test {row['test']:+.1%}", flush=True)

    mem = out["memory"]
    best = min(mem, key=lambda r: r["val_learned"])
    out["selected"] = best
    for m, _ in MODES:
        v = [r[f"test_{m}"] for r in mem]
        out[f"test_{m}_mean"], out[f"test_{m}_std"] = float(np.mean(v)), float(np.std(v))
    sv = [r["test"] for r in out["self"]]
    out["self_test_mean"], out["self_test_std"] = float(np.mean(sv)), float(np.std(sv))
    corr = np.corrcoef([r["val_learned"] for r in mem], [r["test_learned"] for r in mem])[0, 1]
    out["val_test_corr"] = float(corr)
    print(f"\nRA[memory] over {len(mem)} key seeds, test: learned {out['test_learned_mean']:+.1%} ± {out['test_learned_std']:.1%}, "
          f"random {out['test_random_mean']:+.1%} ± {out['test_random_std']:.1%}, oracle {out['test_oracle_mean']:+.1%} ± {out['test_oracle_std']:.1%}")
    print(f"RA[self] over {len(sv)} head seeds, test: {out['self_test_mean']:+.1%} ± {out['self_test_std']:.1%}")
    print(f"val-selected key seed {best['key_seed']}: test {best['test_learned']:+.1%} "
          f"[{best['test_learned_ci'][0]:+.1%}, {best['test_learned_ci'][1]:+.1%}]; val/test correlation across seeds {corr:+.2f}")
    json.dump(out, open("results/select_eval.json", "w"), indent=2)
