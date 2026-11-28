"""Re-score earlier variants on the 2000-episode test (data/test_big.npz). They were
first judged on 300 episodes, where effects of a few points were noise.
Reference: default RA[memory] with set key, −11.3% ± 0.5 over 5 seeds (final_eval.py).

Usage:  python reeval_big.py -> results/reeval_big.json
"""
import json

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from setkey import load_key

K0 = "checkpoints/setkey.pt"
RUNS = [  # name, variant, key, head
    ("80-ep key, head seed 0", "memory", "checkpoints/setkey_e80.pt", "checkpoints/ra_memory_e80.pt"),
    ("80-ep key, head seed 1", "memory", "checkpoints/setkey_e80.pt", "checkpoints/ra_memory_e80_s1.pt"),
    ("80-ep key, head seed 2", "memory", "checkpoints/setkey_e80.pt", "checkpoints/ra_memory_e80_s2.pt"),
    ("head m=32 n_ev=128", "memory", K0, "checkpoints/ra_memory_big.pt"),
    ("head 30 ep H=20", "memory", K0, "checkpoints/ra_memory_long.pt"),
    ("head attention evidence", "memory", K0, "checkpoints/ra_memory_attn.pt"),
    ("head trained 50/50 oracle", "memory", K0, "checkpoints/ra_memory_mixtrain.pt"),
    ("head trained on oracle", "memory", K0, "checkpoints/ra_memory_oracletrain.pt"),
    ("both, shared pooling", "both", K0, "checkpoints/ra_both_sk.pt"),
    ("both, split pooling", "both", K0, "checkpoints/ra_both_split.pt"),
]

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test_big.npz")
    out = {}
    for name, variant, kp, hp in RUNS:
        r = run_setting(test, [train], base, {variant: load_ra(base, hp)}, load_key(kp))["_vs_base"]
        out[name] = {m: r[k]["h20_state"] for m, k in (("learned", f"RA[{variant}]"), ("random", f"RA[{variant}]-random"),
                                                        ("oracle", f"RA[{variant}]-oracle"))}
        print(f"{name:28s} " + "  ".join(f"{m} {x['rel']:+.1%} [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]"
                                        for m, x in out[name].items()), flush=True)
    json.dump(out, open("results/reeval_big.json", "w"), indent=2)
