"""Key adaptation on inserted experience: fine-tune the set key (self-supervised, no labels)
on train + the 300 inserted shifted episodes, then compare with the original key.
  IR:     stage-1 nDCG@10 on shifted queries (memory = train + 300 shifted)
  world:  data-rich head (10k, key seed 0) on shifted_big +300 and normal test_big.

Usage:  python adaptkey_eval.py [key ...] -> results/adaptkey_eval.json
"""
import json
import sys

import torch

from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from ir_eval import QUERY_TIMES, metrics
from memory import Memory
from setkey import load_key

KEYS = sys.argv[1:] or ["checkpoints/setkey.pt", "checkpoints/setkey_adapt300.pt"]
HEAD = "checkpoints/ra_memory_10k_s0.pt"

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, smem = load("data/train.npz"), load("data/shifted_memory.npz")
    q_s, q_n = load("data/shifted_big.npz"), load("data/test_big.npz")
    out = {}
    for kp in KEYS:
        key, res = load_key(kp), {}
        for name, q, mems in (("shifted", q_s, [train, smem]), ("normal", q_n, [train])):
            mem = Memory(mems, key)
            S, A, P = (torch.from_numpy(q[k][:500]) for k in ("states", "actions", "params"))
            v = []
            for t in QUERY_TIMES:
                k_ = mem.query_key(S[:, :t + 1], A[:, :t]); sel = k_[1].sum(1) >= 5
                if sel.any():
                    v.append((metrics(mem.search_episodes(k_, 10)[0][sel], mem.P, P[sel]), sel.sum().item()))
            n = sum(x for _, x in v)
            res[f"nDCG@10 {name}"] = sum(r["nDCG@10"] * x for r, x in v) / n
        ra = load_ra(base, HEAD)
        for name, q, mems in (("shifted +300", q_s, [train, smem]), ("normal", q_n, [train])):
            r = run_setting(q, mems, base, {"memory": ra}, key)["_vs_base"]
            res[f"world {name}"] = r["RA[memory]"]["h20_state"]
        out[kp] = res
        print(kp, f"nDCG shifted {res['nDCG@10 shifted']:.3f} normal {res['nDCG@10 normal']:.3f} | world: " + "  ".join(
            f"{k[6:]} {x['rel']:+.1%} [{x['ci95'][0]:+.1%}, {x['ci95'][1]:+.1%}]" for k, x in res.items() if k.startswith("world")), flush=True)
    json.dump(out, open("results/adaptkey_eval.json", "w"), indent=2)
