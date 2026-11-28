"""Control: is long-term retrieval better than the episode's own history? (paired tests)

RA[memory] (learned key) and RA[self] (own history only, no retrieval) are scored on the SAME
rollouts, so their difference gets a paired-bootstrap CI (rel = memory / self - 1, h20 state error).
All heads are the 10k-episode ones and stay frozen.

Jobs (argv[1]):
  normal    test_big, memory = train. 3 memory heads (key seeds 0-2) x 2 self heads.
  shifted0  shifted_big, memory = train (no new experience).
  shifted   shifted_big, memory = train + 300 shifted episodes, key adapted on them (setkey_adapt300).

Usage:  python controls_eval.py normal -> results/controls_normal.json
"""
import json
import sys

from data import load
from eval_ra import bootstrap, load_ra, run_setting
from evaluate import load_model
from setkey import load_key

MEM = [("checkpoints/setkey.pt", "checkpoints/ra_memory_10k_s0.pt"),
       ("checkpoints/setkey_s1.pt", "checkpoints/ra_memory_10k_s1.pt"),
       ("checkpoints/setkey_s2.pt", "checkpoints/ra_memory_10k_s2.pt")]
SELF = ["checkpoints/ra_self_10k_s0.pt", "checkpoints/ra_self_10k_s1.pt"]


def fmt(b):
    return f"{b['rel']:+.1%} [{b['ci95'][0]:+.1%}, {b['ci95'][1]:+.1%}]"


if __name__ == "__main__":
    job = sys.argv[1]
    base = load_model("checkpoints/wm_core.pt")
    train = load("data/train.npz")
    if job == "normal":
        q, mems, mem_runs = load("data/test_big.npz"), [train], MEM
    elif job == "shifted0":
        q, mems, mem_runs = load("data/shifted_big.npz"), [train], MEM[:1]
    else:
        q, mems = load("data/shifted_big.npz"), [train, load("data/shifted_memory.npz")]
        mem_runs = [("checkpoints/setkey_adapt300.pt", "checkpoints/ra_memory_10k_s0.pt")]
    selfs = {}
    for sp in SELF:   # RA[self] doesn't use the memory or key; any key works for run_setting
        r = run_setting(q, mems, base, {"self": load_ra(base, sp)}, load_key(MEM[0][0]), return_per=True)
        selfs[sp] = r["_per_h20"]["RA[self]"]
        print(f"{sp}: vs base {fmt(r['_vs_base']['RA[self]']['h20_state'])}", flush=True)
    out = {"self_vs_base": {}, "memory_vs_base": {}, "memory_vs_self": {}}
    for sp, e in selfs.items():
        out["self_vs_base"][sp] = bootstrap(r["_per_h20"]["base"], e)
    for kp, hp in mem_runs:
        r = run_setting(q, mems, base, {"memory": load_ra(base, hp)}, load_key(kp), return_per=True)
        em = r["_per_h20"]["RA[memory]"]
        out["memory_vs_base"][hp] = r["_vs_base"]["RA[memory]"]["h20_state"]
        print(f"{hp} ({kp}): vs base {fmt(out['memory_vs_base'][hp])}", flush=True)
        for sp, es in selfs.items():
            b = bootstrap(es, em)
            out["memory_vs_self"][f"{hp} | {sp}"] = b
            print(f"   memory vs self ({sp.split('/')[-1]}): {fmt(b)}", flush=True)
    json.dump(out, open(f"results/controls_{job}.json", "w"), indent=2)
