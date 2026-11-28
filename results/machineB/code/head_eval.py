"""Evaluate new RA[memory] heads on the normal test and compare (paired) with the
original head of the same key seed, cached by ens_eval.py.

  python head_eval.py --heads TAG [TAG ...] --seeds 0 2 [--big_mem]
  head file = checkpoints/ra_mem_{TAG}_key{seed}.pt   (TAG "orig" = ra_memory_key{seed}.pt)

--big_mem also evaluates with memory = train + key_unlabeled (10k episodes).
Predictions are cached to checkpoints/head_preds.pt (merged across calls).
"""
import argparse
import json
import os

import torch

from data import load
from eval_ra import T0S, H, load_ra
from evaluate import load_model
from memory import Memory
from setkey import load_key
from train_ra import stage1_cache, ra_inputs
from ens_eval import KEYS
from ens_stats import per_rollout, paired

R = 4
CACHE = "checkpoints/head_preds.pt"


def head_path(tag, s):
    return f"checkpoints/ra_memory_key{s}.pt" if tag == "orig" else f"checkpoints/ra_mem_{tag}_key{s}.pt"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--big_mem", action="store_true")
    ap.add_argument("--modes", nargs="+", default=["dynkey", "oracle"])
    args = ap.parse_args()

    c = torch.load("checkpoints/ens_preds.pt")
    base_p, true = c["base"], c["true"]
    e = lambda p: per_rollout(p, true)
    eb = e(base_p)
    cache = torch.load(CACHE) if os.path.exists(CACHE) else {}

    base = load_model("checkpoints/wm_core.pt")
    train, test, unl = load("data/train.npz"), load("data/test.npz"), load("data/key_unlabeled.npz")
    S, A, P = (torch.from_numpy(test[k]) for k in ("states", "actions", "params"))
    ids = torch.arange(len(S))
    mem_sets = {"train": [train]} | ({"10k": [train, unl]} if args.big_mem else {})
    res = {}
    for s in args.seeds:
        dk = load_key(KEYS[s])
        self_mem = Memory([test], dk, wm=base)
        for mname, mds in mem_sets.items():
            mem = Memory(mds, dk, wm=base)
            P_mem = mem.P
            for tag in ["orig"] + args.heads:
                ra, a_ = load_ra(base, head_path(tag, s))
                for mode in args.modes:
                    key = (tag, s, mname, mode)
                    if key not in cache:
                        out = []
                        for r in range(R):
                            torch.manual_seed(1000 * s + r)
                            per_t0 = []
                            for t0 in T0S:
                                eps = stage1_cache(mem, S, A, [t0], a_["m"], mode=mode, P=P)[t0]
                                ctx, ev, evm = ra_inputs("memory", mem, eps, self_mem, ids, t0, a_["k"], a_["n_ev"])
                                per_t0.append(ra.decoder(ra.rollout(S[:, t0], A[:, t0:t0 + H], ctx_fn=ctx, evidence=ev, ev_mask=evm)))
                            out.append(torch.cat(per_t0))
                        cache[key] = torch.stack(out).mean(0)
                    b = paired(eb, e(cache[key]))
                    vs = paired(e(cache[("orig", s, "train", mode)]), e(cache[key]))
                    res[str(key)] = {"vs_base": b, "vs_orig_trainmem": vs}
                    print(f"key {s} mem={mname:5s} {mode:6s} {tag:8s} vs base {b['rel']:+6.1%} [{b['ci95'][0]:+.1%},{b['ci95'][1]:+.1%}]"
                          f"   vs orig {vs['rel']:+6.1%} [{vs['ci95'][0]:+.1%},{vs['ci95'][1]:+.1%}]", flush=True)
    torch.save(cache, CACHE)
    os.makedirs("results_seeds", exist_ok=True)
    out = "results_seeds/head_eval.json"
    old = json.load(open(out)) if os.path.exists(out) else {}
    json.dump(old | res, open(out, "w"), indent=2)


if __name__ == "__main__":
    main()
