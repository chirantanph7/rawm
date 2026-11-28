"""Test-time ensembling, no retraining (normal test, memory = train).

The seed sweep showed the learned-key result varies by up to 9 points across key
seeds and ~2 points across evidence resamples. Averaging predictions removes some
of that variance. Ensembles (decoded state predictions averaged):
  - evidence resampling: R independent evidence draws through the same head
  - key-seed ensemble: the 5 matched (key, head) pairs
  - + own-history heads, + attention heads
Controls: the same ensembles with random and oracle stage-1 retrieval, so a gain
from plain prediction averaging is separated from a gain due to retrieval.

Usage:  python ens_eval.py [--R 4] -> results_seeds/ens_eval.json
"""
import argparse
import glob
import itertools
import json
import os

import numpy as np
import torch

from data import load
from eval_ra import T0S, H, load_ra, bootstrap
from evaluate import load_model
from memory import Memory
from setkey import load_key
from train_ra import stage1_cache, ra_inputs

KEYS = {s: ("checkpoints/setkey.pt" if s == 0 else f"checkpoints/setkey_s{s}.pt") for s in range(5)}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=4, help="evidence resamples per head")
    ap.add_argument("--out", default="results_seeds/ens_eval.json")
    ap.add_argument("--query", default="data/test.npz")
    ap.add_argument("--mem_extra", default=None, help="extra memory file (e.g. data/shifted_memory.npz)")
    ap.add_argument("--n_extra", type=int, default=300)
    ap.add_argument("--cache", default="checkpoints/ens_preds.pt")
    args = ap.parse_args()

    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load(args.query)
    mems = [train] + ([{k: v[:args.n_extra] for k, v in load(args.mem_extra).items()}] if args.mem_extra else [])
    S, A, P = (torch.from_numpy(test[k]) for k in ("states", "actions", "params"))
    N = len(S)
    ids = torch.arange(N)
    true = torch.cat([S[:, t0 + 1:t0 + H + 1] for t0 in T0S])
    base_pred = torch.cat([base.decoder(base.rollout(S[:, t0], A[:, t0:t0 + H])) for t0 in T0S])

    # preds[(head_name, mode)] = (R, N*len(T0S), H, 8) decoded predictions
    preds = {}
    self_heads = sorted(glob.glob("checkpoints/ra_self_seed*.pt"))
    for s, kp in KEYS.items():
        dk = load_key(kp)
        mem = Memory(mems, dk, wm=base)
        self_mem = Memory([test], dk, wm=base)
        heads = {f"mean{s}": f"checkpoints/ra_memory_key{s}.pt", f"attn{s}": f"checkpoints/ra_memory_attn_key{s}.pt"}
        if s == 0:
            heads.update({f"self{i}": h for i, h in enumerate(self_heads)})
        for name, path in heads.items():
            ra, a_ = load_ra(base, path)
            variant = "self" if name.startswith("self") else "memory"
            modes = ("dynkey",) if variant == "self" else ("dynkey", "random", "oracle")
            for mode in modes:
                out = []
                for r in range(args.R):
                    torch.manual_seed(1000 * s + r)
                    per_t0 = []
                    for t0 in T0S:
                        eps = stage1_cache(mem, S, A, [t0], a_["m"], mode=mode, P=P)[t0]
                        ctx, ev, evm = ra_inputs(variant, mem, eps, self_mem, ids, t0, a_["k"], a_["n_ev"])
                        z = ra.rollout(S[:, t0], A[:, t0:t0 + H], ctx_fn=ctx, evidence=ev, ev_mask=evm)
                        per_t0.append(ra.decoder(z))
                    out.append(torch.cat(per_t0))
                preds[(name, mode)] = torch.stack(out)
            print("done", name, flush=True)

    torch.save({"preds": preds, "base": base_pred, "true": true}, args.cache)

    def score(p):
        e_b = ((base_pred[:, H - 1] - true[:, H - 1]) ** 2).mean(1)
        e = ((p[:, H - 1] - true[:, H - 1]) ** 2).mean(1)
        return bootstrap(e_b, e)

    res = {}

    def report(label, names, mode, R):
        """Average over heads `names` and the first R resamples."""
        p = torch.stack([preds[(n, mode)][:R].mean(0) for n in names]).mean(0)
        res[label] = score(p)
        b = res[label]
        print(f"{label:55s} {b['rel']:+7.1%} [{b['ci95'][0]:+.1%}, {b['ci95'][1]:+.1%}]", flush=True)

    mean_h = [f"mean{s}" for s in range(5)]
    attn_h = [f"attn{s}" for s in range(5)]
    self_h = [f"self{i}" for i in range(len(self_heads))]

    print("\n-- single heads (avg of per-head results) --")
    for kind, hs in (("mean", mean_h), ("attn", attn_h), ("self", self_h)):
        for R in (1, args.R):
            v = [score(preds[(n, "dynkey")][:R].mean(0))["rel"] for n in hs]
            res[f"single {kind}, R={R}"] = {"mean": float(np.mean(v)), "std": float(np.std(v)), "each": v}
            print(f"single {kind} head, R={R}: {np.mean(v):+.1%} ± {np.std(v):.1%}  {[f'{x:+.1%}' for x in v]}")

    print("\n-- ensembles (Δ state h20 vs base, 95% CI) --")
    for mode in ("dynkey", "random", "oracle"):
        tag = "" if mode == "dynkey" else f" [{mode} retrieval]"
        report(f"5 mean heads, R=1{tag}", mean_h, mode, 1)
        report(f"5 mean heads, R={args.R}{tag}", mean_h, mode, args.R)
        report(f"5 mean + 5 attn heads, R={args.R}{tag}", mean_h + attn_h, mode, args.R)
    report(f"3 self heads, R={args.R}", self_h, "dynkey", args.R)
    report(f"5 mean + 3 self heads, R={args.R}", mean_h + self_h, "dynkey", args.R)
    report(f"5 mean + 5 attn + 3 self, R={args.R}", mean_h + attn_h + self_h, "dynkey", args.R)

    # Smaller key-seed ensembles: average over all subsets of size 2 and 3.
    for k in (2, 3):
        v = []
        for sub in itertools.combinations(mean_h, k):
            p = torch.stack([preds[(n, "dynkey")][:args.R].mean(0) for n in sub]).mean(0)
            v.append(score(p)["rel"])
        res[f"{k} mean heads (all subsets), R={args.R}"] = {"mean": float(np.mean(v)), "min": min(v), "max": max(v)}
        print(f"{k} mean heads, R={args.R}, all {len(v)} subsets: {np.mean(v):+.1%} (range {max(v):+.1%} to {min(v):+.1%})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(res, open(args.out, "w"), indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
