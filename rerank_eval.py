"""Model-based reranking: retrieve top-C episodes with the key, then rerank them
by *history replay*: the RA head's loss when re-predicting the query's own last
`replay` steps with that single episode as memory. Keep the best m. Measured at
query time, no training, no future information.

Usage:  python rerank_eval.py -> results/rerank_eval.json
"""
import json

import torch

from data import load
from eval_ra import bootstrap, load_ra
from evaluate import load_model
from memory import Memory
from setkey import load_key
from train_ra import ra_inputs, stage1_cache
from utilkey import utility_labels

T0S, H, C, REPLAY = (12, 24, 36), 20, 32, 8
PAIRS = [("checkpoints/setkey.pt", "checkpoints/ra_memory_sk.pt"),
         ("checkpoints/setkey_s1.pt", "checkpoints/ra_memory_k40s1.pt"),
         ("checkpoints/setkey_s2.pt", "checkpoints/ra_memory_k40s2.pt")]

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test.npz")
    S, A = torch.from_numpy(test["states"]), torch.from_numpy(test["actions"])
    N = len(S)
    out = {}
    for kp, hp in PAIRS:
        torch.manual_seed(0)
        ra, a = load_ra(base, hp)
        mem = Memory([train], load_key(kp), wm=base)
        errs = {"base": [], "key top-m": [], "reranked": []}
        with torch.no_grad():
            for t0 in T0S:
                s0, act, true = S[:, t0], A[:, t0:t0 + H], S[:, t0 + 1:t0 + H + 1]
                cand = stage1_cache(mem, S, A, [t0], C)[t0]                  # N, C (train ids)
                ts = t0 - REPLAY
                L = utility_labels(ra, mem, S, A, {ts: cand}, REPLAY, a["k"], a["n_ev"])[ts]
                rer = torch.gather(cand, 1, L.argsort(1)[:, :a["m"]])
                errs["base"].append((base.decoder(base.rollout(s0, act)) - true) ** 2)
                for name, eps in (("key top-m", cand[:, :a["m"]]), ("reranked", rer)):
                    ctx, ev, evm = ra_inputs("memory", mem, eps, None, None, t0, a["k"], a["n_ev"])
                    errs[name].append((ra.decoder(ra.rollout(s0, act, ctx_fn=ctx, evidence=ev, ev_mask=evm)) - true) ** 2)
        e = {k: torch.cat(v)[:, H - 1].mean(1) for k, v in errs.items()}
        out[kp] = {k: bootstrap(e["base"], e[k]) for k in ("key top-m", "reranked")}
        out[kp]["reranked vs key"] = bootstrap(e["key top-m"], e["reranked"])
        print(kp, {k: f"{v['rel']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]" for k, v in out[kp].items()}, flush=True)
    json.dump(out, open("results/rerank_eval.json", "w"), indent=2)
