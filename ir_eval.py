"""Stage-1 retrieval quality, scored with standard IR metrics.

Query: all history windows of a held-out episode up to time t (multi-vector).
Documents: memory episodes.
Ground-truth relevance comes from the hidden physics params, which no
retriever sees:
    graded gain  = max(0, 1 - d / 0.5)   (d = normalized param distance)
    binary rel   = d < 0.2
Metrics: nDCG@10, P@10, MRR (first relevant), and mean param distance of the
top-10 (lower is better).

Two settings:
    normal:  queries from test,    memory = train
    shifted: queries from shifted, memory = train + shifted_memory

Queries are also split by how many informative windows (object moving in at
least half the steps) the history has. Without any, there is no physics evidence.

Usage:  python ir_eval.py   -> results/ir_eval.json
"""
import json
import os

import numpy as np
import torch

from data import load
from dynkey import HIST
import sys

from memory import Memory, RawKey, load_dynkey, param_dist
from setkey import load_key

QUERY_TIMES = (12, 20, 32, 44, 60)  # query = history up to this step
K = 10


def metrics(ranked_eps, mem_P, q_P):
    d = param_dist(q_P[:, None], mem_P[ranked_eps])          # B, K
    gain = (1 - d / 0.5).clamp(min=0)
    disc = 1 / torch.log2(torch.arange(K) + 2.0)
    dcg = (gain * disc).sum(1)
    # ideal DCG: best possible gains from the whole memory
    all_gain = (1 - param_dist(q_P[:, None], mem_P[None]) / 0.5).clamp(min=0)
    idcg = (all_gain.topk(K, 1).values * disc).sum(1)
    rel = d < 0.2
    first = torch.where(rel.any(1), rel.float().argmax(1) + 1, torch.full((len(d),), float("inf")))
    return {"nDCG@10": (dcg / idcg.clamp(min=1e-9)).mean().item(),
            "P@10": rel.float().mean().item(),
            "MRR": (1 / first).mean().item(),
            "top10_param_dist": d.mean().item()}


def run(query_path, mem_paths, keys):
    q = load(query_path)
    mems = [load(p) for p in mem_paths]
    S, A, P = (torch.from_numpy(q[k]) for k in ("states", "actions", "params"))
    out = {}
    for name, key_fn, mode in keys:
        mem = Memory(mems, key_fn(mems) if callable(key_fn) and name == "raw" else key_fn)
        per = {"all": [], "0 informative": [], "1-4 informative": [], "5+ informative": []}
        for t in QUERY_TIMES:
            q = mem.query_key(S[:, :t + 1], A[:, :t])   # all history windows up to t
            n_inf = q[1].sum(1)
            eps, _ = mem.search_episodes(q, K, mode=mode, q_params=P)
            for sub, mask in (("all", torch.ones_like(n_inf, dtype=torch.bool)), ("0 informative", n_inf == 0),
                              ("1-4 informative", (n_inf >= 1) & (n_inf <= 4)), ("5+ informative", n_inf >= 5)):
                if mask.any():
                    per[sub].append((metrics(eps[mask], mem.P, P[mask]), mask.sum().item()))
        out[name] = {sub: {m: sum(r[m] * n for r, n in v) / sum(n for _, n in v) for m in v[0][0]}
                     | {"n_queries": sum(n for _, n in v)} for sub, v in per.items() if v}
    return out


if __name__ == "__main__":
    torch.manual_seed(0)
    dk = load_dynkey()

    def raw_key(mems):
        return RawKey(torch.cat([torch.from_numpy(m["states"]) for m in mems]),
                      torch.cat([torch.from_numpy(m["actions"]) for m in mems]))

    extra = [(f"setkey:{p}", load_key(p), "dynkey") for p in sys.argv[1:]] or \
            [("setkey (ours)", load_key(), "dynkey")]
    keys = extra + [("dynkey (window)", dk, "dynkey"), ("raw", raw_key, "dynkey"),
            ("random", dk, "random"), ("oracle", dk, "oracle")]
    res = {
        "normal": run("data/test.npz", ["data/train.npz"], keys),
        "shifted": run("data/shifted.npz", ["data/train.npz", "data/shifted_memory.npz"], keys),
    }
    for setting, r in res.items():
        print(f"\n== {setting} ==")
        print(f"{'retriever':16s}{'subset':17s}{'nDCG@10':>9s}{'P@10':>8s}{'MRR':>8s}{'dist':>8s}{'n':>7s}")
        for name, subs in r.items():
            for sub, m in subs.items():
                print(f"{name:16s}{sub:17s}{m['nDCG@10']:9.3f}{m['P@10']:8.3f}{m['MRR']:8.3f}"
                      f"{m['top10_param_dist']:8.3f}{m['n_queries']:7d}")
    os.makedirs("results", exist_ok=True)
    json.dump(res, open("results/ir_eval.json", "w"), indent=2)
    print("\nsaved results/ir_eval.json")
