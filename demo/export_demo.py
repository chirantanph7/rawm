"""Export real test rollouts for the web demo (demo/rollouts.json).

A uniformly random sample (seed 0, not cherry-picked) of 60 rollouts per regime from results/poster_data.npz:
  normal  test_big,    base model vs retrieval + own-history ensemble (5 heads)
  unseen  shifted_big, base model vs retrieval head with the adapted key (300 inserted episodes)
Each record: hidden physics, object/agent history up to t0, true and predicted object path for 20 steps,
step-20 state error of base and retrieval. Positions are arena-normalised (0..1).

Usage:  python demo/export_demo.py
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from data import load  # noqa: E402
from eval_ra import T0S  # noqa: E402

D = np.load("results/poster_data.npz")
r = lambda a: np.round(np.asarray(a, dtype=float), 4).tolist()
out = {"meta": {"n_per_regime": 60, "seed": 0, "horizon": 20, "t0s": list(T0S)}}
for tag, file, model in (("normal", "data/test_big.npz", "memory+self"), ("unseen", "data/shifted_big.npz", "memory1")):
    q = load(file)
    S, P = q["states"], q["params"]
    N = len(S)
    eb, em = D[f"{tag if tag == 'normal' else 'shifted'}_base_err20"], D[f"{tag if tag == 'normal' else 'shifted'}_{model}_err20"]
    key = "normal" if tag == "normal" else "shifted"
    rel = em / eb - 1
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(eb), size=60, replace=False))
    recs = []
    for i in idx:
        t0, ep = T0S[i // N], i % N
        recs.append({"id": int(i), "episode": int(ep), "t0": int(t0),
                     "mass": round(float(P[ep, 0]), 2), "friction": round(float(P[ep, 1]), 2),
                     "elasticity": round(float(P[ep, 2]), 2),
                     "hist": r(S[ep, :t0 + 1, 4:6]), "agent_hist": r(S[ep, :t0 + 1, 0:2]),
                     "agent_future": r(S[ep, t0 + 1:t0 + 21, 0:2]),
                     "true": r(D[f"{key}_true_obj"][i]), "base": r(D[f"{key}_base_obj"][i]), "ra": r(D[f"{key}_{model}_obj"][i]),
                     "err_base": float(eb[i]), "err_ra": float(em[i]), "rel": round(float(rel[i]), 4)})
    out[tag] = recs
    out["meta"][f"{tag}_all"] = {"rollouts": int(len(eb)), "improved_frac": round(float((rel < 0).mean()), 4),
                                 "mean_rel": round(float(em.mean() / eb.mean() - 1), 4),
                                 "sample_improved": int(sum(x["rel"] < 0 for x in recs)),
                                 "mse_per_step": {k: r(D[f"{key}_{k}_mse"] * 1e3) for k in ("base", model)}}
json.dump(out, open("demo/rollouts.json", "w"), separators=(",", ":"))
print({k: v for k, v in out["meta"].items() if k.endswith("_all")})
