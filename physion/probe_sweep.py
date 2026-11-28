"""Control: is kNN > probe just an untuned probe? Tune both readouts fairly, then test once.

Hyper-parameters are picked on a validation split of the readout clips (20%, stratified by
scenario, seed 0): probe weight decay over a log grid, kNN k over {1,5,10,25,50}. Both are then
refit on all readout clips and scored once on test, with a paired-bootstrap CI for the difference.
E2 (unseen scenario, pooled) is redone with the tuned settings (tuned on the no-G readout clips).

Usage:  python physion/probe_sweep.py physion/physion_feats.npz -> physion/probe_sweep.json
"""
import json
import sys

import numpy as np
import torch

from analyze import knn_predict, probe_predict, standardize
from extra import diff_ci

WDS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0)
KS = (1, 5, 10, 25, 50)


def val_split(sc, seed=0):
    g = np.random.default_rng(seed)
    val = np.zeros(len(sc), bool)
    for s in np.unique(sc):
        i = np.where(sc == s)[0]
        val[g.choice(i, size=len(i) // 5, replace=False)] = True
    return torch.from_numpy(val)


def tune(X, y, sc):
    """Pick wd and k on a validation split of (X, y). Returns (wd, k, val table)."""
    v = val_split(sc)
    a, b = standardize(X[~v], X[v])
    pa = {wd: (probe_predict(a, y[~v], b, wd=wd) == y[v]).float().mean().item() for wd in WDS}
    ka = {k: (knn_predict(a, y[~v], b, k)[0] == y[v]).float().mean().item() for k in KS}
    return max(pa, key=pa.get), max(ka, key=ka.get), {"probe_val": pa, "knn_val": ka}


def main(path):
    d = np.load(path, allow_pickle=False)
    y = torch.from_numpy(d["label"].astype(np.int64))
    sc_np = d["scenario"]
    names = sorted(set(sc_np.tolist()))
    sc = torch.tensor([names.index(s) for s in sc_np])
    tr, te = torch.from_numpy(d["split"] == "train"), torch.from_numpy(d["split"] == "test")
    out = {}
    for feat in ("vjepa", "pixel"):
        X = torch.from_numpy(d[feat].astype(np.float32))
        wd, k, table = tune(X[tr], y[tr], sc_np[tr.numpy()])
        xtr, xte = standardize(X[tr], X[te])
        cp = probe_predict(xtr, y[tr], xte, wd=wd) == y[te]
        ck = knn_predict(xtr, y[tr], xte, k)[0] == y[te]
        r = {"wd": wd, "k": k, **table, "test_probe": cp.float().mean().item(), "test_knn": ck.float().mean().item(),
             "knn - probe": diff_ci(ck, cp)}
        # E2 pooled with tuned readouts (tuned without G for the no-G rows, on all readout for the with-G rows)
        pooled = {k_: [] for k_ in ("probe_noG", "knn_noG", "knn_insert", "probe_retrained")}
        for gi in range(len(names)):
            o, g_te = tr & (sc != gi), te & (sc == gi)
            wd_o, k_o, _ = tune(X[o], y[o], sc_np[o.numpy()])
            a, b_, q = standardize(X[o], X[tr], X[g_te])
            pooled["probe_noG"].append(probe_predict(a, y[o], q, wd=wd_o) == y[g_te])
            pooled["knn_noG"].append(knn_predict(a, y[o], q, k_o)[0] == y[g_te])
            pooled["knn_insert"].append(knn_predict(b_, y[tr], q, k)[0] == y[g_te])
            a2, q2 = standardize(X[tr], X[g_te])
            pooled["probe_retrained"].append(probe_predict(a2, y[tr], q2, wd=wd) == y[g_te])
        pooled = {k_: torch.cat(v) for k_, v in pooled.items()}
        r["E2_acc"] = {k_: v.float().mean().item() for k_, v in pooled.items()}
        r["E2 insert - probe_retrained"] = diff_ci(pooled["knn_insert"], pooled["probe_retrained"])
        r["E2 insert - probe_noG"] = diff_ci(pooled["knn_insert"], pooled["probe_noG"])
        out[feat] = r
        print(feat, json.dumps({k_: v for k_, v in r.items()}, indent=1), flush=True)
    json.dump(out, open(__file__.replace("probe_sweep.py", "probe_sweep.json"), "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
