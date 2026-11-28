"""Significance and robustness checks for the Physion results (CPU, seconds).

1. Paired bootstrap CIs (2000 resamples over test clips) for the accuracy *differences* that the
   paper claims: kNN vs probe, V-JEPA vs pixel, and, pooled over all held-out scenarios in E2,
   memory insertion vs no-G memory / no-G probe / retrained probe.
2. Clean subset: dominoes + support. The extraction note reports no positive clip in these two
   scenarios touching inside the observation window, so their accuracies cannot come from seeing contact.
3. Near-duplicate check: max cosine similarity of each test clip to the readout memory.

Usage:  python physion/extra.py physion/physion_feats.npz -> physion/physion_extra.json
"""
import json
import sys

import numpy as np
import torch

from analyze import knn_predict, probe_predict, standardize


def diff_ci(correct_a, correct_b, n=2000, seed=0):
    a, b = correct_a.float(), correct_b.float()
    g = torch.Generator().manual_seed(seed)
    i = torch.randint(0, len(a), (n, len(a)), generator=g)
    bs = (a[i] - b[i]).mean(1)
    return {"diff": (a - b).mean().item(), "ci95": [bs.quantile(0.025).item(), bs.quantile(0.975).item()],
            "p_le_0": (bs <= 0).float().mean().item(), "n": len(a)}


def main(path):
    d = np.load(path, allow_pickle=False)
    y = torch.from_numpy(d["label"].astype(np.int64))
    names = sorted(set(d["scenario"].tolist()))
    sc = torch.tensor([names.index(s) for s in d["scenario"]])
    tr, te = torch.from_numpy(d["split"] == "train"), torch.from_numpy(d["split"] == "test")
    out = {"E1": {}, "E2_pooled": {}, "clean_subset": {}, "near_duplicates": {}}
    correct = {}
    for feat in ("vjepa", "pixel"):
        X = torch.from_numpy(d[feat].astype(np.float32))
        xtr, xte = standardize(X[tr], X[te])
        correct[feat, "probe"] = probe_predict(xtr, y[tr], xte) == y[te]
        correct[feat, "knn"] = knn_predict(xtr, y[tr], xte, 10)[0] == y[te]
        if feat == "vjepa":
            mx = (xte @ xtr.T).max(1).values
            out["near_duplicates"] = {"max_cos_median": mx.median().item(), "max_cos_max": mx.max().item(),
                                      "n_test_cos_gt_0.99": int((mx > 0.99).sum())}
        # E2 pooled over held-out scenarios (same protocol as analyze.py)
        pooled = {k: [] for k in ("probe_noG", "knn_noG", "knn_insert", "probe_retrained")}
        for gi in range(len(names)):
            o, g_te = tr & (sc != gi), te & (sc == gi)
            a, b_, q = standardize(X[o], X[tr], X[g_te])
            pooled["probe_noG"].append(probe_predict(a, y[o], q) == y[g_te])
            pooled["knn_noG"].append(knn_predict(a, y[o], q, 10)[0] == y[g_te])
            pooled["knn_insert"].append(knn_predict(b_, y[tr], q, 10)[0] == y[g_te])
            a2, q2 = standardize(X[tr], X[g_te])
            pooled["probe_retrained"].append(probe_predict(a2, y[tr], q2) == y[g_te])
        pooled = {k: torch.cat(v) for k, v in pooled.items()}
        out["E2_pooled"][feat] = {
            "acc": {k: v.float().mean().item() for k, v in pooled.items()},
            "insert - knn_noG": diff_ci(pooled["knn_insert"], pooled["knn_noG"]),
            "insert - probe_noG": diff_ci(pooled["knn_insert"], pooled["probe_noG"]),
            "insert - probe_retrained": diff_ci(pooled["knn_insert"], pooled["probe_retrained"]),
        }
    out["E1"]["vjepa kNN - vjepa probe"] = diff_ci(correct["vjepa", "knn"], correct["vjepa", "probe"])
    out["E1"]["vjepa kNN - pixel kNN"] = diff_ci(correct["vjepa", "knn"], correct["pixel", "knn"])
    out["E1"]["vjepa probe - pixel probe"] = diff_ci(correct["vjepa", "probe"], correct["pixel", "probe"])
    sc_te = sc[te]
    clean = (sc_te == names.index("dominoes")) | (sc_te == names.index("support"))
    for k, v in correct.items():
        c = v[clean].float()
        out["clean_subset"][" ".join(k)] = {"acc": c.mean().item(), "n": int(clean.sum())}
    out["clean_subset"]["vjepa kNN - vjepa probe"] = diff_ci(correct["vjepa", "knn"][clean], correct["vjepa", "probe"][clean])
    return out


if __name__ == "__main__":
    out = main(sys.argv[1])
    print(json.dumps(out, indent=1))
    json.dump(out, open(__file__.replace("extra.py", "physion_extra.json"), "w"), indent=2)
