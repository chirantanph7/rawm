"""Retrieval experiments on real physics video (Physion, frozen V-JEPA 2 features).
CPU only. Input: the .npz written by extract.py.

Task: Physion object-contact prediction (OCP). The model sees the start of a clip
and must say whether two cued objects will touch later (binary).

E1  Retrieval vs a trained probe. Memory = all readout (train) clips.
    kNN:    retrieve the k most similar memory clips (cosine), predict the
            (similarity-weighted) majority of their labels.
    probe:  logistic regression on the same features (the standard Physion readout).
    Also: the non-learned pixel feature, and the majority-class rate.
    IR view: relevant = same contact outcome. P@10, MRR, and how often the top
    10 are from the same scenario.

E2  Memory insertion on an unseen scenario (the real-video version of our
    "adapt without retraining" question). For each scenario G:
      probe trained without G               (no G experience)
      kNN, memory without G                 (no G experience)
      kNN, memory + G's readout clips       (insert G experience, no training)
      probe retrained with G                (reference: standard training)
    Score: accuracy on G's test clips.

All accuracies carry bootstrap 95% CIs over test clips.

Usage:  python analyze.py physion_feats.npz -> physion_results.json
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

KS = (1, 5, 10, 25, 50)


def standardize(train, *others):
    mu, sd = train.mean(0), train.std(0) + 1e-6
    return [F.normalize((x - mu) / sd, dim=-1) for x in (train, *others)]


def knn_predict(mem, mem_y, q, k):
    sim = q @ mem.T
    s, idx = sim.topk(k, dim=1)
    w = torch.softmax(s / 0.05, 1)
    return ((w * mem_y[idx].float()).sum(1) > 0.5).long(), idx


def probe_predict(x, y, q, epochs=300, wd=1e-3):
    w = torch.zeros(x.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=epochs, line_search_fn="strong_wolfe")
    pos = y.float().mean().clamp(0.05, 0.95)
    weight = torch.where(y == 1, 0.5 / pos, 0.5 / (1 - pos))       # balance classes

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ w + b, y.float(), weight=weight) + wd * w.square().sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return ((q @ w + b) > 0).long()


def acc_ci(pred, y, n=2000, seed=0):
    c = (pred == y).float()
    g = torch.Generator().manual_seed(seed)
    bs = c[torch.randint(0, len(c), (n, len(c)), generator=g)].mean(1)
    return {"acc": c.mean().item(), "ci95": [bs.quantile(0.025).item(), bs.quantile(0.975).item()], "n": len(c)}


def ir_metrics(idx, mem_y, mem_sc, q_y, q_sc, k=10):
    rel = (mem_y[idx[:, :k]] == q_y[:, None])
    first = torch.where(rel.any(1), rel.float().argmax(1) + 1.0, torch.full((len(rel),), float("inf")))
    return {"P@10 (same outcome)": rel.float().mean().item(), "MRR (same outcome)": (1 / first).mean().item(),
            "same scenario@10": (mem_sc[idx[:, :k]] == q_sc[:, None]).float().mean().item()}


def run(path):
    d = np.load(path, allow_pickle=False)
    split, y = d["split"], torch.from_numpy(d["label"].astype(np.int64))
    sc_names = sorted(set(d["scenario"].tolist()))
    sc = torch.tensor([sc_names.index(s) for s in d["scenario"]])
    tr, te = torch.from_numpy(split == "train"), torch.from_numpy(split == "test")
    out = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "scenarios": sc_names,
           "test_positive_rate": y[te].float().mean().item(), "obs_frames": int(d["obs_frames"]), "E1": {}, "E2": {}}
    majority = int(y[tr].float().mean() > 0.5)
    out["E1"]["majority class"] = acc_ci(torch.full_like(y[te], majority), y[te])
    for feat in ("vjepa", "pixel"):
        X = torch.from_numpy(d[feat].astype(np.float32))
        xtr, xte = standardize(X[tr], X[te])
        r = {"probe": acc_ci(probe_predict(xtr, y[tr], xte), y[te])}
        for k in KS:
            p, idx = knn_predict(xtr, y[tr], xte, k)
            r[f"kNN k={k}"] = acc_ci(p, y[te])
        g = torch.Generator().manual_seed(0)
        ridx = torch.randint(0, int(tr.sum()), (int(te.sum()), 10), generator=g)
        r["IR: retrieval"] = ir_metrics(idx, y[tr], sc[tr], y[te], sc[te])
        r["IR: random"] = ir_metrics(ridx, y[tr], sc[tr], y[te], sc[te])
        out["E1"][feat] = r

        e2 = {}
        for gi, gname in enumerate(sc_names):
            other_tr, g_tr, g_te = tr & (sc != gi), tr & (sc == gi), te & (sc == gi)
            if g_te.sum() == 0 or g_tr.sum() == 0:
                continue
            a, b_, q = standardize(X[other_tr], X[tr], X[g_te])       # stats from the no-G memory
            res = {"probe without G": acc_ci(probe_predict(a, y[other_tr], q), y[g_te]),
                   "kNN memory without G": acc_ci(knn_predict(a, y[other_tr], q, 10)[0], y[g_te]),
                   "kNN memory + G inserted": acc_ci(knn_predict(b_, y[tr], q, 10)[0], y[g_te])}
            a2, q2 = standardize(X[tr], X[g_te])
            res["probe retrained with G"] = acc_ci(probe_predict(a2, y[tr], q2), y[g_te])
            e2[gname] = res
        out["E2"][feat] = e2
    return out


def show(out):
    print(f"train {out['n_train']}  test {out['n_test']}  scenarios {out['scenarios']}  "
          f"test positive rate {out['test_positive_rate']:.2f}  obs_frames {out['obs_frames']}")
    fmt = lambda r: f"{r['acc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]"
    print("\nE1  accuracy on all test clips")
    print(f"  majority class           {fmt(out['E1']['majority class'])}")
    for feat in ("vjepa", "pixel"):
        for name, r in out["E1"][feat].items():
            print(f"  {feat:6s} {name:18s} " + (fmt(r) if "acc" in r else "  ".join(f"{k} {v:.3f}" for k, v in r.items())))
    print("\nE2  accuracy on an unseen scenario G")
    for feat in ("vjepa", "pixel"):
        for g, res in out["E2"][feat].items():
            print(f"  {feat:6s} {g:10s} " + "  ".join(f"{k}: {r['acc']:.3f}" for k, r in res.items()))
        rows = list(out["E2"][feat].values())
        if rows:
            print(f"  {feat:6s} {'MEAN':10s} " + "  ".join(f"{k}: {np.mean([r[k]['acc'] for r in rows]):.3f}" for k in rows[0]))


if __name__ == "__main__":
    out = run(sys.argv[1])
    show(out)
    dst = sys.argv[2] if len(sys.argv) > 2 else "physion_results.json"
    json.dump(out, open(dst, "w"), indent=2)
    print("\nsaved", dst)
