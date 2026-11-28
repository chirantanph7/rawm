"""Main experiment: does retrieval improve prediction, and can the memory adapt
the model to new physics without any retraining?

Settings (query episodes -> memory contents):
    test            normal-physics test   -> train
    shifted +0      shifted test          -> train                   (no new experience)
    shifted +n      shifted test          -> train + n shifted_memory episodes
                                             (memory insertion only, no gradient steps)

Methods (all share the same frozen base model):
    base              no retrieval
    kNN-correct       base + mean base-error of k retrieved transitions (no learning)
    RA[self]          evidence from the episode's own history only (no long-term memory)
    RA[memory]        long-term memory only (ours, retrieval-only)
    RA[both]          long-term memory + own history (ours, full)
    ...-random        same head, random stage-1 episodes
    ...-oracle        same head, stage-1 by TRUE physics (upper bound on retrieval)

Rollouts start at t0 in T0S using the episode's own history up to t0 as the
query, and run open-loop for 20 steps. Errors are in state space via the
decoder probe. Significance: paired bootstrap over query rollouts (95% CI of
the relative error change vs base).

Usage:  python eval_ra.py -> results/ra_eval.json
"""
import argparse
import json
import os

import torch

from data import load
from evaluate import load_model, HORIZONS, errors
from memory import Memory, load_dynkey
from setkey import load_key
from model import RAWorldModel
from train_ra import stage1_cache, ra_inputs

T0S = (12, 24, 36)
H = max(HORIZONS)
N_SHIFT = (0, 10, 50, 300)


def load_ra(base, path):
    ck = torch.load(path)
    m = RAWorldModel(base, ck["item_dim"], sources=ck.get("sources", 1), ev_enc=ck.get("ev_enc", "mean"))
    missing, unexpected = m.load_state_dict(ck["state_dict"], strict=False)
    assert not unexpected and all(k.startswith("base.") for k in missing), (missing, unexpected)
    return m.eval(), ck["args"]


def subset(d, n):
    return {k: v[:n] for k, v in d.items()}


def bootstrap(err_a, err_b, n=2000):
    """Relative change of mean error, b vs a, with a paired-bootstrap 95% CI."""
    idx = torch.randint(0, len(err_a), (n, len(err_a)))
    rel = err_b[idx].mean(1) / err_a[idx].mean(1) - 1
    return {"rel": (err_b.mean() / err_a.mean() - 1).item(),
            "ci95": [rel.quantile(0.025).item(), rel.quantile(0.975).item()]}


@torch.no_grad()
def run_setting(query, mem_datasets, base, models, dk, return_per=False):
    torch.manual_seed(0)
    S, A, P = (torch.from_numpy(query[k]) for k in ("states", "actions", "params"))
    N = len(S)
    mem = Memory(mem_datasets, dk, wm=base)
    self_mem = Memory([query], dk, wm=base)
    n_train = len(mem_datasets[0]["states"])
    any_args = next(iter(models.values()))[1]
    m, k, n_ev = any_args["m"], any_args["k"], any_args["n_ev"]

    preds, trues, frac_new = {}, [], []
    add = lambda name, x: preds.setdefault(name, []).append(base.decoder(x))
    for t0 in T0S:
        s0, a, true = S[:, t0], A[:, t0:t0 + H], S[:, t0 + 1:t0 + H + 1]
        trues.append(true)
        eps = {mode: stage1_cache(mem, S, A, [t0], m, mode=mode, P=P)[t0]
               for mode in ("dynkey", "random", "oracle")}
        frac_new.append((eps["dynkey"] >= n_train).float().mean().item())
        ids = torch.arange(N)

        add("base", base.rollout(s0, a))
        f = mem.ctx_fn(eps["dynkey"], k)
        z, zs, Z = base.encode(s0), [], base.z_dim
        for t in range(H):
            z = base.step(z, a[:, t]) + f(z, a[:, t])[..., Z + 2:].mean(1)
            zs.append(z)
        add("kNN-correct", torch.stack(zs, 1))

        for variant, (ra, _) in models.items():
            modes = ["dynkey"] + (["random", "oracle"] if variant != "self" else [])
            for mode in modes:
                ctx, ev, evm = ra_inputs(variant, mem, eps[mode], self_mem, ids, t0, k, n_ev)
                suffix = "" if mode == "dynkey" else f"-{mode}"
                add(f"RA[{variant}]{suffix}", ra.rollout(s0, a, ctx_fn=ctx, evidence=ev, ev_mask=evm))

    true = torch.cat(trues)
    preds = {name: torch.cat(p) for name, p in preds.items()}
    res = {name: errors(p, true) for name, p in preds.items()}
    # Paired bootstrap vs base on per-rollout squared error at h=10 and h=20.
    sig = {}
    for h in (10, 20):
        per = {name: ((p[:, h - 1] - true[:, h - 1]) ** 2) for name, p in preds.items()}
        for name in preds:
            if name != "base":
                sig.setdefault(name, {})[f"h{h}_state"] = bootstrap(per["base"].mean(1), per[name].mean(1))
                sig[name][f"h{h}_obj_pos"] = bootstrap(per["base"][:, 4:6].mean(1), per[name][:, 4:6].mean(1))
    res["_vs_base"] = sig
    if return_per:   # per-rollout h20 state error, for paired tests between methods (not JSON-serializable)
        res["_per_h20"] = {name: ((p[:, H - 1] - true[:, H - 1]) ** 2).mean(1) for name, p in preds.items()}
    res["_frac_retrieved_from_new_experience"] = sum(frac_new) / len(frac_new)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/wm_core.pt")
    ap.add_argument("--key", choices=["dynkey", "setkey"], default="setkey", help="stage-1 retrieval key")
    ap.add_argument("--key_path", default="checkpoints/setkey.pt")
    ap.add_argument("--variants", nargs="+", default=["self", "memory", "both"])
    ap.add_argument("--out", default="results/ra_eval.json")
    ap.add_argument("--ckpt_suffix", default="", help="load checkpoints/ra_{variant}{suffix}.pt")
    args = ap.parse_args()
    base = load_model(args.base)
    models = {v: load_ra(base, f"checkpoints/ra_{v}{args.ckpt_suffix}.pt") for v in args.variants}
    dk = load_key(args.key_path) if args.key == "setkey" else load_dynkey()
    train, test = load("data/train.npz"), load("data/test.npz")
    shifted, shifted_mem = load("data/shifted.npz"), load("data/shifted_memory.npz")

    results = {"test": run_setting(test, [train], base, models, dk)}
    for n in N_SHIFT:
        mems = [train] + ([subset(shifted_mem, n)] if n else [])
        results[f"shifted +{n}"] = run_setting(shifted, mems, base, models, dk)

    for setting, r in results.items():
        print(f"\n== {setting} ==  (stage-1 picks from new experience: "
              f"{r['_frac_retrieved_from_new_experience']:.0%})")
        print(f"{'method':20s}{'state h10':>11s}{'state h20':>11s}{'obj h10':>9s}{'obj h20':>9s}"
              f"   {'Δstate h20 vs base [95% CI]':>32s}")
        for name, e in r.items():
            if name.startswith("_"):
                continue
            line = (f"{name:20s}{e['h10']['state'] * 1e3:11.3f}{e['h20']['state'] * 1e3:11.3f}"
                    f"{e['h10']['obj_pos'] * 1e3:9.3f}{e['h20']['obj_pos'] * 1e3:9.3f}")
            if name in r["_vs_base"]:
                b = r["_vs_base"][name]["h20_state"]
                line += f"   {b['rel']:+7.1%} [{b['ci95'][0]:+.1%}, {b['ci95'][1]:+.1%}]"
            print(line)

    os.makedirs("results", exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print("\nsaved", args.out)
