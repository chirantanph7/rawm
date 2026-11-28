"""Paired comparisons on the cached ensemble predictions (checkpoints/ens_preds.pt),
plus fused stage-1 retrieval: z-scored similarity summed over the 5 keys, fed to
each key's own head. Usage: python ens_stats.py -> results_seeds/ens_stats.json"""
import json

import torch

from data import load
from eval_ra import T0S, H, load_ra
from evaluate import load_model
from memory import Memory
from setkey import load_key
from train_ra import ra_inputs
from ens_eval import KEYS

R = 4


def per_rollout(p, true):
    return ((p[:, H - 1] - true[:, H - 1]) ** 2).mean(1)


def paired(e_a, e_b, n=4000):
    """Relative change of b vs a, paired bootstrap 95% CI and P(b worse than a)."""
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, len(e_a), (n, len(e_a)), generator=g)
    rel = e_b[idx].mean(1) / e_a[idx].mean(1) - 1
    return {"rel": (e_b.mean() / e_a.mean() - 1).item(),
            "ci95": [rel.quantile(0.025).item(), rel.quantile(0.975).item()],
            "p_not_better": (rel >= 0).float().mean().item()}


@torch.no_grad()
def main():
    c = torch.load("checkpoints/ens_preds.pt")
    preds, base_p, true = c["preds"], c["base"], c["true"]
    avg = lambda names, mode="dynkey": torch.stack([preds[(n, mode)][:R].mean(0) for n in names]).mean(0)
    mean_h = [f"mean{s}" for s in range(5)]
    self_h = [f"self{i}" for i in range(3)]
    e = lambda p: per_rollout(p, true)
    # "single" = average per-rollout error of the 5 single heads (what you'd expect from one seed)
    single = torch.stack([e(preds[(n, "dynkey")][:R].mean(0)) for n in mean_h]).mean(0)
    single_rand = torch.stack([e(preds[(n, "random")][:R].mean(0)) for n in mean_h]).mean(0)

    # Fused retrieval
    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test.npz")
    S, A = (torch.from_numpy(test[k]) for k in ("states", "actions"))
    ids = torch.arange(len(S))
    mems = {s: Memory([train], load_key(kp), wm=base) for s, kp in KEYS.items()}
    self_mem = Memory([test], load_key(KEYS[0]), wm=base)
    fused_eps = {}
    for t0 in T0S:
        tot = 0
        for mem in mems.values():
            _, sc = mem.search_episodes(mem.query_key(S[:, :t0 + 1], A[:, :t0]), 1)
            tot = tot + (sc - sc.mean(1, keepdim=True)) / sc.std(1, keepdim=True)
        fused_eps[t0] = tot
    fused = {}
    for s in KEYS:
        ra, a_ = load_ra(base, f"checkpoints/ra_memory_key{s}.pt")
        out = []
        for r in range(R):
            torch.manual_seed(1000 * s + r)
            per_t0 = []
            for t0 in T0S:
                eps = fused_eps[t0].topk(a_["m"], 1).indices
                ctx, ev, evm = ra_inputs("memory", mems[s], eps, self_mem, ids, t0, a_["k"], a_["n_ev"])
                per_t0.append(ra.decoder(ra.rollout(S[:, t0], A[:, t0:t0 + H], ctx_fn=ctx, evidence=ev, ev_mask=evm)))
            out.append(torch.cat(per_t0))
        fused[s] = torch.stack(out).mean(0)
    single_fused = torch.stack([e(fused[s]) for s in KEYS]).mean(0)
    ens_fused = e(torch.stack(list(fused.values())).mean(0))

    eb = e(base_p)
    rows = {
        "single mean head vs base": paired(eb, single),
        "single mean head, fused retrieval vs base": paired(eb, single_fused),
        "5-head ensemble vs base": paired(eb, e(avg(mean_h))),
        "5-head ensemble, fused retrieval vs base": paired(eb, ens_fused),
        "5 mean + 3 self ensemble vs base": paired(eb, e(avg(mean_h + self_h))),
        "--- gains": None,
        "fused retrieval vs own-key retrieval (single heads)": paired(single, single_fused),
        "5-head ensemble vs single head": paired(single, e(avg(mean_h))),
        "5-head ensemble vs single head [random retrieval]": paired(single_rand, e(avg(mean_h, "random"))),
        "+3 self heads vs 5-head ensemble": paired(e(avg(mean_h)), e(avg(mean_h + self_h))),
        "5 mean + 3 self vs 3 self ensemble": paired(e(avg(self_h)), e(avg(mean_h + self_h))),
        "learned vs random retrieval, both 5-head ensembles": paired(e(avg(mean_h, "random")), e(avg(mean_h))),
        "learned vs random retrieval, single heads": paired(single_rand, single),
    }
    for k, v in rows.items():
        if v is None:
            print(k); continue
        print(f"{k:55s} {v['rel']:+7.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]  P(no gain)={v['p_not_better']:.3f}")
    json.dump({k: v for k, v in rows.items() if v}, open("results_seeds/ens_stats.json", "w"), indent=2)


if __name__ == "__main__":
    main()
