"""Evaluate multi-key heads (train_ra_multikey.py) on the normal test, memory = train,
and compare (paired) with the cached 5-head ensemble from ens_eval.py.
Usage: python ens_multikey.py -> results_seeds/ens_multikey.json"""
import glob
import json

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


@torch.no_grad()
def main():
    c = torch.load("checkpoints/ens_preds.pt")
    preds, base_p, true = c["preds"], c["base"], c["true"]
    e = lambda p: per_rollout(p, true)
    avg = lambda names, mode="dynkey": torch.stack([preds[(n, mode)][:R].mean(0) for n in names]).mean(0)
    mean_h = [f"mean{s}" for s in range(5)]
    self_h = [f"self{i}" for i in range(3)]
    single = torch.stack([e(preds[(n, "dynkey")][:R].mean(0)) for n in mean_h]).mean(0)

    base = load_model("checkpoints/wm_core.pt")
    train, test = load("data/train.npz"), load("data/test.npz")
    S, A, P = (torch.from_numpy(test[k]) for k in ("states", "actions", "params"))
    ids = torch.arange(len(S))
    mems = {s: Memory([train], load_key(kp), wm=base) for s, kp in KEYS.items()}
    self_mem = Memory([test], load_key(KEYS[0]), wm=base)

    mk = {}   # (head, key or 'random'/'oracle') -> (N*3, H, 8)
    heads = sorted(glob.glob("checkpoints/ra_memory_multikey_s*.pt"))
    for hi, path in enumerate(heads):
        ra, a_ = load_ra(base, path)
        for s in list(KEYS) + ["random", "oracle"]:
            mem = mems[s] if s in KEYS else mems[0]
            mode = "dynkey" if s in KEYS else s
            out = []
            for r in range(R):
                torch.manual_seed(1000 * (s if s in KEYS else 7) + r + 100 * hi)
                per_t0 = []
                for t0 in T0S:
                    eps = stage1_cache(mem, S, A, [t0], a_["m"], mode=mode, P=P)[t0]
                    ctx, ev, evm = ra_inputs("memory", mem, eps, self_mem, ids, t0, a_["k"], a_["n_ev"])
                    per_t0.append(ra.decoder(ra.rollout(S[:, t0], A[:, t0:t0 + H], ctx_fn=ctx, evidence=ev, ev_mask=evm)))
                out.append(torch.cat(per_t0))
            mk[(hi, s)] = torch.stack(out).mean(0)
        print("done", path, flush=True)

    eb = e(base_p)
    nh = len(heads)
    mk_single = torch.stack([e(mk[(h, s)]) for h in range(nh) for s in KEYS]).mean(0)
    mk_keyavg = [torch.stack([mk[(h, s)] for s in KEYS]).mean(0) for h in range(nh)]
    mk_keyavg_err = torch.stack([e(p) for p in mk_keyavg]).mean(0)          # one head, averaged over 5 keys
    mk_all = torch.stack(mk_keyavg).mean(0)                                 # all heads x 5 keys
    ens5 = avg(mean_h)
    self3 = avg(self_h)
    rows = {
        "multikey head, one key (avg over heads, keys) vs base": paired(eb, mk_single),
        "multikey head, avg over 5 keys (avg over heads) vs base": paired(eb, mk_keyavg_err),
        "multikey head, random retrieval vs base": paired(eb, torch.stack([e(mk[(h, 'random')]) for h in range(nh)]).mean(0)),
        "multikey head, oracle retrieval vs base": paired(eb, torch.stack([e(mk[(h, 'oracle')]) for h in range(nh)]).mean(0)),
        f"{nh} multikey heads x 5 keys vs base": paired(eb, e(mk_all)),
        f"{nh} multikey heads x 5 keys + 3 self vs base": paired(eb, e((5 * mk_all + 3 * self3) / 8)),  # same 5:3 weighting as the ensemble,
        "--- comparisons": None,
        "multikey + self vs 5 mean + 3 self ensemble": paired(e(avg(mean_h + self_h)), e((5 * mk_all + 3 * self3) / 8)),
        "multikey head, one key vs matched single-key head": paired(single, mk_single),
        "multikey head avg over 5 keys vs matched single-key head": paired(single, mk_keyavg_err),
        "multikey head avg over 5 keys vs 5-head ensemble": paired(e(ens5), mk_keyavg_err),
        f"{nh} multikey heads x 5 keys vs 5-head ensemble": paired(e(ens5), e(mk_all)),
    }
    for k, v in rows.items():
        if v is None:
            print(k); continue
        print(f"{k:58s} {v['rel']:+7.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]  P(no gain)={v['p_not_better']:.3f}")
    json.dump({k: v for k, v in rows.items() if v}, open("results_seeds/ens_multikey.json", "w"), indent=2)


if __name__ == "__main__":
    main()
