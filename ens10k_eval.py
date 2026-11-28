"""Test-time ensembling of the final 10k heads (idea from machine B's ens_eval.py), with controls.

Decoded state predictions are averaged over heads (no retraining). Paired-bootstrap CIs on h20 state error.
Key question after the controls: memory ≈ own history in distribution. Do they *complement* each other?
  memory ensemble  = RA[memory] heads for key seeds 0-2 (each with its own key)
  self ensemble    = RA[self] heads s0, s1
  control          = the same memory heads with RANDOM stage-1 retrieval, averaged with the self heads:
                     separates "averaging with any extra head" from "averaging in retrieved evidence".

Jobs (argv[1]):  normal  (test_big, memory = train)
                 shifted (shifted_big, memory = train + 300 shifted, memory head s0 with setkey_adapt300)
Usage:  python ens10k_eval.py normal -> results/ens10k_normal.json
"""
import json
import sys

import torch

from data import load
from eval_ra import H, T0S, bootstrap, load_ra
from evaluate import load_model
from memory import Memory
from setkey import load_key
from train_ra import ra_inputs, stage1_cache

SELF = ["checkpoints/ra_self_10k_s0.pt", "checkpoints/ra_self_10k_s1.pt"]


@torch.no_grad()
def predict(ra, a, variant, mem, self_mem, S, A, P, mode, seed):
    torch.manual_seed(seed)
    out = []
    for t0 in T0S:
        eps = stage1_cache(mem, S, A, [t0], a["m"], mode=mode, P=P)[t0] if variant == "memory" else None
        ctx, ev, evm = ra_inputs(variant, mem, eps, self_mem, torch.arange(len(S)), t0, a["k"], a["n_ev"])
        out.append(ra.decoder(ra.rollout(S[:, t0], A[:, t0:t0 + H], ctx_fn=ctx, evidence=ev, ev_mask=evm)))
    return torch.cat(out)


@torch.no_grad()
def main(job):
    base = load_model("checkpoints/wm_core.pt")
    train = load("data/train.npz")
    if job == "normal":
        q, mems = load("data/test_big.npz"), [train]
        MEM = [("checkpoints/setkey.pt", "checkpoints/ra_memory_10k_s0.pt"),
               ("checkpoints/setkey_s1.pt", "checkpoints/ra_memory_10k_s1.pt"),
               ("checkpoints/setkey_s2.pt", "checkpoints/ra_memory_10k_s2.pt")]
    else:
        q, mems = load("data/shifted_big.npz"), [train, load("data/shifted_memory.npz")]
        MEM = [("checkpoints/setkey_adapt300.pt", "checkpoints/ra_memory_10k_s0.pt")]
    S, A, P = (torch.from_numpy(q[k]) for k in ("states", "actions", "params"))
    true = torch.cat([S[:, t0 + 1:t0 + H + 1] for t0 in T0S])
    base_p = torch.cat([base.decoder(base.rollout(S[:, t0], A[:, t0:t0 + H])) for t0 in T0S])
    err = lambda p: ((p[:, H - 1] - true[:, H - 1]) ** 2).mean(1)
    preds = {}
    for i, (kp, hp) in enumerate(MEM):
        key = load_key(kp)
        mem, self_mem = Memory(mems, key, wm=base), Memory([q], key, wm=base)
        ra, a = load_ra(base, hp)
        for mode in ("dynkey", "random"):
            preds[f"mem{i}-{mode}"] = predict(ra, a, "memory", mem, self_mem, S, A, P, mode, seed=i)
        print("done", hp, flush=True)
    for j, sp in enumerate(SELF):
        ra, a = load_ra(base, sp)
        preds[f"self{j}"] = predict(ra, a, "self", mem, self_mem, S, A, P, "dynkey", seed=100 + j)
        print("done", sp, flush=True)

    avg = lambda names: torch.stack([preds[n] for n in names]).mean(0)
    M = [f"mem{i}-dynkey" for i in range(len(MEM))]
    R = [f"mem{i}-random" for i in range(len(MEM))]
    Sf = [f"self{j}" for j in range(len(SELF))]
    ens = {"single memory head (first)": preds[M[0]], "memory ensemble": avg(M), "self ensemble": avg(Sf),
           "memory + self ensemble": avg(M + Sf), "CONTROL random-retrieval + self ensemble": avg(R + Sf),
           "random-retrieval ensemble": avg(R)}
    out = {"vs_base": {}, "paired": {}}
    eb = err(base_p)
    for k, p in ens.items():
        out["vs_base"][k] = bootstrap(eb, err(p))
    for a_, b_ in (("memory ensemble", "single memory head (first)"), ("memory + self ensemble", "self ensemble"),
                   ("memory + self ensemble", "memory ensemble"),
                   ("CONTROL random-retrieval + self ensemble", "self ensemble"),
                   ("memory + self ensemble", "CONTROL random-retrieval + self ensemble")):
        out["paired"][f"{a_} vs {b_}"] = bootstrap(err(ens[b_]), err(ens[a_]))
    f = lambda b: f"{b['rel']:+.1%} [{b['ci95'][0]:+.1%}, {b['ci95'][1]:+.1%}]"
    for k, b in out["vs_base"].items():
        print(f"{k:45s} vs base {f(b)}")
    for k, b in out["paired"].items():
        print(f"{k:80s} {f(b)}")
    json.dump(out, open(f"results/ens10k_{job}.json", "w"), indent=2)


if __name__ == "__main__":
    main(sys.argv[1])
