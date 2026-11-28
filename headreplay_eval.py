"""Fine-tune the RA head (not the world model) on n shifted episodes + normal replay.
The head conditions on retrieved evidence, so it can in principle serve both regimes,
which a context-free predictor can't. Memory = train + n shifted; key adapted on the n episodes.
Same budget as base-FT (300 steps, bs 64, lr 1e-4, H=16). Scored on shifted_big and test_big.

Usage:  python headreplay_eval.py -> results/headreplay_eval.json
"""
import argparse
import copy
import json

import numpy as np
import torch
import torch.nn.functional as F

from adapt import fit
from data import load
from eval_ra import load_ra, run_setting
from evaluate import load_model
from memory import Memory
from setkey import load_key
from train_ra import ra_inputs, stage1_cache

import sys
FULL = "--full_replay" in sys.argv   # replay pool = all train episodes (default: max(n, 50))
def _opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
NEW_FRAC, LR, ONLY_N = _opt("--new_frac", 0.5), _opt("--lr", 1e-4), _opt("--n", 0)
SEED = _opt("--seed", 0)   # sampling seed (head stays s0: adapted keys derive from the s0 key)
OFF = _opt("--offset", 0)   # new episodes = smem[OFF:OFF+n]; key adapted on the same ones
MODE = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "learned"   # learned | random | self (controls)
KEYS = {10: "checkpoints/setkey_adapt10.pt", 50: "checkpoints/setkey_adapt50.pt", 300: "checkpoints/setkey_adapt300.pt"}

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    ra0, a = load_ra(base, "checkpoints/ra_self_10k_s0.pt" if MODE == "self" else "checkpoints/ra_memory_10k_s0.pt")
    train, smem = load("data/train.npz"), load("data/shifted_memory.npz")
    qs, qn = load("data/shifted_big.npz"), load("data/test_big.npz")
    args = argparse.Namespace(steps=300, bs=64, lr=LR, H=16)
    n_train = len(train["states"])
    rng = np.random.default_rng(0)
    out = {}
    for n, kp in KEYS.items():
        if ONLY_N and n != ONLY_N:
            continue
        sub = {k: smem[k][OFF:OFF + n] for k in ("states", "actions", "params")}
        key = load_key(kp if not OFF else f"checkpoints/setkey_adapt{n}_o{OFF}.pt")
        mem = Memory([train, sub], key, wm=base)
        idx = np.arange(n_train) if FULL else rng.choice(n_train, size=max(n, 50), replace=False)
        ids = torch.cat([n_train + torch.arange(n), torch.from_numpy(idx)])          # memory ids of training queries
        is_new = torch.cat([torch.ones(n, dtype=torch.bool), torch.zeros(len(idx), dtype=torch.bool)])
        S, A = mem.S[ids], mem.A[ids]
        cache = stage1_cache(mem, S, A, (12, 20, 28, 36, 44), a["m"], exclude=ids, mode="random" if MODE == "random" else "dynkey")
        ra = copy.deepcopy(ra0)
        g = torch.Generator().manual_seed(SEED)
        w = torch.where(is_new, NEW_FRAC / n, (1 - NEW_FRAC) / len(idx))             # new vs replay mix

        def loss_fn(b, t0):
            b = torch.multinomial(w, len(b), replacement=True, generator=g)
            s, act = S[b, t0:t0 + args.H + 1], A[b, t0:t0 + args.H]
            variant = "self" if MODE == "self" else "memory"
            ctx, ev, evm = ra_inputs(variant, mem, cache[t0][b], mem, ids[b], t0, a["k"], a["n_ev"])
            with torch.no_grad():
                tgt = ra.target_encoder(s[:, 1:])
            return F.mse_loss(ra.rollout(s[:, 0], act, ctx_fn=ctx, evidence=ev, ev_mask=evm), tgt)
        fit([p for p in ra.parameters() if p.requires_grad], loss_fn, len(ids), args)
        ra.eval()
        res = {}
        for name, q, mems in (("shifted", qs, [train, sub]), ("normal", qn, [train, sub])):
            if MODE == "self":
                r = run_setting(q, mems, base, {"self": (ra, a)}, key)["_vs_base"]
                res[name] = res[name + " oracle"] = r["RA[self]"]["h20_state"]
                continue
            r = run_setting(q, mems, base, {"memory": (ra, a)}, key)["_vs_base"]
            res[name] = r["RA[memory]-random" if MODE == "random" else "RA[memory]"]["h20_state"]
            res[name + " oracle"] = r["RA[memory]-oracle"]["h20_state"]
        out[n] = res
        print(f"n={n:3d}  [{MODE}] head-FT+replay: shifted {res['shifted']['rel']:+.1%} [{res['shifted']['ci95'][0]:+.1%}, {res['shifted']['ci95'][1]:+.1%}]"
              f"  normal {res['normal']['rel']:+.1%} [{res['normal']['ci95'][0]:+.1%}, {res['normal']['ci95'][1]:+.1%}]"
              f"  (oracle: shifted {res['shifted oracle']['rel']:+.1%}, normal {res['normal oracle']['rel']:+.1%})", flush=True)
    tag = f"_nf{NEW_FRAC}_lr{LR}_n{ONLY_N}" if (NEW_FRAC != 0.5 or LR != 1e-4 or ONLY_N) else ""
    tag += (f"_{MODE}" if MODE != "learned" else "") + (f"_seed{SEED}" if SEED else "") + (f"_o{OFF}" if OFF else "")
    json.dump(out, open(f"results/headreplay_{'full' if FULL else 'small'}{tag}.json", "w"), indent=2)
