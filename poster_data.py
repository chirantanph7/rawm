"""Data for poster figures: per-step error curves and example rollouts (final 10k heads).

normal:  test_big, memory = train. base, 2 self heads (avg), 3 memory heads (avg), memory + self ensemble.
shifted: shifted_big, memory = train + 300 shifted, adapted key. base, self (avg of 2), memory head s0.
Saves per-step state MSE (h = 1..20) and, for plotting, true/predicted object positions of every rollout.

Usage:  python poster_data.py -> results/poster_data.npz
"""
import numpy as np
import torch

from data import load
from eval_ra import H, T0S, load_ra
from ens10k_eval import predict
from evaluate import load_model
from memory import Memory
from setkey import load_key

SELF = ["checkpoints/ra_self_10k_s0.pt", "checkpoints/ra_self_10k_s1.pt"]


@torch.no_grad()
def run(q, mems, mem_runs, base):
    S, A, P = (torch.from_numpy(q[k]) for k in ("states", "actions", "params"))
    true = torch.cat([S[:, t0 + 1:t0 + H + 1] for t0 in T0S])
    out = {"true": true, "base": torch.cat([base.decoder(base.rollout(S[:, t0], A[:, t0:t0 + H])) for t0 in T0S])}
    mp = []
    for i, (kp, hp) in enumerate(mem_runs):
        key = load_key(kp)
        mem, self_mem = Memory(mems, key, wm=base), Memory([q], key, wm=base)
        ra, a = load_ra(base, hp)
        mp.append(predict(ra, a, "memory", mem, self_mem, S, A, P, "dynkey", seed=i))
    sp = []
    for j, path in enumerate(SELF):
        ra, a = load_ra(base, path)
        sp.append(predict(ra, a, "self", mem, self_mem, S, A, P, "dynkey", seed=100 + j))
    out["memory1"], out["memory"], out["self"] = mp[0], torch.stack(mp).mean(0), torch.stack(sp).mean(0)
    out["memory+self"] = torch.stack(mp + sp).mean(0)
    return out


if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train = load("data/train.npz")
    res = {}
    for tag, q, mems, runs in (
            ("normal", load("data/test_big.npz"), [train],
             [("checkpoints/setkey.pt", "checkpoints/ra_memory_10k_s0.pt"),
              ("checkpoints/setkey_s1.pt", "checkpoints/ra_memory_10k_s1.pt"),
              ("checkpoints/setkey_s2.pt", "checkpoints/ra_memory_10k_s2.pt")]),
            ("shifted", load("data/shifted_big.npz"), [train, load("data/shifted_memory.npz")],
             [("checkpoints/setkey_adapt300.pt", "checkpoints/ra_memory_10k_s0.pt")])):
        o = run(q, mems, runs, base)
        true = o.pop("true")
        res[f"{tag}_true_obj"] = true[..., 4:6].numpy()
        for k, p in o.items():
            res[f"{tag}_{k}_mse"] = ((p - true) ** 2).mean((0, 2)).numpy()          # per step, h = 1..H
            res[f"{tag}_{k}_obj"] = p[..., 4:6].numpy()
            res[f"{tag}_{k}_err20"] = ((p[:, -1] - true[:, -1]) ** 2).mean(1).numpy()
        print(tag, {k: f"{(res[f'{tag}_{k}_mse'][-1] / res[f'{tag}_base_mse'][-1] - 1):+.1%}" for k in o}, flush=True)
    np.savez_compressed("results/poster_data.npz", **res)
