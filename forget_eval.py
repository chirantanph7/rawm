"""Forgetting: after adapting to shifted physics with n episodes, how does each system do
back on NORMAL physics (data/test_big.npz)?
  base-FT on n shifted episodes   (the world model's weights change)
  RA (10k head) + key adapted on the n, memory = train + n shifted   (world model frozen)
Reference: base −0%, RA 10k head with original key −26.6%.

Usage:  python forget_eval.py -> results/forget_eval.json
"""
import argparse
import json

import torch

from adapt import finetune_base
from data import load
from eval_ra import bootstrap, load_ra, run_setting
from evaluate import load_model
from setkey import load_key

if __name__ == "__main__":
    base = load_model("checkpoints/wm_core.pt")
    train, smem, q = load("data/train.npz"), load("data/shifted_memory.npz"), load("data/test_big.npz")
    S, A = torch.from_numpy(q["states"]), torch.from_numpy(q["actions"])
    ft_args = argparse.Namespace(steps=300, bs=64, lr=1e-4, H=16)
    out = {}
    for n, kp in ((10, "checkpoints/setkey_adapt10.pt"), (50, "checkpoints/setkey_adapt50.pt"), (300, "checkpoints/setkey_adapt300.pt")):
        sub = {k: v[:n] for k, v in smem.items()}
        ft = finetune_base(base, sub, ft_args)
        eb, ef = [], []
        with torch.no_grad():
            for t0 in (12, 24, 36):
                s0, a, true = S[:, t0], A[:, t0:t0 + 20], S[:, t0 + 1:t0 + 21]
                eb.append(((base.decoder(base.rollout(s0, a)) - true) ** 2)[:, -1].mean(1))
                ef.append(((ft.decoder(ft.rollout(s0, a)) - true) ** 2)[:, -1].mean(1))
        res = {"base-FT on normal": bootstrap(torch.cat(eb), torch.cat(ef))}
        r = run_setting(q, [train, sub], base, {"memory": load_ra(base, "checkpoints/ra_memory_10k_s0.pt")}, load_key(kp))["_vs_base"]
        res["RA + adapted key on normal"] = r["RA[memory]"]["h20_state"]
        out[n] = res
        print(f"n={n:3d}  " + "  ".join(f"{k} {v['rel']:+.1%} [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]" for k, v in res.items()), flush=True)
    json.dump(out, open("results/forget_eval.json", "w"), indent=2)
