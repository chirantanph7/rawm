"""Plot true vs predicted trajectories for a few episodes (sanity check / poster figure).

Usage:  python plot_rollout.py [--split shifted --start 10 --H 30]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import load
from evaluate import load_model, const_vel

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/wm_base.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--start", type=int, default=10)
    ap.add_argument("--H", type=int, default=30)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = load(f"data/{args.split}.npz")
    model = load_model(args.ckpt)
    S = torch.from_numpy(d["states"])
    A = torch.from_numpy(d["actions"])
    # Pick episodes where the object actually moves during the window.
    t0, t1 = args.start, args.start + args.H
    moving = (S[:, t0:t1, 6:8].norm(dim=-1) > 0.05).any(1).nonzero().squeeze(1)[: args.n]

    fig, axes = plt.subplots(1, len(moving), figsize=(3 * len(moving), 3.2))
    with torch.no_grad():
        pred = model.decoder(model.rollout(S[moving, t0], A[moving, t0:t1]))
        cv = const_vel(S[moving, t0], args.H)
    for ax, i, p, c in zip(axes, moving.tolist(), pred, cv):
        true = S[i, t0:t1 + 1]
        ax.plot(true[:, 4], true[:, 5], "k-", lw=2, label="object (true)")
        ax.plot(p[:, 4], p[:, 5], "r--", lw=1.5, label="object (world model)")
        ax.plot(c[:, 4], c[:, 5], "b:", lw=1, label="object (const-vel)")
        ax.plot(true[:, 0], true[:, 1], color="0.7", lw=1, label="agent (true)")
        ax.scatter(true[0, 4], true[0, 5], c="k", s=15)
        m, mu, e = d["params"][i]
        ax.set_title(f"mass={m:.1f} fric={mu:.2f} e={e:.1f}", fontsize=8)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    axes[0].legend(fontsize=6, loc="lower left")
    fig.suptitle(f"{args.split}: {args.H}-step open-loop rollouts", fontsize=10)
    fig.tight_layout()
    out = args.out or f"results/rollouts_{args.split}.png"
    fig.savefig(out, dpi=150)
    print("saved", out)
