"""Extra poster figures from real project data.
  pf_params.png   hidden-physics parameter space of every split (data/*.npz)
  pf_embed.png    PCA of the learned set-key document embeddings (train + 300 unseen episodes)
  pf_hist.png     per-rollout relative error change vs. base (results/poster_data.npz)
  pf_physion_e1.png  Physion overall accuracy (physion/probe_sweep.json, physion/physion_results.json)
Usage: python paper/poster_figs2.py
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, ".")
from data import load  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
DBLUE, GRAY, INK, MUTED, GRID = "#1c5cab", "#9a9992", "#1f1f1d", "#5f5e58", "#e6e5e0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.4, "legend.frameon": False})


def save(fig, name):
    fig.savefig(f"paper/pf_{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# 1. parameter space
tr, core, sh = load("data/train.npz"), load("data/train_core.npz"), load("data/shifted_big.npz")
fig, ax = plt.subplots(figsize=(6.6, 4.8))
for d, c, lab, a in ((tr, BLUE, "normal (head training, test)", 0.35), (core, GRAY, "core (world-model training)", 0.6),
                     (sh, ORANGE, "unseen (test only)", 0.35)):
    ax.scatter(d["params"][:, 0], d["params"][:, 1], s=7, color=c, alpha=a, label=lab, linewidths=0)
for (x0, x1, y0, y1), c in (((0.5, 2.0, 1.0, 3.0), BLUE), ((1.0, 1.5, 1.7, 2.3), INK), ((3.0, 5.0, 0.1, 0.4), ORANGE)):
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=c, lw=2.4))
ax.set_xlabel("object mass"); ax.set_ylabel("object friction (1/s)")
ax.set_xlim(0.3, 5.2); ax.set_ylim(0, 3.6)
leg = ax.legend(fontsize=17, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, markerscale=5, columnspacing=0.8, handletextpad=0.2)
for h in leg.legend_handles: h.set_alpha(1)
save(fig, "params")

# 2. set-key embedding space (PCA), coloured by hidden friction
from evaluate import load_model  # noqa: E402
from memory import Memory  # noqa: E402
from setkey import load_key  # noqa: E402
base = load_model("checkpoints/wm_core.pt")
smem = load("data/shifted_memory.npz")
mem = Memory([tr, smem], load_key("checkpoints/setkey_adapt300.pt"), wm=base)
E = mem.doc_emb.detach().numpy()
E = E - E.mean(0)
U, S, Vt = np.linalg.svd(E, full_matrices=False)
P = E @ Vt[:2].T
n = len(tr["params"])
fric = tr["params"][:, 1]
fig, ax = plt.subplots(figsize=(6.6, 4.8))
sc = ax.scatter(P[:n, 0], P[:n, 1], c=fric, cmap="Blues", vmin=0.3, vmax=3.0, s=10, linewidths=0)
ax.scatter(P[n:, 0], P[n:, 1], color=ORANGE, s=14, marker="^", linewidths=0, label="unseen (inserted)")
cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("friction (normal episodes)", fontsize=18)
cb.ax.tick_params(labelsize=16)
ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.set_xticks([]); ax.set_yticks([])
ax.legend(fontsize=17, loc="lower right", markerscale=2.5)
save(fig, "embed")

# 3. per-rollout error change vs base
D = np.load("results/poster_data.npz")
fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.4), sharey=True)
stats = {}
for ax, tag, k, title, c in ((axes[0], "normal", "memory+self", "normal physics", BLUE),
                             (axes[1], "shifted", "memory1", "unseen physics", ORANGE)):
    rel = D[f"{tag}_{k}_err20"] / D[f"{tag}_base_err20"] - 1
    frac = (rel < 0).mean(); stats[tag] = float(frac)
    ax.hist(np.clip(rel, -1, 1) * 100, bins=40, color=c, alpha=0.85)
    ax.axvline(0, color=INK, lw=1.6)
    ax.set_title(f"{title}\n{frac:.0%} of rollouts improved", fontsize=18, color=INK)

axes[0].set_ylabel("rollouts")
fig.supxlabel("Δ error vs. base model at step 20 (%, clipped at ±100)", fontsize=19, y=-0.07)
save(fig, "hist")
print("improved fraction", stats)

# 4. Physion overall accuracy (tuned readouts)
ps = json.load(open("physion/probe_sweep.json"))
rows = [("majority class", 0.505, GRAY), ("pixels: probe", ps["pixel"]["test_probe"], GRAY),
        ("pixels: kNN", ps["pixel"]["test_knn"], GRAY), ("V-JEPA 2: kNN", ps["vjepa"]["test_knn"], BLUE),
        ("V-JEPA 2: probe", ps["vjepa"]["test_probe"], DBLUE)]
fig, ax = plt.subplots(figsize=(6.6, 3.8))
y = np.arange(len(rows))[::-1]
for yi, (l, v, c) in zip(y, rows):
    ax.barh(yi, v, color=c, height=0.62)
    ax.text(v + 0.006, yi, f"{v:.3f}", va="center", fontsize=19)
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0.4, 0.82); ax.set_xlabel("test accuracy (1,035 clips)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True); ax.tick_params(axis="y", length=0)
save(fig, "physion_e1")
print("saved")
