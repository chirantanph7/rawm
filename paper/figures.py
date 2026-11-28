"""Paper figures (numbers copied from README ★★ sections A, A2, C; sources noted inline).

Usage:  python paper/figures.py -> paper/fig_normal.pdf, paper/fig_forget.pdf
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
GRAY, INK, MUTED, GRID = "#9a9992", "#1f1f1d", "#6b6a64", "#e6e5e0"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

# ---- Fig 1: normal physics, Δ h20 error vs base (test_big; data10k_eval, ens10k_eval) ----
rows = [("random retrieval", -7.8, GRAY), ("own history (self)", -24.4, GRAY), ("learned retrieval (ours)", -26.9, BLUE),
        ("oracle retrieval", -29.1, GRAY), ("ens.: 2 self heads", -27.3, GRAY), ("ens.: 3 retrieval heads", -31.5, BLUE),
        ("ens.: random retr. + self", -26.5, GRAY), ("ens.: retrieval + self", -34.1, BLUE)]
fig, ax = plt.subplots(figsize=(3.1, 2.0))
y = list(range(len(rows)))[::-1]
for yi, (name, v, c) in zip(y, rows):
    ax.barh(yi, -v, height=0.62, color=c)
    ax.text(-v + 0.5, yi, f"{-v:.1f}", va="center", fontsize=7, color=INK)
ax.set_yticks(y, [r[0] for r in rows])
ax.axhline(3.5, color=GRID, lw=0.8)
ax.set_xlabel("error reduction vs. base (%)")
ax.set_xlim(0, 42)
ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_normal.pdf")

# ---- Fig 2: adaptation (unseen) vs forgetting (normal), README section C ----
series = [  # name, colour, marker, [(n, unseen, normal)]
    ("fine-tune world model", ORANGE, "s", [(10, -7.5, 114), (50, -32.6, 105), (300, -50.6, 113)]),
    ("fine-tune WM + replay", YELLOW, "D", [(10, -1.2, 52), (50, -23.9, 54), (300, -35.9, 20)]),
    ("RA, adapted key only", AQUA, "^", [(10, -8.3, -25.3), (50, -13.2, -26.9), (300, -14.1, -25.4)]),
    ("RA head-FT + replay (ours)", BLUE, "o", [(10, -17.7, -19.6), (50, -26.8, -22.0), (300, -28.6, -20.8)]),
]
fig, ax = plt.subplots(figsize=(3.1, 2.3))
ax.axhline(0, color=MUTED, lw=0.6); ax.axvline(0, color=MUTED, lw=0.6)
for name, c, m, pts in series:
    xs, ys = [p[1] for p in pts], [p[2] for p in pts]
    ax.plot(xs, ys, color=c, lw=1.2, alpha=0.6)
    ax.scatter(xs, ys, color=c, marker=m, s=24, edgecolor="white", linewidth=0.8, label=name, zorder=3)
    if c != AQUA:
        for n, xv, yv in pts:
            ax.annotate(f"n={n}", (xv, yv), textcoords="offset points", fontsize=5.5, color=MUTED,
                        xytext={10: (0, -9), 50: (7, -9), 300: (-9, -9)}[n] if c == BLUE else (3, 4), ha="center" if c == BLUE else "left")
ax.set_xlabel("unseen physics: Δ error vs. base (%)")
ax.set_ylabel("normal physics: Δ error (%)")
ax.set_ylim(-40, 125)
ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
ax.legend(fontsize=6, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.55))
fig.tight_layout(pad=0.3)
fig.savefig(f"{OUT}/fig_forget.pdf")
fig.savefig(f"{OUT}/fig_forget.png", dpi=200)
plt.figure(1); plt.savefig(f"{OUT}/fig_normal.png", dpi=200)
print("saved")
