"""Poster figures at A0 scale (one 4-column-poster column ≈ 6.5 in wide). Numbers: results/poster_data.npz,
physion/physion_results.json, README ★★ sections. Usage: python paper/poster_figs.py -> paper/pf_*.png
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
DBLUE, GRAY, INK, MUTED, GRID = "#1c5cab", "#9a9992", "#1f1f1d", "#5f5e58", "#e6e5e0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 22, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 1.4, "legend.frameon": False})
D = np.load("results/poster_data.npz")


def save(fig, name):
    fig.savefig(f"paper/pf_{name}.png", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# 1. example rollouts: normal (all 3 memory heads + 2 self) and unseen (adapted key)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.6))
for ax, tag, model, title in ((axes[0], "normal", "memory+self", "normal physics"),
                              (axes[1], "shifted", "memory1", "unseen physics")):
    t = D[f"{tag}_true_obj"]
    eb = np.linalg.norm(D[f"{tag}_base_obj"][:, -1] - t[:, -1], axis=1)          # object end-point error
    em = np.linalg.norm(D[f"{tag}_{model}_obj"][:, -1] - t[:, -1], axis=1)
    travel = np.linalg.norm(t[:, -1] - t[:, 0], axis=1)
    ok = (travel > np.quantile(travel, 0.6)) & (eb > np.quantile(eb, 0.5))   # visibly moving, base clearly off
    gain = np.where(ok, eb / (em + 1e-9), 0)
    i = np.argsort(gain)[ok.size - ok.sum() + int(0.75 * ok.sum())]                     # a typical good case, not the best
    for k, c, ls, lab in (("true", INK, "-", "true path"), ("base", ORANGE, "--", "base world model"),
                          (model, BLUE, "-", "with retrieval")):
        xy = t[i] if k == "true" else D[f"{tag}_{k}_obj"][i]
        ax.plot(xy[:, 0], xy[:, 1], ls, color=c, lw=3.2, label=lab)
        ax.plot(xy[-1, 0], xy[-1, 1], "o", color=c, ms=10)
    ax.plot(t[i, 0, 0], t[i, 0, 1], "s", color=MUTED, ms=10)
    ax.set_title(title, fontsize=24, color=INK)
    ax.set_aspect("equal", adjustable="datalim"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRID)
axes[0].legend(loc="upper center", bbox_to_anchor=(1.08, -0.03), ncol=3, fontsize=19, handlelength=1.4, columnspacing=0.8, handletextpad=0.4)
save(fig, "rollouts")

# 2. error vs prediction step, normal physics
fig, ax = plt.subplots(figsize=(6.6, 4.6))
h = np.arange(1, 21)
for k, c, ls, lab in (("base", GRAY, "--", "base model"), ("self", AQUA, "-", "own history (2 heads)"),
                      ("memory1", YELLOW, "-", "retrieval (1 head)"), ("memory+self", BLUE, "-", "retrieval + own history")):
    ax.plot(h, D[f"normal_{k}_mse"] * 1e3, ls, color=c, lw=3.2, label=lab)
ax.set_xlabel("prediction step"); ax.set_ylabel("state error (MSE × 10³)")
ax.set_xticks([1, 5, 10, 15, 20]); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.set_ylim(0.6, 6.2); ax.legend(fontsize=19, loc="upper left")
save(fig, "horizon")

# 3. nDCG vs downstream gain (5 keys, same heads; README seed section)
fig, ax = plt.subplots(figsize=(6.6, 4.0))
pts = [(0.377, 7.4, "20 ep"), (0.452, 10.5, "30 ep"), (0.467, 8.9, "40 ep s1"), (0.481, 10.1, "40 ep s2"),
       (0.492, 10.5, "utility-trained")]
ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=150, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
off = {"20 ep": (0, 12), "30 ep": (0, 12), "40 ep s1": (0, -26), "40 ep s2": (62, -30), "utility-trained": (10, 10)}
for x, y, l in pts:
    ax.annotate(l, (x, y), textcoords="offset points", xytext=off[l], ha="left" if l == "utility-trained" else "center",
                fontsize=18, color=MUTED)
ax.set_xlabel("nDCG@10 (physics relevance)"); ax.set_ylabel("error reduction (%)")
ax.set_ylim(5, 12.5); ax.set_xlim(0.36, 0.555); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
save(fig, "ndcg")

# 4. unseen physics vs number of inserted episodes (error reduction, higher is better)
fig, ax = plt.subplots(figsize=(6.6, 4.6))
xs = [0, 1, 2, 3]
ax.plot(xs, [17.3, 19.7, 16.7, 18.1], ":", color=GRAY, lw=3, marker="o", ms=9, label="oracle retrieval")
ax.plot(xs[1:], [8.3, 13.2, 14.1], "-", color=BLUE, lw=3.4, marker="o", ms=11, label="adapted key (ours)")
ax.plot(xs, [0.9, 0.9, 2.2, 4.1], "-", color=YELLOW, lw=3, marker="D", ms=9, label="original key")
ax.plot(xs, [3.3] * 4, "-", color=AQUA, lw=3, label="own history")
ax.set_xticks(xs, ["0", "10", "50", "300"]); ax.set_xlabel("new-physics episodes inserted into memory")
ax.set_ylabel("error reduction (%)"); ax.set_ylim(0, 28)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(fontsize=18, loc="upper left", bbox_to_anchor=(0, 1.02), ncol=2, columnspacing=0.8, handletextpad=0.4)
save(fig, "unseen")

# 5. adaptation vs forgetting
fig, ax = plt.subplots(figsize=(6.6, 5.2))
ax.axhline(0, color=MUTED, lw=1.2); ax.axvline(0, color=MUTED, lw=1.2)
series = [("fine-tune world model", ORANGE, "s", [(10, -7.5, 114), (50, -32.6, 105), (300, -50.6, 113)]),
          ("fine-tune WM + replay", YELLOW, "D", [(10, -1.2, 52), (50, -23.9, 54), (300, -35.9, 20)]),
          ("adapted key only", AQUA, "^", [(10, -8.3, -25.3), (50, -13.2, -26.9), (300, -14.1, -25.4)]),
          ("retrieval head + replay (ours)", BLUE, "o", [(10, -17.7, -19.6), (50, -26.8, -22.0), (300, -28.6, -20.8)])]
for name, c, m, pts in series:
    ax.plot([p[1] for p in pts], [p[2] for p in pts], color=c, lw=2.4, alpha=0.6)
    ax.scatter([p[1] for p in pts], [p[2] for p in pts], color=c, marker=m, s=150, edgecolor="white", linewidth=1.5,
               label=name, zorder=3)
    if c in (ORANGE, BLUE):
        for n, x, y in pts:
            if c == BLUE and n == 50:
                continue
            ax.annotate(f"n={n}", (x, y), textcoords="offset points", fontsize=17, color=MUTED,
                        xytext=(44, -6) if c == ORANGE else (0, 14), ha="center")
ax.set_xlabel("unseen physics: Δ error (%)"); ax.set_ylabel("normal physics: Δ error (%)")
ax.set_ylim(-40, 125); ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.text(-52, -36, "better on both ↙", fontsize=18, color=DBLUE)
ax.legend(fontsize=18, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=2, columnspacing=0.6, handletextpad=0.2)
save(fig, "forget")

# 6. Physion per held-out scenario: kNN memory without G vs with G inserted
e2 = json.load(open("physion/physion_results.json"))["E2"]["vjepa"]
sc = list(e2)
fig, ax = plt.subplots(figsize=(6.6, 4.4))
x = np.arange(len(sc)); w = 0.38
ax.bar(x - w / 2 - 0.01, [e2[s]["kNN memory without G"]["acc"] for s in sc], w, color=GRAY, label="memory without the scenario")
ax.bar(x + w / 2 + 0.01, [e2[s]["kNN memory + G inserted"]["acc"] for s in sc], w, color=BLUE, label="its clips inserted")
ax.axhline(0.5, color=MUTED, lw=1.4, ls="--", label="chance")
ax.set_xticks(x, sc, rotation=40, ha="right", fontsize=19, rotation_mode="anchor"); ax.set_ylabel("contact accuracy"); ax.set_ylim(0.3, 0.98)
ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
ax.legend(fontsize=18, loc="upper left", ncol=2, columnspacing=0.6, handletextpad=0.3)
save(fig, "physion")
print("saved")
