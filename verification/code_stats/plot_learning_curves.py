"""Learning-curve figure (task 3) from results/summary.json -> results/learning_curves.png.

Palette: validated reference categorical slots 1-3 (light mode); contrast WARN relief =
direct labels + the full numeric table in REPORT.md (table view).
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common as c  # noqa: E402

S = json.loads((c.RESULTS / "summary.json").read_text())
by = {int(k): v for k, v in S["by_n"].items()}
ns = np.array(sorted(by))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))


def series(ax, key, color, label, short, lab_dy=1.0):
    means = np.array([by[n][key]["mean"] for n in ns])
    for n in ns:
        v = by[n][key]["values"]
        ax.scatter(np.full(len(v), n), v, s=10, color=color, alpha=0.35, linewidths=0, zorder=2)
    ax.plot(ns, means, color=color, lw=2, solid_capstyle="round", zorder=3, label=label)
    ax.scatter(ns, means, s=40, color=color, edgecolors="white", linewidths=2, zorder=4)
    ax.annotate(f"{short} {means[-1]:.2g}", (ns[-1], means[-1] * lab_dy),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    return means


def style(ax, title, ylabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlabel("training trajectories n")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="major", color=GRID, lw=1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xticks(ns)
    ax.set_xticklabels([f"{n // 1000}k" for n in ns])
    ax.minorticks_off()
    ax.set_xlim(ns[0] / 1.3, ns[-1] * 2.2)


ax = axes[0]
series(ax, "approx_term", BLUE, "total E||g-m||²/M", "total", 1.25)
series(ax, "approx_true_gate_learned_experts", ORANGE, "expert error (true gate swapped in)", "expert", 1.0)
series(ax, "approx_learned_gate_true_experts", AQUA, "gate error (true experts swapped in)", "gate", 0.78)
ref = by[24000]["approx_term"]["mean"] * 24000 / ns
ax.plot(ns, ref, ":", color=INK2, lw=1, label="slope -1 reference")
ax.legend(frameon=False, fontsize=8, loc="lower left")
style(ax, "Gated student: approximation term over Bayes", "MSE units")

ax = axes[1]
series(ax, "gate_KL", BLUE, "measured E KL(w||q)", "")
th = np.array([by[n]["theory_gate_KL"] for n in ns])
ax.plot(ns, th, "--", color=INK2, lw=1, label="asymptotic theory d/(2n), d=918")
ax.legend(frameon=False, fontsize=8, loc="lower left")
style(ax, "Gate excess cross-entropy (test)", "nats")

ax = axes[2]
series(ax, "linear_penalty_7_1", BLUE, "measured 7.1 penalty", "")
th = np.array([by[n]["theory_linear_penalty"] for n in ns])
ax.plot(ns, th, "--", color=INK2, lw=1, label="first-order sandwich theory 16.25/n")
ax.legend(frameon=False, fontsize=8, loc="lower left")
style(ax, "Linear student: excess over R_lin (exact, sec. 7.1)", "MSE units")

fig.suptitle("Learning curves of the prototype's students (dots: replicates; line: mean; common 250k test set)",
             x=0.01, ha="left", fontsize=10, color=INK)
fig.tight_layout()
fig.savefig(c.RESULTS / "learning_curves.png", dpi=150, facecolor="white")
print("wrote", c.RESULTS / "learning_curves.png")
