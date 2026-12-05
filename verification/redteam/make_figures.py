"""Red-team figure (reads results/exp1b_scale.json and results/exp1c_param_sweep.json).

Static PNG, light surface. Palette slots 1-3 of the reference categorical theme
(blue #257de0, orange #f47230, aqua #00b894), validated with the dataviz
validator (all checks pass; contrast WARN for orange/aqua -> direct labels plus
the full numeric tables in logs/ serve as the table view).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import HERE  # noqa: E402

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LW, MS = 1.6, 6


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def line(ax, x, y, color, label):
    ax.plot(x, y, color=color, linewidth=LW, marker="o", markersize=MS, markeredgecolor="white",
            markeredgewidth=1.2, solid_capstyle="round", solid_joinstyle="round", label=label)


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, xy=(x, y), xytext=(6, dy), textcoords="offset points", color=INK2, fontsize=8,
                va="center")


def main():
    sc = json.loads((HERE / "results" / "exp1b_scale.json").read_text())
    sw = json.loads((HERE / "results" / "exp1c_param_sweep.json").read_text())
    cs = [0.2, 0.5, 1.0, 2.0, 5.0]
    conf = [sc[f"c={c}|POOLED"]["mean_max_weight"] for c in cs]
    acc = [sc[f"c={c}|POOLED"]["map_accuracy"] for c in cs]
    cal = [sc[f"c={c}|POOLED"]["calibration_ratio"] for c in cs]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.patch.set_facecolor("white")

    ax = axes[0, 0]
    line(ax, cs, conf, S1, "mean max posterior weight (confidence)")
    line(ax, cs, acc, S2, "MAP accuracy vs true mechanism")
    ax.axvline(1.0, color=AXIS, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(cs, [str(c) for c in cs])
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0.17, 9)
    end_label(ax, cs[-1], conf[-1], "confidence", 4)
    end_label(ax, cs[-1], acc[-1], "accuracy")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
    style(ax, "A. Gate confidence vs accuracy (7 in-bank mechanisms x c)", "amplitude scale c (1 = prior scale)",
          "proportion")

    ax = axes[0, 1]
    line(ax, cs, cal, S1, "realised MSE / predicted variance")
    ax.axhline(1.0, color=AXIS, linewidth=0.8)
    ax.axvline(1.0, color=AXIS, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(cs, [str(c) for c in cs])
    ax.set_yticks([0.25, 0.5, 1, 2, 5, 10, 20], ["0.25", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xlim(0.17, 9)
    for c, v in zip(cs, cal):
        if c in (0.2, 1.0, 5.0):
            end_label(ax, c, v, f"{v:.2f}", 0)
    style(ax, "B. Predictive-variance calibration of the Bayes mixture", "amplitude scale c (1 = prior scale)",
          "realised / predicted (log)")

    per = [r for r in sw if r["family"] == "period"]
    P = [r["value"] for r in per]
    ax = axes[1, 0]
    line(ax, P, [r["mse"]["bankBayes"]["mse"] for r in per], S1, "bank Bayes mixture")
    sn = [(r["value"], r["mse"]["SNtrue"]["mse"]) for r in per if "SNtrue" in r["mse"]]
    line(ax, [a for a, _ in sn], [b for _, b in sn], S2, "seasonal naive at the true period")
    line(ax, P, [r["mse"]["oracle"]["mse"] for r in per], S3, "oracle (true Gaussian law)")
    ax.axvline(8, color=AXIS, linewidth=0.8)
    ax.annotate("bank period 8", xy=(8, 1.38), xytext=(4, 0), textcoords="offset points", color=INK2,
                fontsize=8)
    ax.set_ylim(0, 1.45)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    style(ax, "C. Off-grid periods (cos kernel, noise 0.1)", "true period P", "8-step MSE")

    ar = [r for r in sw if r["family"] == "AR"]
    phi = [r["value"] for r in ar]
    ax = axes[1, 1]
    line(ax, phi, [r["mse"]["bankBayes"]["mse"] for r in ar], S1, "bank Bayes mixture")
    line(ax, phi, [r["mse"]["zero"]["mse"] for r in ar], S2, "zero predictor")
    line(ax, phi, [r["mse"]["oracle"]["mse"] for r in ar], S3, "oracle (true Gaussian law)")
    for v in (-0.85, 0.85):
        ax.axvline(v, color=AXIS, linewidth=0.8)
    ax.annotate("bank AR coefficients +-0.85", xy=(-0.85, 1.19), xytext=(4, 0), textcoords="offset points",
                color=INK2, fontsize=8)
    ax.set_ylim(0, 1.25)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="center")
    style(ax, "D. Off-grid AR(1) coefficients (latent var 1, noise 0.1)", "true AR coefficient phi",
          "8-step MSE")

    fig.suptitle("Red-team: the 7-mechanism closed-form Bayes forecaster outside its prior "
                 "(simulated windows, L=16, M=8)", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = HERE / "results" / "fig_redteam.png"
    fig.savefig(out, dpi=150, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
