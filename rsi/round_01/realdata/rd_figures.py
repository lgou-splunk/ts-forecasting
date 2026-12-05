"""Figures for REPORT.md (static PNG; every plotted number is also in a report table or JSON)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.titlesize": 10,
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False})
T19 = 2.093  # t_{0.975, 19}: 20 calendar batches

R = json.load(open(os.path.join(HERE, "test_results.json")))
DG = json.load(open(os.path.join(HERE, "diagnostics_results.json")))
SLL = np.load(os.path.join(HERE, "diagnostics_shape_ll.npz"))
sel = R["selection"]
H, I = sel["h"], "i_learned_" + sel["i"]
DS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]

MAIN = [("a_last_value", "a  last value", GRAY), ("b_history_mean", "b  history mean", GRAY),
        ("c_drift", "c  drift", GRAY),
        (sel["d_ols"], "d  OLS, pooled", ORANGE), ("d3_ols_series", "d3 OLS, per series", ORANGE),
        (sel["d2_mlp"], "d2 MLP, pooled", ORANGE),
        ("e_revin_proto_bayes", "e  proto bank + RevIN", BLUE),
        ("e2_revin_proto_student", "e2 proto student + RevIN", BLUE),
        ("f_haar_proto_uniform", "f  Haar, proto, uniform", BLUE),
        ("g_haar_proto_EB", "g  Haar, proto, EB weights", BLUE),
        (H, "h  Haar, 45-mech library, EB", BLUE),
        (I, "i  Haar, learned mechanisms", BLUE)]

# ---------------- Fig 1: test MSE per dataset ----------------
order = sorted(MAIN, key=lambda m: R["pooled"][m[0]]["mse"])
fig, axes = plt.subplots(1, 5, figsize=(15, 4.6), sharey=True)
panels = [("Pooled (equal weight)", None)] + [(d, d) for d in DS]
for ax, (title, ds) in zip(axes, panels):
    vals, errs = [], []
    for key, _, _ in order:
        src = R["pooled"][key] if ds is None else R["datasets"][ds][key]
        vals.append(src["mse"])
        errs.append(T19 * src["mse_se"])
    y = np.arange(len(order))[::-1]
    ax.barh(y, vals, height=0.62, color=[c for _, _, c in order], xerr=errs,
            error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
    ax.set_title(title, loc="left")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(v + e for v, e in zip(vals, errs)) * 1.12)
    best = int(np.argmin(vals))
    ax.text(vals[best] + errs[best] + 0.01 * ax.get_xlim()[1], y[best], f"{vals[best]:.3f}",
            va="center", fontsize=8, color=INK)
axes[0].set_yticks(np.arange(len(order))[::-1])
axes[0].set_yticklabels([lab for _, lab, _ in order])
for ax in axes:
    ax.set_xlabel("test MSE, z-units, 8-step mean")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label="closed-form Bayes family"), Patch(color=ORANGE, label="learned baselines"),
                    Patch(color=GRAY, label="simple baselines")], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02))
fig.text(0.01, -0.02, "Bars: test MSE (stride-1 windows, 7 columns). Whiskers: 95% CI from 20 calendar 6-day batch means "
         "(t19). Best value labelled.", fontsize=8, color=INK2)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(os.path.join(HERE, "fig1_test_mse.png"), dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 2: pooled paired differences ----------------
P = R["paired_mse"]
rows = [(f"g_haar_proto_EB - f_haar_proto_uniform", "g - f   EB reweighting (proto bank)"),
        (f"{H} - g_haar_proto_EB", "h - g   bank expansion (given EB)"),
        (f"{H} - f_haar_proto_uniform", "h - f   EB + expansion"),
        ("f_haar_proto_uniform - e_revin_proto_bayes", "f - e   Haar equivariance vs RevIN"),
        ("e2_revin_proto_student - e_revin_proto_bayes", "e2 - e  student vs its Bayes target"),
        (f"{I} - {H}", "i - h   learned vs hand-designed mechanisms"),
        (f"{I} - {sel['d_ols']}", "i - d   vs pooled OLS"),
        (f"{I} - d3_ols_series", "i - d3  vs per-series OLS"),
        (f"{I} - {sel['d2_mlp']}", "i - d2  vs MLP"),
        (f"{sel['d_ols']} - a_last_value", "d - a   pooled OLS vs last value")]
fig, ax = plt.subplots(figsize=(8.2, 4.4))
for j, (key, lab) in enumerate(rows):
    est, se = P[key]["pooled_diff"], P[key]["pooled_se"]
    yy = len(rows) - 1 - j
    ax.plot([est - T19 * se, est + T19 * se], [yy, yy], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(est, yy, "o", ms=6, color=BLUE, mec="white", mew=1.5)
    ax.text(est + T19 * se + 0.003, yy, f"{est:+.4f} (t {est / se:+.1f})", fontsize=7.5,
            color=INK2, ha="left", va="center")
ax.axvline(0, color=AXIS, lw=1)
xl = ax.get_xlim()
ax.set_xlim(xl[0], xl[1] + 0.035)
ax.set_yticks(range(len(rows))[::-1])
ax.set_yticklabels([lab for _, lab in rows])
ax.grid(axis="y", visible=False)
ax.set_xlabel("paired difference in pooled test MSE (negative = first forecaster better); 95% CI, t19")
ax.set_title("Paired test comparisons, 4 ETT datasets pooled", loc="left")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig2_paired_differences.png"), dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 3: posterior mass (prototype bank, uniform prior, test windows) ----------------
D1 = DG["D1_posterior_mass"]
mech = list(D1["ETTh1"]["test"]["proto_uniform_mean_posterior"].keys())
mat = np.array([[D1[d]["test"]["proto_uniform_mean_posterior"][m] for m in mech] for d in DS] + [[1 / 7] * 7])
fig, ax = plt.subplots(figsize=(8.2, 3.2))
im = ax.imshow(mat, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f8fe", "#84b9f3", "#1b64be", "#0e3d7e"]),
               vmin=0, vmax=0.6, aspect="auto")
for (r, c), v in np.ndenumerate(mat):
    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.33 else INK)
ax.set_xticks(range(7))
ax.set_xticklabels([m.replace("_", " ") for m in mech], rotation=20, ha="right")
ax.set_yticks(range(5))
ax.set_yticklabels([f"{d} test windows" for d in DS] + ["in-prior (exact: pi_k)"])
ax.grid(False)
ax.set_title("Average posterior mass per prototype mechanism (Haar forecaster f, uniform prior)", loc="left")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig3_posterior_mass.png"), dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 4: out-of-family (shape log-likelihood) ----------------
D2 = DG["D2_out_of_family"]
banks = [("f_proto_uniform", "proto bank, uniform"), ("hA_lib_EB_dataset", "45-mech library, EB"),
         (I.replace("i_learned_", "i_learned_"), "learned (per series)")]
fig, axes = plt.subplots(3, 4, figsize=(14, 7.5))
for r, (bk, blab) in enumerate(banks):
    for c, ds in enumerate(DS):
        ax = axes[r, c]
        kin, kte = f"{ds}|{bk}|inprior", f"{ds}|{bk}|test"
        if kin not in SLL.files:
            ax.set_visible(False)
            continue
        a, b = SLL[kin], SLL[kte]
        lo, hi = np.quantile(np.concatenate([a, b]), [0.002, 0.998])
        bins = np.linspace(lo, hi, 60)
        ax.hist(a, bins=bins, density=True, histtype="step", lw=2, color=ORANGE, label="in-prior synthetic")
        ax.hist(b, bins=bins, density=True, histtype="step", lw=2, color=BLUE, label="real test windows")
        ent = D2[ds][bk]
        q = ent.get("inprior_q01")
        if q is not None:
            ax.axvline(q, color=INK2, lw=1)
        frac = ent["test"]["frac_below_q01"]
        ax.text(0.02, 0.95, f"below in-prior 1% quantile: {100 * frac:.1f}%", transform=ax.transAxes,
                fontsize=7.5, va="top", color=INK)
        if r == 0:
            ax.set_title(ds, loc="left")
        if c == 0:
            ax.set_ylabel(blab)
        ax.grid(axis="x", visible=False)
axes[0, 0].legend(loc="center left", fontsize=7.5)
fig.supxlabel("shape log-likelihood vs white noise, log p(u | bank) (nats); vertical line: in-prior 1% quantile",
              color=INK2, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig4_out_of_family.png"), dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------- Fig 5: PIT histograms ----------------
PITF = [("e_revin_proto_bayes", "e  proto + RevIN (Gaussian mix.)"), ("f_haar_proto_uniform", "f  Haar proto uniform"),
        ("g_haar_proto_EB", "g  Haar proto EB"), (H, "h  Haar library EB"), (I, "i  Haar learned")]
fig, axes = plt.subplots(1, 5, figsize=(15, 3.2), sharey=True)
for ax, (key, lab) in zip(axes, PITF):
    freq = np.mean([R["datasets"][d][key]["prob"]["pit_decile_freq_nondegenerate"] for d in DS], axis=0)
    cov = R["pooled"][key].get("cov80", np.nan)
    ax.bar(np.arange(10) * 0.1 + 0.05, freq, width=0.088, color=BLUE)
    ax.axhline(0.1, color=INK2, lw=1)
    ax.set_title(lab, loc="left", fontsize=9)
    ax.text(0.5, 0.97, f"80% coverage {100 * cov:.1f}%", transform=ax.transAxes, ha="center", va="top", fontsize=8)
    ax.set_xlabel("PIT decile")
    ax.grid(axis="x", visible=False)
axes[0].set_ylabel("frequency (pooled over datasets)")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig5_pit.png"), dpi=160, bbox_inches="tight")
plt.close(fig)
print("figures written")
