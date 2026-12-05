"""Aggregate Part 1 results: K needed vs L under several criteria, power-law exponents, figures.
Post-hoc thresholds are read off the stored excess curves (no refitting; the curves were computed on
the common test sets, the thresholds are fixed fractions of the reference risk)."""
import os
import glob
import json
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaling_lib as sl  # noqa: E402

R0 = 1.1    # risk of the zero forecast in both families (unit signal variance + noise 0.1)


def load():
    res = {}
    for p in sorted(glob.glob(os.path.join(HERE, "results", "p1_*_L*.json"))):
        r = json.load(open(p))
        res[(r["family"], r["L"])] = r
    return res


def kcross(rows, key, thr, se_mult=0.0):
    K = [r["K"] for r in rows]
    e = [r[key] + se_mult * r.get(key + "_se", 0.0) for r in rows]
    return sl.first_crossing(K, e, thr)[0]


def fit_slope(Ls, Ks):
    Ls, Ks = np.asarray(Ls, float), np.asarray(Ks, float)
    ok = np.isfinite(Ks) & (Ks > 0)
    if ok.sum() < 2:
        return np.nan
    return float(np.polyfit(np.log(Ls[ok]), np.log(Ks[ok]), 1)[0])


def main():
    res = load()
    idc_path = os.path.join(HERE, "results", "p1_idcost.json")
    idc = json.load(open(idc_path)) if os.path.exists(idc_path) else {}
    summary = {}
    for fam in ("ar", "sin"):
        Ls = sorted(L for (f, L) in res if f == fam)
        if not Ls:
            continue
        rows = []
        for L in Ls:
            r = res[(fam, L)]
            R = r["reference"]["R_Bayes_from_predictive_variance"]
            key = f"{fam}_L{L}"
            if key in idc:     # low-variance estimator E[Var_{theta|x} m_theta(x)]/M on the same test set
                id_cost, id_cost_se, id_src = idc[key]["identification_cost_between"], idc[key]["se"], "between-node"
            else:
                id_cost = r["reference"]["identification_cost"]
                id_cost_se = r["reference"]["R_Bayes_from_predictive_variance_se"]
                id_src = "R_ref - R_oracle"
            r["reference"]["identification_cost"] = id_cost
            thr_list = {"1pct_R": 0.01 * R, "0.3pct_R": 0.003 * R, "0.1pct_R": 0.001 * R,
                        "1pct_forecastable": 0.01 * (R0 - R),
                        "10pct_idcost": 0.1 * r["reference"]["identification_cost"]}
            row = dict(L=L, N=r["N"], R_ref=R, R_ref_se=r["reference"]["R_Bayes_from_predictive_variance_se"],
                       R_ref_mse=r["reference"]["R_Bayes_empirical_mse"],
                       R_ref_mse_se=r["reference"]["R_Bayes_empirical_mse_se"],
                       R_oracle_known_theta=r["theory"]["R_oracle_known_theta"],
                       id_cost=id_cost, id_cost_se=id_cost_se, id_cost_estimator=id_src,
                       grid_conv_ratio=r["reference"]["grid_convergence"]["ratio_to_threshold"],
                       grid_conv_max_abs=r["reference"]["grid_convergence"]["max_abs_mean_diff"],
                       ref_nodes=r["reference"]["nodes_fine"],
                       J=r["theory"]["jeffreys_volume"], s_mean=r["theory"]["sensitivity_mean"], K={})
            W = r["prior"]["hi"] - r["prior"]["lo"]
            for pl, brows in r["banks"].items():
                d = {}
                for tn, thr in thr_list.items():
                    d[tn] = dict(K=kcross(brows, "excess", thr),
                                 K_lo=kcross(brows, "excess", thr, -2.0),
                                 K_hi=kcross(brows, "excess", thr, +2.0),
                                 K_theory=kcross(brows, "theory_excess", thr))
                    if pl == "uniform":
                        d[tn]["K_quantization_formula"] = float(W * np.sqrt(s_mean_uniform(r) / (12 * thr)))
                d["historyKL_0.01"] = kcross(brows, "history_KL", 0.01)
                d["historyKL_0.1"] = kcross(brows, "history_KL", 0.1)
                row["K"][pl] = d
            rows.append(row)
        # exponents
        exps = {}
        for pl in rows[0]["K"]:
            for crit in list(rows[0]["K"][pl].keys()):
                ks = []
                for row in rows:
                    v = row["K"].get(pl, {}).get(crit, np.nan)
                    ks.append(v["K"] if isinstance(v, dict) else v)
                exps[f"{pl}:{crit}"] = dict(Ks=ks, slope_all=fit_slope(Ls, ks),
                                            slope_last2=fit_slope(Ls[-2:], ks[-2:]))
        exps["jeffreys_volume"] = dict(Ks=[row["J"] for row in rows], slope_all=fit_slope(Ls, [row["J"] for row in rows]))
        exps["sensitivity_mean"] = dict(Ks=[row["s_mean"] for row in rows],
                                        slope_all=fit_slope(Ls, [row["s_mean"] for row in rows]))
        summary[fam] = dict(rows=rows, exponents=exps)
    with open(os.path.join(HERE, "results", "p1_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, default=float)
    # ---- console table ----
    for fam, S in summary.items():
        print(f"\n=== family {fam} ===")
        print(" L     R_ref      id_cost   J       s_mean    | K1%unif [2SE band]  theory quantF | K1%jeff | "
              "K0.1%unif K0.1%jeff | K1%forecastable(unif/jeff) | K_KL0.01 unif/jeff")
        for row in S["rows"]:
            u, j = row["K"]["uniform"], row["K"].get("jeffreys", {})
            print(f"{row['L']:5d} {row['R_ref']:.5f} {row['id_cost']:.5f} {row['J']:8.1f} {row['s_mean']:9.4g} | "
                  f"{u['1pct_R']['K']:6.2f} [{u['1pct_R']['K_lo']:.2f},{u['1pct_R']['K_hi']:.2f}] {u['1pct_R']['K_theory']:6.2f} "
                  f"{u['1pct_R']['K_quantization_formula']:6.2f} | {j.get('1pct_R', {}).get('K', np.nan):6.2f} | "
                  f"{u['0.1pct_R']['K']:7.2f} {j.get('0.1pct_R', {}).get('K', np.nan):7.2f} | "
                  f"{u['1pct_forecastable']['K']:7.2f}/{j.get('1pct_forecastable', {}).get('K', np.nan):7.2f} | "
                  f"{u['historyKL_0.01']:7.2f}/{j.get('historyKL_0.01', np.nan):7.2f}")
        print(" exponents (log K vs log L, all L):")
        for k, v in S["exponents"].items():
            print(f"   {k:40s} slope_all={v['slope_all']:.3f}" + (f" slope_last2={v.get('slope_last2', np.nan):.3f}" if 'slope_last2' in v else ""))
    make_figures(res, summary)


def s_mean_uniform(r):
    return r["theory"]["sensitivity_mean"]


def make_figures(res, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    marks = ["o", "s", "^", "D"]
    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": ink2,
                         "xtick.color": ink2, "ytick.color": ink2, "axes.titlecolor": ink})
    # ---- Figure 1: relative excess vs K ----
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, fam, title in zip(axes, ("ar", "sin"), ("A: AR(1), phi ~ U(-0.95, 0.95)", "B: sinusoid, f ~ U(1/20, 1/4)")):
        Ls = sorted(L for (f, L) in res if f == fam)
        for i, L in enumerate(Ls):
            r = res[(fam, L)]
            R = r["reference"]["R_Bayes_from_predictive_variance"]
            rows = r["banks"]["uniform"]
            K = np.array([x["K"] for x in rows])
            e = np.array([x["excess"] for x in rows]) / R
            th = np.array([x["theory_excess"] for x in rows]) / R
            ax.plot(K, e, "-", color=cols[i], lw=1.8, marker=marks[i], ms=3.5, label=f"L = {L}")
            okt = th > 1e-9
            ax.plot(K[okt], th[okt], ":", color=cols[i], lw=1.4)
            ax.annotate(f"L={L}", (K[-1], e[-1]), textcoords="offset points", xytext=(5, [-11, 3, -4, 3][i % 4]),
                        color=ink, fontsize=8)
        ax.axhline(0.01, color="#c2c2c2", lw=1.0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 2)
        xl = ax.get_xlim()
        ax.set_xlim(xl[0], xl[1] * 1.6)
        ax.text(ax.get_xlim()[1] / 1.05, 0.0125, "1% of Bayes risk", color=ink2, fontsize=8, ha="right")
        ax.set_xlabel("bank size K (equal-width midpoints, equal weights)")
        ax.set_ylabel("excess risk / reference Bayes risk")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(True, which="major", color=grid, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False, loc="lower left", title="solid: measured, dotted: theory",
                  title_fontsize=7.5)
    fig.text(0.01, 0.01, "Measured: Monte-Carlo excess E||m_K - m_ref||^2/M on a common test set per L. "
             "Theory: closed form E_theta[s_L sigma_L^2 Ghat(h/sigma_L)] (no fitted constants).",
             fontsize=7.5, color=ink2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(HERE, "figures", "fig1_excess_vs_K.png"), dpi=170)
    plt.close(fig)
    # ---- Figure 2: K vs L, measured (solid) + theory extrapolation (dotted) ----
    ext_path = os.path.join(HERE, "results", "p1_theory_extrapolation.json")
    ext = json.load(open(ext_path)) if os.path.exists(ext_path) else {}
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for ax, fam, title in zip(axes, ("ar", "sin"), ("A: AR(1) coefficient", "B: sinusoid frequency")):
        if fam not in summary:
            continue
        rows = summary[fam]["rows"]
        Ls = np.array([r["L"] for r in rows], float)
        series = [
            ("Jeffreys volume J_L", [r["J"] for r in rows], "J"),
            ("K: history KL <= 0.01 nats", [r["K"]["uniform"]["historyKL_0.01"] for r in rows], None),
            ("K: excess <= 0.1% of R", [r["K"]["uniform"]["0.1pct_R"]["K"] for r in rows], "K_0.1pct"),
            ("K: excess <= 1% of R", [r["K"]["uniform"]["1pct_R"]["K"] for r in rows], "K_1pct"),
        ]
        for i, (lab, ks, ekey) in enumerate(series):
            ks = np.array(ks, float)
            ok = np.isfinite(ks)
            ax.plot(Ls[ok], ks[ok], "-", color=cols[i], lw=1.8, marker=marks[i], ms=5, label=lab)
            xe, ye = Ls[ok][-1], ks[ok][-1]
            if ekey and fam in ext:
                eL = np.array([e["L"] for e in ext[fam]], float)
                eK = np.array([e[ekey] for e in ext[fam]], float)
                sel = eL >= Ls[ok][-1]
                ax.plot(eL[sel], eK[sel], ":", color=cols[i], lw=1.6)
                xe, ye = eL[sel][-1], eK[sel][-1]
            ax.annotate(lab.replace("K: ", ""), (xe, ye), textcoords="offset points", xytext=(5, -3),
                        color=ink, fontsize=7.5)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("context length L")
        ax.set_ylabel("count (bank size K or Jeffreys volume)")
        ax.set_title(title, fontsize=10, loc="left")
        ax.grid(True, which="major", color=grid, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        xmax = max([e["L"] for e in ext.get(fam, [])] + [Ls[-1]])
        ax.set_xlim(Ls[0] / 1.4, xmax * 9)
        ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.text(0.01, 0.01, "Uniform banks. Solid + markers: Monte Carlo (common test sets). Dotted: closed-form theory "
             "extrapolation (validated where it overlaps the Monte Carlo). History-KL curve: Monte Carlo only.",
             fontsize=7.5, color=ink2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(HERE, "figures", "fig2_K_vs_L.png"), dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
