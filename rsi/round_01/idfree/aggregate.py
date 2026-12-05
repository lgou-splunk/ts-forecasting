"""Aggregate item I1 results: rebuild every saved model on the common test set (and the validation set),
compute per-seed paired comparisons, write results/summary.json and results/tables.md, and draw figures.

usage: python aggregate.py
"""
from scipy.optimize import linear_sum_assignment
from common import *  # noqa: F401,F403

T = test_set()
V = val_set()
SEEDS = TRAIN_SEEDS
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)


def J(name):
    p = os.path.join(RES, name)
    return load_json(p) if os.path.exists(p) else None


def P(name):
    return os.path.join(PAR, name)


def qmoe(path):
    def f(X):
        p = np.load(path)
        W, E = p["W"], p["E"]
        return moe_predict(X, W, E, W.shape[0] == 1 + L + NQ, E.shape[1] == L + 1)
    return f if os.path.exists(path) else None


def mlp(path, act):
    def f(X):
        p = np.load(path)
        n_layers = len([k for k in p.files if k.startswith("coef")])
        h = X
        for i in range(n_layers):
            h = h @ p[f"coef{i}"] + p[f"intercept{i}"]
            if i < n_layers - 1:
                h = np.maximum(h, 0) if act == "relu" else np.tanh(h)
        return h
    return f if os.path.exists(path) else None


def linear(n, s):
    X, Y, _ = train_set(s, n)
    coef = fit_linear(X, Y)
    return lambda Z: np.column_stack((np.ones(len(Z)), Z)) @ coef


def b_selected(n, K, s, rule, lam="1e-08", arch="full", legit=("rand0", "rand1", "rand2", "rand3", "rand4", "gmm")):
    r = J(f"b_e2e_{arch}_lam{lam}_K{K}_n{n}_s{s}.json")
    if r is None:
        return None
    runs = {k: v for k, v in r["runs"].items() if k in legit}
    if not runs:
        return None
    key = "fun" if rule == "train" else "val_mse"
    best = min(runs, key=lambda k: runs[k]["optimizer"][key])
    return qmoe(P(f"b_e2e_{arch}_lam{lam}_K{K}_n{n}_s{s}_{best}.npz")), best


def f_selected(n, s):
    r = J(f"f_nll_full_n{n}_s{s}.json")
    if r is None:
        return None
    runs = {k: v for k, v in r["results"].items() if k != "fd_check"}
    best = min(runs, key=lambda k: runs[k]["optimizer"]["fun"])
    return qmoe(P(f"f_nll_full_{best}_n{n}_s{s}.npz"))


def mlp_pred(n, s, size):
    r = J(f"e_mlp_n{n}_s{s}.json")
    if r is None:
        return None
    return mlp(P(f"e_mlp_{size}_n{n}_s{s}.npz"), r["results"][size]["activation"])


# ------------------------------------------------------------------------------------------------
# method registry: key -> (label, family, n_params, builder(n, seed) -> predictor or None)
# family: "ID-supervised", "ID-free", "privileged diagnostic", "baseline"
# ------------------------------------------------------------------------------------------------
REG = {
    "linear_ols": ("Linear OLS on x (136)", "baseline", 136, lambda n, s: linear(n, s)),
    "a_full": ("(a) ID-supervised prototype: CE gate + per-mechanism OLS", "ID-supervised", 2023,
               lambda n, s: qmoe(P(f"a_full_n{n}_s{s}.npz"))),
    "a_reduced": ("(a) same, reduced 1718-param architecture", "ID-supervised", 1718,
                  lambda n, s: qmoe(P(f"a_reduced_n{n}_s{s}.npz"))),
    "a2_free": ("(a') ID-supervised plug-in MLE (QDA gate + GMR experts), free means", "ID-supervised", 2023,
                lambda n, s: qmoe(P(f"a2_plugin_free_n{n}_s{s}.npz"))),
    "a2_zero": ("(a') ID-supervised plug-in MLE, zero means (1718 class)", "ID-supervised", 1718,
                lambda n, s: qmoe(P(f"a2_plugin_zero_n{n}_s{s}.npz"))),
    "c_K7": ("(c) EM full-cov GMM on z=[x;y], K=7, 5 k-means++ restarts -> GMR", "ID-free", 2023,
             lambda n, s: qmoe(P(f"c_gmm_K7_n{n}_s{s}.npz"))),
    "c_K7_20": ("(c) same, 20 restarts (train-LL selected)", "ID-free", 2023,
                lambda n, s: qmoe(P(f"c_gmm20_K7_n{n}_s{s}.npz"))),
    "c0_K7": ("(c0) zero-mean EM, K=7, 5 sign-invariant k-means++ restarts -> GMR (1718 class)", "ID-free", 1718,
              lambda n, s: qmoe(P(f"c_gmm0_K7_n{n}_s{s}.npz"))),
    "c_K4": ("(c) EM GMM K=4 -> GMR", "ID-free", n_params_moe(4), lambda n, s: qmoe(P(f"c_gmm_K4_n{n}_s{s}.npz"))),
    "c_K10": ("(c) EM GMM K=10 -> GMR", "ID-free", n_params_moe(10), lambda n, s: qmoe(P(f"c_gmm_K10_n{n}_s{s}.npz"))),
    "b_K7_train": ("(b) end-to-end MSE, K=7, init selected by training loss", "ID-free", 2023,
                   lambda n, s: (b_selected(n, 7, s, "train") or (None,))[0]),
    "b_K7_val": ("(b) end-to-end MSE, K=7, init selected by validation MSE", "ID-free", 2023,
                 lambda n, s: (b_selected(n, 7, s, "val") or (None,))[0]),
    "b_K4_val": ("(b) end-to-end MSE, K=4, validation-selected", "ID-free", n_params_moe(4),
                 lambda n, s: (b_selected(n, 4, s, "val") or (None,))[0]),
    "b_K10_val": ("(b) end-to-end MSE, K=10, validation-selected", "ID-free", n_params_moe(10),
                  lambda n, s: (b_selected(n, 10, s, "val") or (None,))[0]),
    "d_gmm_zero": ("(d) MSE-trained gate, GMM experts fixed, zero init", "ID-free", 2023,
                   lambda n, s: qmoe(P(f"d_gate_gmm_experts__init_zero_n{n}_s{s}.npz"))),
    "d_gmm_gmr": ("(d) MSE-trained gate, GMM experts fixed, GMR-gate init", "ID-free", 2023,
                  lambda n, s: qmoe(P(f"d_gate_gmm_experts__init_gmr_gate_n{n}_s{s}.npz"))),
    "d_true_zero": ("(d) MSE-trained gate, TRUE experts fixed, zero init", "privileged diagnostic", 1071,
                    lambda n, s: qmoe(P(f"d_gate_true_experts__init_zero_n{n}_s{s}.npz"))),
    "d_true_truth": ("(d) MSE-trained gate, TRUE experts, gate started at truth", "privileged diagnostic", 1071,
                     lambda n, s: qmoe(P(f"d_gate_true_experts__init_truth_n{n}_s{s}.npz"))),
    "f_full": ("(f) conditional-NLL mixture-density fit of p(y|x), no IDs (train-NLL-selected)", "ID-free",
               2023 + 7 * 36, lambda n, s: f_selected(n, s)),
    "f_gate_zero": ("(f) NLL-trained gate, TRUE experts and S_k fixed, zero init", "privileged diagnostic", 1071,
                    lambda n, s: qmoe(P(f"f_nll_gate_zero_n{n}_s{s}.npz"))),
    "f_gate_truth": ("(f) NLL-trained gate, TRUE experts and S_k, started at truth", "privileged diagnostic", 1071,
                     lambda n, s: qmoe(P(f"f_nll_gate_truth_n{n}_s{s}.npz"))),
    "e_2k": ("(e) MLP 16-80-8 (2008 params)", "ID-free", 2008, lambda n, s: mlp_pred(n, s, "2k")),
    "e_20k": ("(e) MLP 16-128-128-8 (19720 params)", "ID-free", 19720, lambda n, s: mlp_pred(n, s, "20k")),
    "c_oracle": ("(c) EM started at the TRUE parameters", "privileged diagnostic", 2023,
                 lambda n, s: qmoe(P(f"c_gmmoracle_K7_n{n}_s{s}.npz"))),
    "b_truth": ("(b) end-to-end MSE started at the TRUE parameters", "privileged diagnostic", 2023,
                lambda n, s: qmoe(P(f"b_e2e_full_lam1e-08_K7_n{n}_s{s}_truth.npz"))),
}


def evaluate_all(n):
    rows = {}
    preds = {}
    for key, (label, fam, npar, build) in REG.items():
        per = {}
        for s in SEEDS:
            try:
                f = build(n, s)
            except Exception as exc:  # noqa: BLE001
                log("skip", key, n, s, exc)
                f = None
            if f is None:
                continue
            g = f(T.X)
            gv = f(V.X)
            ev = evaluate(g, T)
            ev["val_mse"] = float(np.mean((V.Y - gv) ** 2))
            ev["val_excess"] = ev["val_mse"] - float(V.loss_bayes.mean())
            per[s] = ev
            preds[(key, s)] = g
        if not per:
            continue
        a = np.array([per[s]["approx"] for s in per])
        e = np.array([per[s]["excess"] for s in per])
        vv = np.array([per[s]["val_excess"] for s in per])
        rows[key] = dict(label=label, family=fam, n_params=npar, seeds=sorted(per),
                         per_seed={str(s): {k: per[s][k] for k in ("approx", "approx_se", "excess", "excess_se",
                                                                    "mse", "val_excess")} for s in per},
                         approx_by_mechanism_mean={nm: float(np.mean([per[s]["approx_by_mechanism"][nm] for s in per]))
                                                   for nm in NAMES},
                         approx_mean=float(a.mean()), approx_sd=float(a.std(ddof=1)) if len(a) > 1 else None,
                         excess_mean=float(e.mean()), excess_sd=float(e.std(ddof=1)) if len(e) > 1 else None,
                         val_excess_mean=float(vv.mean()))
    return rows, preds


def paired(preds, pairs):
    out = {}
    for a, b in pairs:
        per = {}
        for s in SEEDS:
            if (a, s) in preds and (b, s) in preds:
                per[str(s)] = paired_diff(preds[(a, s)], preds[(b, s)], T)
        if per:
            d = np.array([v["approx_diff"] for v in per.values()])
            out[f"{a} - {b}"] = dict(per_seed=per, approx_diff_mean=float(d.mean()),
                                     approx_diff_sd_over_seeds=float(d.std(ddof=1)) if len(d) > 1 else None,
                                     ratio_of_means=None)
    return out


def fmt(x, nd=5):
    return "n/a" if x is None else f"{x:.{nd}f}"


def table_main(rows, title, lin_key="linear_ols"):
    lin = rows.get(lin_key, {}).get("approx_mean")
    lines = [f"### {title}", "",
             "| method | family | params | E‖g−m‖²/M mean (SD over seeds) | per seed (± test SE) | MSE − Bayes per seed (± paired SE) | linear→Bayes gap closed | val excess (mean) |",
             "|---|---|---:|---|---|---|---:|---:|"]
    for key, r in rows.items():
        ps = r["per_seed"]
        per = ", ".join(f"{ps[s]['approx']:.5f}±{ps[s]['approx_se']:.5f}" for s in sorted(ps))
        exc = ", ".join(f"{ps[s]['excess']:.5f}±{ps[s]['excess_se']:.5f}" for s in sorted(ps))
        closed = "" if lin is None or key == lin_key else f"{100 * (1 - r['approx_mean'] / lin):.2f}%"
        lines.append(f"| {r['label']} | {r['family']} | {r['n_params']} | {r['approx_mean']:.5f} ({fmt(r['approx_sd'])}) | "
                     f"{per} | {exc} | {closed} | {r['val_excess_mean']:.5f} |")
    return "\n".join(lines)


def e2e_spread(n):
    out = {}
    lines = ["### (b) end-to-end MSE: spread across initialisations (test E‖g−m‖²/M; selection never uses test)", "",
             "| K | seed | rand0 | rand1 | rand2 | rand3 | rand4 | gmm | truth (diag) | train-loss pick | val pick | min/median/max of 6 legit inits |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for K in (4, 7, 10):
        for s in SEEDS:
            r = J(f"b_e2e_full_lam1e-08_K{K}_n{n}_s{s}.json")
            if r is None:
                continue
            runs = r["runs"]
            vals = {k: runs[k]["test"]["approx"] for k in runs}
            legit = [vals[k] for k in ("rand0", "rand1", "rand2", "rand3", "rand4", "gmm") if k in vals]
            bt = b_selected(n, K, s, "train")
            bv = b_selected(n, K, s, "val")
            out[f"K{K}_s{s}"] = dict(test_approx=vals,
                                     train_excess={k: runs[k]["optimizer"]["train_excess_vs_bayes"] for k in runs},
                                     val_approx={k: runs[k]["optimizer"].get("val_approx") for k in runs},
                                     train_pick=bt[1] if bt else None, val_pick=bv[1] if bv else None)
            cells = [fmt(vals.get(k), 4) for k in ("rand0", "rand1", "rand2", "rand3", "rand4", "gmm", "truth")]
            mm = f"{min(legit):.4f}/{np.median(legit):.4f}/{max(legit):.4f}" if legit else ""
            lines.append(f"| {K} | {s} | " + " | ".join(cells) +
                         f" | {bt[1] if bt else ''} ({fmt(vals.get(bt[1]) if bt else None, 4)}) | "
                         f"{bv[1] if bv else ''} ({fmt(vals.get(bv[1]) if bv else None, 4)}) | {mm} |")
    return out, "\n".join(lines)


def recovery_tables(n):
    out = {}
    ceil = J("c_true_param_recovery.json")
    lines = ["### (c) recovery of the true mechanism IDs (test set, MAP assignments)", "",
             f"Ceiling (TRUE parameters): ARI from joint z = {ceil['ARI_joint_z']:.3f}, from x only = {ceil['ARI_x_only']:.3f}", "",
             "| seed | model | train LL | ARI (z) | ARI (x) | E‖g−m‖²/M |", "|---|---|---:|---:|---:|---:|"]
    for s in SEEDS:
        r = J(f"c_gmm_K7_n{n}_s{s}.json")
        if r is None:
            continue
        sel = r["selected"]
        items = [("free-mean, selected of 5", sel), ("EM from truth (diag)", r["oracle_init"])]
        zm = r["zero_mean_restarts"]
        zsel = [z for z in zm if z["label"] == f"zero-mean {r['zero_mean_selected_restart']}"]
        if zsel:
            items.append(("zero-mean, selected of 5", zsel[0]))
        for lab, it in items:
            lines.append(f"| {s} | {lab} | {it['train_loglik']:.4f} | {it['recovery']['ARI_joint_z']:.3f} | "
                         f"{it['recovery']['ARI_x_only']:.3f} | {it['test']['approx']:.5f} |")
        out[str(s)] = dict(true_param_train_LL=r["train_loglik_true_params"],
                           restarts=[dict(LL=x["train_loglik"], approx=x["test"]["approx"],
                                          ARI_z=x["recovery"]["ARI_joint_z"]) for x in r["restarts"]],
                           oracle_init_LL=r["oracle_init"]["train_loglik"],
                           zero_mean=[dict(label=x["label"], LL=x["train_loglik"], approx=x["test"]["approx"],
                                           ARI_z=x["recovery"]["ARI_joint_z"]) for x in zm])
    lines += ["", "Restart outcomes (train LL / test E‖g−m‖²/M), free-mean K=7:", ""]
    for s in SEEDS:
        r = J(f"c_gmm_K7_n{n}_s{s}.json")
        if r is None:
            continue
        ll0 = r["oracle_init"]["train_loglik"]
        lines.append(f"- seed {s} (EM-from-truth LL {ll0:.4f}, true-parameter LL {r['train_loglik_true_params']:.4f}): " +
                     "; ".join(f"{x['train_loglik']:.4f}/{x['test']['approx']:.5f}" for x in r["restarts"]))
        r20 = J(f"c_gmm20_K7_n{n}_s{s}.json")
        if r20:
            lines.append(f"  - 20 restarts: {r20['n_reaching_ML_basin']}/20 reach the ML basin; selected restart "
                         f"{r20['selected_restart']} -> {r20['selected']['approx']:.5f}")
    return out, "\n".join(lines)


def confusion(n, s, which="selected"):
    r = J(f"c_gmm_K7_n{n}_s{s}.json")
    if r is None:
        return None
    it = r["selected"] if which == "selected" else r["oracle_init"]
    C = np.array(it["recovery"]["confusion_joint_z"], dtype=float)
    rr, cc = linear_sum_assignment(-C)
    order = list(cc[np.argsort(rr)]) + [j for j in range(C.shape[1]) if j not in cc]
    return C[:, order]


def merges_splits(C, thr=0.15):
    """Describe merges (a component taking >thr of two mechanisms) and splits (a mechanism spread over >1 comp)."""
    rowp = C / C.sum(1, keepdims=True)
    colp = C / np.maximum(C.sum(0, keepdims=True), 1)
    desc = []
    for j in range(C.shape[1]):
        big = [NAMES[i] for i in range(KT) if rowp[i, j] > thr]
        if len(big) > 1:
            desc.append(f"component {j} absorbs " + " + ".join(f"{NAMES[i]} ({100 * rowp[i, j]:.0f}% of it)"
                                                                for i in range(KT) if rowp[i, j] > thr))
    for i in range(KT):
        comps = [j for j in range(C.shape[1]) if rowp[i, j] > thr]
        if len(comps) > 1:
            desc.append(f"{NAMES[i]} split over components " + ", ".join(f"{j} ({100 * rowp[i, j]:.0f}%)" for j in comps))
    return desc


SHORT = {"a2_zero": "(a') IDs, plug-in MLE, zero-mean", "a2_free": "(a') IDs, plug-in MLE",
         "a_reduced": "(a) IDs, prototype recipe, 1718 params", "a_full": "(a) IDs, prototype recipe (document)",
         "c0_K7": "(c0) no IDs, EM zero-mean K=7", "c_K7_20": "(c) no IDs, EM K=7, 20 restarts",
         "c_K7": "(c) no IDs, EM K=7, 5 restarts", "c_K10": "(c) no IDs, EM K=10", "c_K4": "(c) no IDs, EM K=4",
         "f_full": "(f) no IDs, conditional-NLL fit", "b_K7_val": "(b) no IDs, E2E MSE K=7 (val pick)",
         "b_K7_train": "(b) no IDs, E2E MSE K=7 (train pick)", "b_K4_val": "(b) no IDs, E2E MSE K=4",
         "b_K10_val": "(b) no IDs, E2E MSE K=10", "d_gmm_gmr": "(d) no IDs, MSE gate, GMM experts, GMR init",
         "d_gmm_zero": "(d) no IDs, MSE gate, GMM experts, zero init", "e_20k": "(e) no IDs, MLP 20k params",
         "e_2k": "(e) no IDs, MLP 2k params", "c_oracle": "[diag] EM started at truth",
         "f_gate_truth": "[diag] NLL gate, true experts, from truth", "f_gate_zero": "[diag] NLL gate, true experts",
         "d_true_truth": "[diag] MSE gate, true experts, from truth", "d_true_zero": "[diag] MSE gate, true experts",
         "b_truth": "[diag] E2E MSE started at truth", "linear_ols": "linear OLS (136 params)"}


def figures(rows24, rows96, n=24000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    col = {"ID-supervised": "#257de0", "ID-free": "#f47230", "privileged diagnostic": "#00b894", "baseline": "#9c9c9c"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": ink2, "axes.labelcolor": ink, "xtick.color": ink2,
                         "ytick.color": ink2, "text.color": ink})
    # --- Fig 1: dot plot of E||g-m||^2/M at 24k ------------------------------------------------------
    order = [k for k in ["a2_zero", "a2_free", "a_reduced", "a_full", "c0_K7", "c_K7_20", "c_K7", "c_K10", "c_K4",
                         "f_full", "b_K7_val", "b_K7_train", "b_K4_val", "b_K10_val", "d_gmm_gmr", "d_gmm_zero", "e_20k",
                         "e_2k", "c_oracle", "f_gate_truth", "f_gate_zero", "d_true_truth", "d_true_zero", "b_truth",
                         "linear_ols"] if k in rows24]
    fig, ax = plt.subplots(figsize=(9.6, 0.32 * len(order) + 1.6))
    for i, k in enumerate(order):
        r = rows24[k]
        y = len(order) - 1 - i
        vals = [r["per_seed"][s]["approx"] for s in r["per_seed"]]
        ax.scatter(vals, [y] * len(vals), s=34, color=col[r["family"]], edgecolor="white", linewidth=1.2, zorder=3)
        ax.plot([np.mean(vals)] * 2, [y - 0.3, y + 0.3], color=ink, linewidth=1.2, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([SHORT.get(k, k) for k in order][::-1], fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("E‖g(x) − m(x)‖² / M on 200k test histories (= excess MSE over Bayes), log scale")
    ax.grid(axis="x", color=grid, linewidth=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markersize=6, label=f)
               for f, c in col.items() if any(rows24[k]["family"] == f for k in order)]
    handles.append(plt.Line2D([], [], color=ink, linewidth=1.2, label="mean over 3 training seeds"))
    ax.legend(handles=handles, loc="upper right", fontsize=7.5, frameon=False)
    fig.suptitle("Distance to the Bayes forecaster after 24k training windows (one dot per training seed)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_gap_to_bayes_24k.png"), dpi=170)
    plt.close(fig)
    # --- Fig 2: 24k -> 96k ---------------------------------------------------------------------------
    keys = [k for k in ["a_full", "a2_free", "c_K7", "c0_K7"] if k in rows24 and k in rows96]
    if keys:
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        pal = ["#257de0", "#f47230", "#00b894", "#f2a600"]
        ends = []
        for c, k in zip(pal, keys):
            y = [rows24[k]["approx_mean"], rows96[k]["approx_mean"]]
            ax.plot([24000, 96000], y, color=c, linewidth=2, marker="o", markersize=7, markeredgecolor="white")
            ends.append([np.log10(y[1]), k])
        ends.sort()
        for i in range(1, len(ends)):                       # keep direct labels >= 0.045 decades apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.045)
        for ly, k in ends:
            ax.annotate(SHORT.get(k, k), (96000, rows96[k]["approx_mean"]), xytext=(100000, 10 ** ly),
                        textcoords="data", va="center", fontsize=7.5, color=ink)
        if "c_K7" in keys and "c_K7_20" in rows24:
            cc = pal[keys.index("c_K7")]
            yv = rows24["c_K7_20"]["approx_mean"]
            ax.scatter([24000], [yv], s=46, facecolor="white", edgecolor=cc, linewidth=1.8, zorder=5)
            ax.annotate("(c) at 24k with 20 restarts\n(5-restart mean includes one\nlocal-optimum seed)", (24000, yv),
                        xytext=(-8, -2), textcoords="offset points", ha="right", va="top", fontsize=7, color=ink2)
        y0 = rows24[keys[0]]["approx_mean"]
        ax.plot([24000, 96000], [y0, y0 / 4], color=ink2, linestyle="--", linewidth=1)
        ax.annotate("1/n slope", (60000, y0 / 2.2), fontsize=7.5, color=ink2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([24000, 96000])
        ax.set_xticklabels(["24k", "96k"])
        ax.set_xlim(9000, 420000)
        ax.set_ylabel("E‖g − m‖² / M (mean of 3 seeds)")
        ax.set_xlabel("training windows")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_title("Learning curve: ID-supervised vs ID-free generative", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig2_learning_curve.png"), dpi=170)
        plt.close(fig)
    # --- Fig 3: E2E validation curves --------------------------------------------------------------
    d = J("diag_b_curves_K7_n24000_s0_lam1e-08.json")
    if d:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1]))
        ax = axes[0]
        for c, init, lab in zip(["#257de0", "#f47230", "#00b894"], ["truth", "gmm", "rand0"],
                                ["start = exact Bayes (diag)", "start = GMM/GMR (method c)", "random start"]):
            cur = d["curves"][init]
            ax.plot([r["it"] for r in cur], [r["val_approx"] for r in cur], color=c, linewidth=2, label=lab)
        a_ref = rows24.get("a_full", {}).get("approx_mean")
        if a_ref:
            ax.axhline(a_ref, color=ink2, linestyle="--", linewidth=1)
            ax.annotate("ID-supervised prototype (a), mean of 3 seeds", (150, a_ref * 0.78), fontsize=7.5, color=ink2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("L-BFGS iteration")
        ax.set_ylabel("validation E‖g − m‖² / M")
        ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_title("End-to-end MSE training, K=7, seed 0, λ=1e-8", fontsize=10, loc="left")
        ax = axes[1]
        lams = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
        for c, init, lab in zip(["#f47230", "#00b894"], ["gmm", "rand0"], ["GMM start", "random start"]):
            ys = []
            for lam in lams:
                dd = J(f"diag_b_curves_K7_n24000_s0_lam{lam:g}.json")
                ys.append(dd["curves"][init][-1]["val_approx"] if dd and init in dd["curves"] else np.nan)
            ax.plot(lams, ys, color=c, linewidth=2, marker="o", markersize=7, markeredgecolor="white", label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("gate ridge λ")
        ax.set_ylabel("final validation E‖g − m‖² / M")
        ax.legend(frameon=False, fontsize=7.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color=grid, linewidth=0.8)
        ax.set_title("Ridge on the gate does not rescue it", fontsize=10, loc="left")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "fig3_e2e_overfitting.png"), dpi=170)
        plt.close(fig)
    # --- Fig 4: confusion matrices -------------------------------------------------------------------
    ceil = J("c_true_param_recovery.json")
    mats = [("TRUE parameters (ceiling)", np.array(ceil["confusion_joint_z"], dtype=float))]
    c0 = confusion(n, 0)
    c1 = confusion(n, 1)
    if c0 is not None:
        mats.append(("EM, seed 0 (ML basin)", c0))
    if c1 is not None:
        mats.append(("EM, seed 1 (local optimum)", c1))
    fig, axes = plt.subplots(1, len(mats), figsize=(4.0 * len(mats), 3.9))
    short = ["white", "AR+", "AR−", "per", "locper", "RBF", "trend"]
    for ax, (tt, C) in zip(np.atleast_1d(axes), mats):
        R = C / C.sum(1, keepdims=True)
        ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                if R[i, j] >= 0.05:
                    ax.text(j, i, f"{100 * R[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if R[i, j] > 0.55 else ink)
        ax.set_yticks(range(KT))
        ax.set_yticklabels(short, fontsize=7.5)
        ax.set_xticks(range(R.shape[1]))
        ax.set_xticklabels([str(j) for j in range(R.shape[1])], fontsize=7.5)
        ax.set_xlabel("mixture component (Hungarian-ordered)")
        ax.set_title(tt, fontsize=9.5, loc="left")
    fig.suptitle("Row-normalised confusion (%) of MAP component given the full window z vs true mechanism", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_confusion.png"), dpi=170)
    plt.close(fig)


def main():
    summary = {}
    md = ["# Item I1 (idfree) — aggregated tables", "",
          f"Test set: {N_TEST} windows (entropy {TEST_ENTROPY}); Bayes MSE on it = {T.loss_bayes.mean():.6f} "
          f"± {T.loss_bayes.std(ddof=1) / np.sqrt(T.n):.6f}. Validation set: {N_VAL} windows (entropy {VAL_ENTROPY}).",
          "E‖g−m‖²/M is the per-step mean squared distance to the exact Bayes forecaster m(x); its population mean "
          "equals MSE(g) − MSE(Bayes). Per-seed SEs are over test windows (paired for the MSE difference).", ""]
    rows24, preds24 = evaluate_all(24000)
    summary["n24000"] = rows24
    md.append(table_main(rows24, "Main table, 24k training windows"))
    pairs = [("a2_free", "a_full"), ("a2_zero", "a_reduced"), ("a_reduced", "a_full"), ("c_K7", "a_full"),
             ("c_K7_20", "a_full"), ("c0_K7", "a_full"), ("c0_K7", "a_reduced"), ("c0_K7", "a2_zero"),
             ("c_K7_20", "a2_free"), ("c_oracle", "a2_free"), ("b_K7_val", "a_full"), ("d_gmm_gmr", "c_K7"),
             ("e_20k", "a_full"), ("e_2k", "a_full"), ("f_full", "a_full"), ("f_full", "b_K7_val"),
             ("f_gate_zero", "d_true_zero")]
    pd24 = paired(preds24, pairs)
    summary["paired_24k"] = pd24
    md += ["", "### Paired comparisons on the common test set, 24k (per seed: Δ E‖g−m‖²/M ± SE; Δ MSE ± paired SE)", "",
           "| comparison | seed 0 | seed 1 | seed 2 | mean Δapprox (SD over seeds) |", "|---|---|---|---|---|"]
    for k, v in pd24.items():
        cells = []
        for s in SEEDS:
            x = v["per_seed"].get(str(s))
            cells.append("" if x is None else f"{x['approx_diff']:+.5f}±{x['approx_diff_se']:.5f} (ΔMSE {x['loss_diff']:+.5f}±{x['loss_diff_se']:.5f})")
        md.append(f"| {k} | " + " | ".join(cells) + f" | {v['approx_diff_mean']:+.5f} ({fmt(v['approx_diff_sd_over_seeds'])}) |")
    rows96, preds96 = evaluate_all(96000)
    summary["n96000"] = rows96
    if rows96:
        md += ["", table_main(rows96, "96k training windows")]
        pd96 = paired(preds96, [("a2_free", "a_full"), ("a2_zero", "a_reduced"), ("c_K7", "a_full"),
                                ("c0_K7", "a_full"), ("c0_K7", "a2_zero"), ("c_K7", "a2_free")])
        summary["paired_96k"] = pd96
        md += ["", "| comparison (96k) | seed 0 | seed 1 | seed 2 | mean Δapprox |", "|---|---|---|---|---|"]
        for k, v in pd96.items():
            cells = [("" if v["per_seed"].get(str(s)) is None else
                      f"{v['per_seed'][str(s)]['approx_diff']:+.5f}±{v['per_seed'][str(s)]['approx_diff_se']:.5f}")
                     for s in SEEDS]
            md.append(f"| {k} | " + " | ".join(cells) + f" | {v['approx_diff_mean']:+.5f} |")
        md += ["", "| method | 24k mean | 96k mean | ratio 24k/96k (1/n scaling = 4) |", "|---|---:|---:|---:|"]
        for k in rows96:
            if k in rows24:
                md.append(f"| {rows24[k]['label']} | {rows24[k]['approx_mean']:.5f} | {rows96[k]['approx_mean']:.5f} | "
                          f"{rows24[k]['approx_mean'] / rows96[k]['approx_mean']:.2f} |")
    sp, md_sp = e2e_spread(24000)
    summary["e2e_spread_24k"] = sp
    md += ["", md_sp]
    rec, md_rec = recovery_tables(24000)
    summary["recovery_24k"] = rec
    md += ["", md_rec]
    ms = {}
    for s in SEEDS:
        C = confusion(24000, s)
        if C is not None:
            ms[str(s)] = merges_splits(C)
    summary["merges_splits_selected_24k"] = ms
    md += ["", "Merges/splits of the selected free-mean EM solution (component shares > 15% of a mechanism):", ""]
    for s, dsc in ms.items():
        md.append(f"- seed {s}: " + ("; ".join(dsc) if dsc else "none above threshold"))
    md += ["", "Per-mechanism E‖g−m‖²/M (mean over seeds, test windows grouped by true mechanism):", "",
           "| method | " + " | ".join(NAMES) + " |", "|---|" + "---:|" * KT]
    for k in ("a_full", "a2_free", "c_K7", "c0_K7", "c_oracle", "b_K7_val", "d_true_zero", "e_20k"):
        if k in rows24:
            md.append(f"| {k} | " + " | ".join(f"{rows24[k]['approx_by_mechanism_mean'][nm]:.5f}" for nm in NAMES) + " |")
    # per-seed by-mechanism for the free-mean EM (good vs local optimum)
    for s in SEEDS:
        r = J(f"c_gmm_K7_n24000_s{s}.json")
        if r:
            md.append(f"| c_K7 seed {s} selected | " + " | ".join(f"{r['selected']['test']['approx_by_mechanism'][nm]:.5f}" for nm in NAMES) + " |")
    for name, title in (("diag_fisher_nmc40000.json", "Local asymptotics of gate learning (diag_fisher.py)"),
                        ("count_params.json", "Parameter counting (count_params.py)")):
        d = J(name)
        if d:
            summary[name.replace(".json", "")] = d
    for s in SEEDS:
        d = J(f"diag_a_ce_scan_n24000_s{s}.json")
        if d:
            summary[f"diag_a_ce_scan_s{s}"] = d
    chk = {}
    for n in (24000, 96000):
        for sd in SEEDS:
            pa, pb = P(f"a_full_n{n}_s{sd}.npz"), P(f"a2_plugin_free_n{n}_s{sd}.npz")
            if os.path.exists(pa) and os.path.exists(pb):
                chk[f"n{n}_s{sd}"] = float(np.abs(np.load(pa)["E"] - np.load(pb)["E"]).max())
    summary["check_a_and_a2free_share_experts_max_abs_diff"] = chk
    sel = J("e_mlp_selection_n24000.json")
    if sel:
        summary["e_mlp_selection"] = sel
    # validation ranking of ID-free methods at 24k (decides the 96k runs)
    free = sorted([(r["val_excess_mean"], k) for k, r in rows24.items() if r["family"] == "ID-free"])
    summary["idfree_validation_ranking_24k"] = [dict(method=k, val_excess_mean=v) for v, k in free]
    md += ["", "### ID-free methods ranked by validation excess MSE at 24k (used to choose the 96k runs)", ""]
    md += [f"{i + 1}. {k}: {v:.5f}" for i, (v, k) in enumerate(free)]
    save_json(summary, os.path.join(RES, "summary.json"))
    with open(os.path.join(RES, "tables.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    figures(rows24, rows96)
    print("\n".join(md))


if __name__ == "__main__":
    main()
