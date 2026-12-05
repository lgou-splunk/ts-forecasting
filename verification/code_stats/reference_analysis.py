"""Model-free analyses on the common test set (tasks 4, 5, 6).

  T4  hard (MAP plug-in) vs soft (Bayes model averaging) gating; per-mechanism
      Bayes / oracle / MAP / linear MSE; identification cost per mechanism;
      MAP confusion matrix.
  T5  simple baselines (seasonal naive, last value, history mean, drift, local AR(p)
      by per-series OLS, single-kernel GPs, GP with marginal-likelihood kernel selection).
  T6  white-noise hallucination of the mixture Bayes predictor, the analytic best linear
      predictor and the document's gated student (on an extra 200k white-only set).
Writes results/reference_analysis.json and prints all cited numbers.
"""
import json
import time

import numpy as np
from scipy.special import logsumexp

import common as c

cfp = c.cfp
t_start = time.time()
ts = c.TestSet()
n, lab, Y = ts.n, ts.labels, ts.Y
out = dict(env=c.env_info(), n_test=n, class_counts=np.bincount(lab, minlength=c.K).tolist())
mom = ts.mom
print(json.dumps(out["env"]))
print(f"n_test={n}, R0={mom['R0']:.6f}, Rlin={mom['Rlin']:.6f}, Roracle={mom['Roracle']:.6f}")

# ------------------------------------------------------------------ T4
lb = ts.loss_bayes
out["bayes_mse"] = c.mean_se(lb)
out["bayes_E_trV_over_M"] = c.mean_se(ts.bayes_var.mean(axis=1))
out["oracle_mse"] = c.mean_se(ts.loss_oracle)
kmap = ts.w.argmax(axis=1)
map_pred = ts.true_experts[np.arange(n), kmap]
loss_map = ts.loss(map_pred)
out["map_mse"] = c.mean_se(loss_map)
out["map_minus_bayes"] = c.paired(loss_map, lb)
out["map_minus_bayes_via_identity"] = c.mean_se(np.mean((map_pred - ts.bayes) ** 2, axis=1))
out["bayes_minus_oracle"] = c.paired(lb, ts.loss_oracle)
# section-5 identity: R_Bayes - R_oracle = E_x[sum_k w_k ||m_k - m||^2]/M
between = np.einsum("nk,nkh->n", ts.w, (ts.true_experts - ts.bayes[:, None, :]) ** 2) / c.H
out["identification_cost_sec5_formula"] = c.mean_se(between)
out["map_accuracy"] = float(np.mean(kmap == lab))
out["posterior_max_gt_0.99"] = float(np.mean(ts.w.max(axis=1) > 0.99))
ent = -np.sum(np.where(ts.w > 0, ts.w * ts.logw, 0.0), axis=1)
out["posterior_entropy_mean_nats"] = c.mean_se(ent)
conf = np.zeros((c.K, c.K))
np.add.at(conf, (lab, kmap), 1)
out["map_confusion_row_normalized"] = (conf / conf.sum(axis=1, keepdims=True)).round(4).tolist()
linf = ts.X @ mom["A"].T
loss_linf = ts.loss(linf)
per = {}
for k, name in enumerate(c.NAMES):
    m = lab == k
    cost_direct = c.paired(lb[m], ts.loss_oracle[m])
    cost_cond = c.mean_se(np.mean((ts.true_experts[m, k] - ts.bayes[m]) ** 2, axis=1))
    per[name] = dict(n=int(m.sum()),
                     oracle_exact=float(np.trace(c.BANK[k]["S"]) / c.H),
                     oracle_test=c.mean_se(ts.loss_oracle[m]),
                     bayes=c.mean_se(lb[m]),
                     map=c.mean_se(loss_map[m]),
                     linear_formula=c.mean_se(loss_linf[m]),
                     id_cost_bayes_minus_oracle=cost_direct,
                     id_cost_E_norm_mk_minus_m=cost_cond,
                     id_cost_share=None,
                     map_minus_bayes=c.paired(loss_map[m], lb[m]),
                     map_recall=float(np.mean(kmap[m] == k)),
                     mean_posterior_on_true=float(ts.w[m, k].mean()))
tot = sum(c.PI[k] * per[nm]["id_cost_E_norm_mk_minus_m"][0] for k, nm in enumerate(c.NAMES))
for k, nm in enumerate(c.NAMES):
    per[nm]["id_cost_share"] = float(c.PI[k] * per[nm]["id_cost_E_norm_mk_minus_m"][0] / tot)
out["per_mechanism"] = per
out["identification_cost_sum_pi_k_cost_k"] = float(tot)
print(f"Bayes MSE {out['bayes_mse']}, E trV/M {out['bayes_E_trV_over_M']}, oracle {out['oracle_mse']}")
print(f"MAP plug-in MSE {out['map_mse']}; MAP-Bayes paired {out['map_minus_bayes']}; via identity "
      f"{out['map_minus_bayes_via_identity']}; MAP accuracy {out['map_accuracy']:.4f}; "
      f"P(max w>0.99) {out['posterior_max_gt_0.99']:.4f}; mean posterior entropy {out['posterior_entropy_mean_nats']}")
print(f"Bayes-oracle paired {out['bayes_minus_oracle']}; sec-5 formula {out['identification_cost_sec5_formula']}; "
      f"sum_k pi_k cost_k {tot:.6f}")
print("per-mechanism: name n | oracle_exact | Bayes | MAP | linear | id-cost (cond.) share | MAP recall | E w_true")
for nm, d in per.items():
    print(f"  {nm:15s} {d['n']:6d} | {d['oracle_exact']:.4f} | {d['bayes'][0]:.4f}+-{d['bayes'][1]:.4f} | "
          f"{d['map'][0]:.4f} | {d['linear_formula'][0]:.4f} | {d['id_cost_E_norm_mk_minus_m'][0]:.5f}"
          f"+-{d['id_cost_E_norm_mk_minus_m'][1]:.5f} {100 * d['id_cost_share']:.1f}% | {d['map_recall']:.4f} | "
          f"{d['mean_posterior_on_true']:.4f}")
print("MAP confusion (rows=true, cols=MAP):")
for nm, row in zip(c.NAMES, out["map_confusion_row_normalized"]):
    print(f"  {nm:15s} " + " ".join(f"{v:6.3f}" for v in row))

# ------------------------------------------------------------------ T5 baselines
X = ts.X


def local_ar(X, p, intercept):
    N, Lx = X.shape
    rows = Lx - p
    lagged = np.stack([X[:, p - i - 1:Lx - i - 1] for i in range(p)], axis=2)  # (N, rows, p)
    Z = np.concatenate([np.ones((N, rows, 1)), lagged], axis=2) if intercept else lagged
    yv = X[:, p:]
    coef = np.einsum("nij,nj->ni", np.linalg.pinv(Z), yv)  # min-norm least squares per series
    hist = list(X[:, -p:].T)  # last p values, oldest first
    preds = []
    for h in range(c.H):
        nxt = coef[:, 0].copy() if intercept else np.zeros(N)
        for i in range(p):
            nxt += coef[:, i + (1 if intercept else 0)] * hist[-1 - i]
        preds.append(nxt)
        hist.append(nxt)
    P = np.column_stack(preds)
    phi = coef[:, 1:] if intercept else coef
    return P, phi


baselines = {
    "zero_mean": np.zeros_like(Y),
    "last_value": np.repeat(X[:, -1:], c.H, axis=1),
    "seasonal_naive_8": X[:, 8:16].copy(),
    "history_mean": np.repeat(X.mean(axis=1, keepdims=True), c.H, axis=1),
    "drift": X[:, -1:] + np.arange(1, c.H + 1)[None, :] * (X[:, -1:] - X[:, :1]) / 15.0,
}
ar_info = {}
for p in (1, 2, 3):
    for icpt in (False, True):
        P, phi = local_ar(X, p, icpt)
        nm = f"local_AR{p}_{'c' if icpt else 'nc'}"
        baselines[nm] = P
        # explosive fits: companion spectral radius > 1
        comp = np.zeros((n, p, p))
        comp[:, 0, :] = phi
        if p > 1:
            comp[:, 1:, :-1] = np.eye(p - 1)
        rad = np.abs(np.linalg.eigvals(comp)).max(axis=1)
        ar_info[nm] = dict(frac_explosive=float(np.mean(rad > 1)),
                           max_abs_forecast=float(np.abs(P).max()))
for j, nm in enumerate(c.NAMES):
    baselines[f"GP_single_kernel_{nm}"] = ts.true_experts[:, j]
# GP / Kalman with type-II ML kernel selection among the 7 kernels (pi uniform => equals MAP)
ll = np.stack([-0.5 * it["logdet"] - 0.5 * np.einsum("ni,ij,nj->n", X, it["precision"], X)
               for it in c.BANK], axis=1)
ksel = ll.argmax(axis=1)
baselines["GP_ML_kernel_selection"] = ts.true_experts[np.arange(n), ksel]
out["GP_ML_selection_equals_MAP"] = bool(np.array_equal(ksel, kmap))
baselines["linear_formula"] = linf
baselines["Bayes_mixture"] = ts.bayes
baselines["MAP_plugin"] = map_pred
baselines["oracle_ID"] = ts.oracle
bl = {}
for nm, P in baselines.items():
    lo = ts.loss(P)
    d = dict(mse=c.mean_se(lo), minus_bayes=c.paired(lo, lb),
             per_mechanism={mn: float(lo[lab == k].mean()) for k, mn in enumerate(c.NAMES)})
    if nm in ar_info:
        d.update(ar_info[nm])
    bl[nm] = d
out["baselines"] = bl
# oracle choice of the best simple (non-Bayes, non-GP) baseline per mechanism
simple = ["zero_mean", "last_value", "seasonal_naive_8", "history_mean", "drift"] + \
         [f"local_AR{p}_{s}" for p in (1, 2, 3) for s in ("nc", "c")]
best_per_mech = {mn: min(simple, key=lambda b: bl[b]["per_mechanism"][mn]) for mn in c.NAMES}
best_simple_oracle = float(sum(c.PI[k] * bl[best_per_mech[mn]]["per_mechanism"][mn]
                               for k, mn in enumerate(c.NAMES)))
out["best_simple_baseline_per_mechanism"] = best_per_mech
out["mse_if_best_simple_baseline_chosen_with_true_label"] = best_simple_oracle
print(f"GP with ML kernel selection identical to MAP plug-in: {out['GP_ML_selection_equals_MAP']}")
hdr = "  " + " ".join(f"{mn[:9]:>9s}" for mn in c.NAMES)
print(f"baselines (MSE +- SE; paired MSE-Bayes +- SE; per-mechanism MSE):\n{'':43s}{hdr}")
for nm, d in bl.items():
    extra = f" explosive={d['frac_explosive']:.3f}" if "frac_explosive" in d else ""
    print(f"  {nm:28s} {d['mse'][0]:9.4f}+-{d['mse'][1]:.4f} {d['minus_bayes'][0]:+9.4f}+-{d['minus_bayes'][1]:.4f} "
          + " ".join(f"{d['per_mechanism'][mn]:9.4f}" for mn in c.NAMES) + extra)
print("best simple baseline per mechanism (label oracle):", best_per_mech,
      f"-> mixture MSE {best_simple_oracle:.4f}")

# ------------------------------------------------------------------ T6 hallucination
NW = 200_000
white_traj, _ = cfp.sample([c.BANK[0]], np.array([1.0]), NW, np.random.default_rng(c.seed_seq(2)))
Xw, Yw = white_traj[:, :c.L], white_traj[:, c.L:]
mw, vw, ww, exw = cfp.bayes_prediction(Xw, c.BANK, c.PI)
lzero = np.mean(Yw ** 2, axis=1)
lbw = np.mean((Yw - mw) ** 2, axis=1)
hal = dict(n_white=NW)
hal["bayes_mean_sq"] = c.mean_se(np.mean(mw ** 2, axis=1))
hal["bayes_mean_abs"] = c.mean_se(np.mean(np.abs(mw), axis=1))
hal["bayes_minus_zero_mse"] = c.paired(lbw, lzero)
hal["zero_mse"] = c.mean_se(lzero)
hal["w_white_mean"] = float(ww[:, 0].mean())
hal["w_white_quantiles_1_5_10_50"] = np.quantile(ww[:, 0], [0.01, 0.05, 0.10, 0.5]).tolist()
hal["frac_MAP_not_white"] = float(np.mean(ww.argmax(axis=1) != 0))
hal["mean_posterior_mass_per_class"] = dict(zip(c.NAMES, ww.mean(axis=0).round(6).tolist()))
hal["frac_max_abs_mean_gt_0.1"] = float(np.mean(np.abs(mw).max(axis=1) > 0.1))
bins = [0, 0.5, 0.9, 0.99, 0.999, 1.0000001]
hal["bayes_mean_sq_by_w_white_bin"] = []
contrib = np.mean(mw ** 2, axis=1)
for lo_, hi_ in zip(bins[:-1], bins[1:]):
    msk = (ww[:, 0] >= lo_) & (ww[:, 0] < hi_)
    hal["bayes_mean_sq_by_w_white_bin"].append(
        dict(bin=[lo_, min(hi_, 1.0)], frac=float(msk.mean()),
             mean_sq=float(contrib[msk].mean()) if msk.any() else None,
             share_of_excess=float(contrib[msk].sum() / contrib.sum())))
Alin = mom["A"]
hal["linear_exact_mean_sq"] = float(np.trace(Alin @ c.BANK[0]["C"] @ Alin.T) / c.H)
hal["linear_mc_mean_sq"] = c.mean_se(np.mean((Xw @ Alin.T) ** 2, axis=1))
# KL(N(0,C_white) || N(0,C_k)) over the 16-point history: expected log Bayes factor for white
Cw = c.BANK[0]["C"]
kls = {}
for k, it in enumerate(c.BANK):
    kls[it["name"]] = float(0.5 * (np.trace(it["precision"] @ Cw) - c.L + it["logdet"] - c.BANK[0]["logdet"]))
hal["KL_white_to_k_nats"] = kls
# document's gated student on the same white-only set
with np.load(c.REPO / "original" / "artifacts" / "trained_model.npz") as z:
    gate, experts = z["gate"], z["experts"]
Fw, _ = cfp.quadratic_features(Xw)
lgw = Fw @ gate
qw = np.exp(lgw - logsumexp(lgw, axis=1, keepdims=True))
gw = np.einsum("nk,nkh->nh", qw, np.einsum("ni,kih->nkh", np.column_stack((np.ones(NW), Xw)), experts))
hal["doc_student_mean_sq"] = c.mean_se(np.mean(gw ** 2, axis=1))
hal["doc_student_minus_zero_mse"] = c.paired(np.mean((Yw - gw) ** 2, axis=1), lzero)
hal["doc_student_minus_bayes_mse"] = c.paired(np.mean((Yw - gw) ** 2, axis=1), lbw)
hal["doc_student_q_white_mean"] = float(qw[:, 0].mean())
hal["doc_student_intercept_white_expert"] = experts[0][0].tolist()
out["hallucination_white"] = hal
print("white-only set (200k): Bayes E||m||^2/M =", hal["bayes_mean_sq"], "; MSE(Bayes)-MSE(0) =",
      hal["bayes_minus_zero_mse"], "; E|m| =", hal["bayes_mean_abs"])
print("  w_white mean", round(hal["w_white_mean"], 5), "quantiles(1,5,10,50%)",
      np.round(hal["w_white_quantiles_1_5_10_50"], 5).tolist(), "P(MAP!=white)", hal["frac_MAP_not_white"],
      "P(max|m|>0.1)", hal["frac_max_abs_mean_gt_0.1"])
print("  posterior mass by class:", hal["mean_posterior_mass_per_class"])
print("  excess by w_white bin:", [(b["bin"], round(b["frac"], 4), b["mean_sq"], round(b["share_of_excess"], 3))
                                    for b in hal["bayes_mean_sq_by_w_white_bin"]])
print("  analytic best linear on white: exact E||A x||^2/M =", round(hal["linear_exact_mean_sq"], 6), "MC",
      hal["linear_mc_mean_sq"])
print("  KL(white||k) nats:", {k: round(v, 3) for k, v in kls.items()})
print("  doc gated student: E||g||^2/M =", hal["doc_student_mean_sq"], "; MSE(g)-MSE(0) =",
      hal["doc_student_minus_zero_mse"], "; MSE(g)-MSE(Bayes) =", hal["doc_student_minus_bayes_mse"],
      "; mean q_white", round(hal["doc_student_q_white_mean"], 5))
(c.RESULTS / "reference_analysis.json").write_text(json.dumps(out, indent=1))
print(f"wrote results/reference_analysis.json ({time.time() - t_start:.0f}s)")
