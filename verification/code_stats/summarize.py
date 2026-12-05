"""Summaries for tasks 2 (multi-seed) and 3 (learning curves) from results/students_eval.json.

Also computes two finite-sample THEORY predictions to compare with the measured curves:
  * linear student: E[7.1 penalty] ~= (1/(nM)) sum_h tr(Sigma_z^{-1} E[z z^T e_h^2]),
    z=[1,x], e = y - A x (sandwich / misspecified-OLS asymptotics; moments by MC on the test set);
  * experts with oracle routing (exact Gaussian-design OLS expectation, given class counts n_k):
    E = sum_k pi_k tr(S_k)/M * [1/n_k + (1+1/n_k) p/(n_k-p-2)],  p = 16;
  * gate: E KL(w||q) ~= d/(2n), d=(K-1)*153=918 (well-specified multinomial MLE asymptotics).
"""
import json
import re

import numpy as np

import common as c

ev = json.loads((c.RESULTS / "students_eval.json").read_text())
runs = {}
for tag, r in ev.items():
    m = re.fullmatch(r"n(\d+)_s(\d+)", tag)
    if m:
        runs.setdefault(int(m.group(1)), []).append(r)

METRICS = {
    "gated_minus_bayes": lambda r: r["gated_minus_bayes"][0],
    "approx_term": lambda r: r["approx_term"][0],
    "identity_residual": lambda r: r["identity_residual"][0],
    "gate_KL": lambda r: r["gate_KL"][0],
    "approx_true_gate_learned_experts": lambda r: r["approx_true_gate_learned_experts"][0],
    "approx_learned_gate_true_experts": lambda r: r["approx_learned_gate_true_experts"][0],
    "expert_oracle_routing_excess_exact": lambda r: r["expert_oracle_routing_excess_exact"],
    "hard_student_minus_bayes": lambda r: r["hard_student_minus_bayes"][0],
    "linear_penalty_7_1": lambda r: r["linear_penalty_7_1"],
    "linear_minus_formula_test": lambda r: r["linear_minus_formula_test"][0],
    "gate_iterations": lambda r: r["optimizer"]["iterations"],
    "gate_grad_max": lambda r: r["optimizer"]["gradient_max_abs"],
    "train_CE_optimism": lambda r: r["optimizer"]["train_ce_bayes"] - r["optimizer"]["train_ce_student"],
}

# ---- theory ingredients
ts = c.TestSet()
e = ts.Y - ts.X @ ts.mom["A"].T
Sz_inv = np.linalg.inv(np.block([[np.ones((1, 1)), np.zeros((1, c.L))], [np.zeros((c.L, 1)), ts.mom["C"]]]))
sand = 0.0
for h in range(c.H):
    Mh = (ts.aug * e[:, h:h + 1] ** 2).T @ ts.aug / ts.n
    sand += np.trace(Sz_inv @ Mh)
sand /= c.H  # E[penalty] ~= sand / n
homo = (c.L + 1) * ts.mom["Rlin"]  # what a homoscedastic formula would give: (p+1) sigma^2 / n


def expert_theory(counts):
    p = c.L
    return float(sum(c.PI[k] * np.trace(it["S"]) / c.H * (1 / nk + (1 + 1 / nk) * p / (nk - p - 2))
                     for k, (it, nk) in enumerate(zip(c.BANK, counts))))


summary = dict(theory=dict(linear_sandwich_constant=float(sand), linear_homoscedastic_constant=float(homo),
                           gate_KL_constant=float((c.K - 1) * 153 / 2)))
print(f"theory constants: linear E[pen]*n ~= {sand:.3f} (sandwich; homoscedastic formula would give {homo:.3f}); "
      f"gate E[KL]*n ~= {(c.K - 1) * 153 / 2:.1f}")
summary["by_n"] = {}
for n_ in sorted(runs):
    rs = runs[n_]
    row = dict(n_seeds=len(rs))
    for k, f in METRICS.items():
        v = np.array([f(r) for r in rs], dtype=float)
        row[k] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else None,
                      min=float(v.min()), max=float(v.max()), values=v.tolist())
    row["theory_linear_penalty"] = float(sand / n_)
    row["theory_expert_oracle_routing"] = float(np.mean([expert_theory(r["optimizer"]["class_counts"]) for r in rs]))
    row["theory_gate_KL"] = float((c.K - 1) * 153 / (2 * n_))
    row["n_converged_ftol"] = int(sum("RELATIVE REDUCTION" in r["optimizer"].get("message", "") for r in rs))
    row["n_hit_maxiter"] = int(sum("ITERATIONS REACHED LIMIT" in r["optimizer"].get("message", "").upper()
                                   for r in rs))
    summary["by_n"][n_] = row

print("\nper-n summary (mean +- sd over seeds):")
cols = ["gated_minus_bayes", "approx_term", "gate_KL", "approx_true_gate_learned_experts",
        "approx_learned_gate_true_experts", "expert_oracle_routing_excess_exact", "linear_penalty_7_1",
        "hard_student_minus_bayes", "gate_iterations"]
for n_, row in summary["by_n"].items():
    print(f" n={n_:6d} seeds={row['n_seeds']:2d} conv(ftol)={row['n_converged_ftol']} maxiter={row['n_hit_maxiter']}")
    for k in cols:
        sd = row[k]["sd"]
        print(f"     {k:40s} {row[k]['mean']:.6g} +- {sd if sd is None else round(sd, 7)}  "
              f"[{row[k]['min']:.6g}, {row[k]['max']:.6g}]")
    print(f"     theory: linear pen {row['theory_linear_penalty']:.6g}; expert oracle-routing "
          f"{row['theory_expert_oracle_routing']:.6g}; gate KL {row['theory_gate_KL']:.6g}")

# ---- slopes on log-log (seed-level points)
summary["slopes"] = {}
ns = sorted(runs)
if len(ns) >= 3:
    print("\nlog-log slopes (OLS on seed-level points; SE from OLS residuals):")
    for k in ["gated_minus_bayes", "approx_term", "gate_KL", "approx_true_gate_learned_experts",
              "approx_learned_gate_true_experts", "expert_oracle_routing_excess_exact", "linear_penalty_7_1"]:
        xs, ys = [], []
        for n_ in ns:
            for v in summary["by_n"][n_][k]["values"]:
                if v > 0:
                    xs.append(np.log(n_))
                    ys.append(np.log(v))
        xs, ys = np.array(xs), np.array(ys)
        Xd = np.column_stack((np.ones_like(xs), xs))
        beta, *_ = np.linalg.lstsq(Xd, ys, rcond=None)
        resid = ys - Xd @ beta
        s2 = resid @ resid / (len(ys) - 2)
        se = np.sqrt(s2 * np.linalg.inv(Xd.T @ Xd)[1, 1])
        # slope on the upper half of n (asymptotic regime)
        sel = xs >= np.log(12000)
        b2, *_ = np.linalg.lstsq(Xd[sel], ys[sel], rcond=None)
        summary["slopes"][k] = dict(slope=float(beta[1]), se=float(se), n_points=int(len(ys)),
                                    slope_n_ge_12k=float(b2[1]))
        print(f"   {k:40s} slope {beta[1]:+.3f} +- {se:.3f} (all n, {len(ys)} pts); n>=12k: {b2[1]:+.3f}")

# ---- document seed typicality
if 24000 in summary["by_n"] and "doc_artifact" in ev:
    d = ev["doc_artifact"]
    row = summary["by_n"][24000]
    typ = {}
    for k in ["gated_minus_bayes", "approx_term", "gate_KL", "linear_penalty_7_1", "gate_iterations"]:
        v = np.array(row[k]["values"])
        dv = METRICS[k](d)
        typ[k] = dict(doc=dv, seeds_mean=float(v.mean()), seeds_sd=float(v.std(ddof=1)),
                      z=float((dv - v.mean()) / v.std(ddof=1)), rank=int((v < dv).sum()), of=len(v))
    summary["doc_typicality"] = typ
    print("\ndocument's trained model (artifact) vs 24k replicates on the common test set:")
    for k, t in typ.items():
        print(f"   {k:22s} doc {t['doc']:.6g}  replicates {t['seeds_mean']:.6g} +- {t['seeds_sd']:.3g}  "
              f"z={t['z']:+.2f}  rank {t['rank']}/{t['of']}")
if 24000 in runs:
    rs = runs[24000]
    # per-mechanism breakdown of the gated student's excess (mean +- sd over the 24k replicates)
    pm = {}
    print("\nper-mechanism gated-student excess over Bayes at n=24k (mean +- sd over replicates; paired test):")
    for k, nm in enumerate(c.NAMES):
        ex_ = np.array([r["per_mechanism"][nm]["gated_minus_bayes"][0] for r in rs])
        ap_ = np.array([r["per_mechanism"][nm]["approx"][0] for r in rs])
        kl_ = np.array([r["per_mechanism"][nm]["gate_KL"][0] for r in rs])
        ee_ = np.array([r["expert_oracle_routing_excess_per_mech"][k] for r in rs])
        pm[nm] = dict(excess=[float(ex_.mean()), float(ex_.std(ddof=1))],
                      approx=[float(ap_.mean()), float(ap_.std(ddof=1))],
                      gate_KL=[float(kl_.mean()), float(kl_.std(ddof=1))],
                      expert_k_excess_exact=[float(ee_.mean()), float(ee_.std(ddof=1))])
        print(f"   {nm:15s} excess {ex_.mean():.5f}+-{ex_.std(ddof=1):.5f}  approx {ap_.mean():.5f}+-{ap_.std(ddof=1):.5f}"
              f"  KL {kl_.mean():.4f}  expert_k exact excess (Z=k) {ee_.mean():.5f}+-{ee_.std(ddof=1):.5f}")
    summary["per_mechanism_24k"] = pm
    wsq = np.array([r["white_student_mean_sq"][0] for r in rs])
    wmz = np.array([r["white_student_minus_zero"][0] for r in rs])
    wl = np.array([r["white_linear_mean_sq"][0] for r in rs])
    summary["white_hallucination_students_24k"] = dict(
        student_mean_sq=[float(wsq.mean()), float(wsq.std(ddof=1))],
        student_minus_zero_mse=[float(wmz.mean()), float(wmz.std(ddof=1))],
        trained_linear_mean_sq=[float(wl.mean()), float(wl.std(ddof=1))])
    print(f"white trajectories (common test subset): student E||g||^2/M {wsq.mean():.5f}+-{wsq.std(ddof=1):.5f}; "
          f"MSE(g)-MSE(0) {wmz.mean():.5f}+-{wmz.std(ddof=1):.5f}; trained linear E||.||^2/M {wl.mean():.5f}")
    # 7.1 formula vs paired test estimate, z-scores across replicates
    z = np.array([(r["linear_minus_formula_test"][0] - r["linear_penalty_7_1"]) / r["linear_minus_formula_test"][1]
                  for r in rs])
    summary["linear_7_1_test_z"] = dict(values=z.tolist(), mean=float(z.mean()), sd=float(z.std(ddof=1)),
                                        max_abs=float(np.abs(z).max()))
    print(f"7.1 penalty vs paired test estimate: z-scores mean {z.mean():+.2f}, sd {z.std(ddof=1):.2f}, "
          f"max|z| {np.abs(z).max():.2f} (n={len(z)}; common test set => z's are correlated)")
    # identity residual (excess - approx): should be mean-zero noise
    ir = np.array([r["identity_residual"][0] / r["identity_residual"][1] for r in rs])
    print(f"excess-minus-approx identity residual z: mean {ir.mean():+.2f}, sd {ir.std(ddof=1):.2f}")
if "doc_retrain_n24000" in ev and "doc_artifact" in ev:
    a, b = ev["doc_retrain_n24000"], ev["doc_artifact"]
    summary["doc_retrain_vs_artifact"] = dict(
        approx=[a["approx_term"][0], b["approx_term"][0]],
        iterations=[a["optimizer"]["iterations"], b["optimizer"]["iterations"]],
        linear_penalty=[a["linear_penalty_7_1"], b["linear_penalty_7_1"]])
    print("doc seed re-trained here (2 BLAS threads) vs artifact:", summary["doc_retrain_vs_artifact"])
(c.RESULTS / "summary.json").write_text(json.dumps(summary, indent=1))
print("wrote results/summary.json")
