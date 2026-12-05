"""Adversarial check, part S: static / exact / analytic re-derivations (no new Monte Carlo
except the document's own deterministic 20k test stream). Prints every number cited.

S1  Appendix C1 vs original/closed_form_pipeline.py (own extraction + difflib)          [code_stats-01]
S2  Section-10 table/inline numbers vs C3 JSON (own string-formatting comparison)       [code_stats-01]
S3  Exact-solution sparsity: zeros of A_k and of the exact gate under reference choices [code_stats-20]
S4  White-only control: mean assertion input-independent; variance assertion catches
    'S_k without future noise' (non-vacuous)                                           [code_stats-07]
S5  Gradient check: missing-regulariser error computed analytically from rng(91)        [code_stats-11]
S6  KL(N(0,C_white) || N(0,C_k)) closed form                                            [code_stats-19]
S7  Sandwich constant for the 7.1 penalty by EXACT Isserlis moments (no MC)              [code_stats-14]
S8  Reload: predict_from_saved on all 20k document test histories vs main()'s path      [code_stats-09]
S9  Posterior: independent Cholesky log-posterior vs bank-precision code, all 20k rows   [code_stats-04/08]
S10 Paired SEs on the document's 20k test set (recomputed with own code)                [code_stats-10]
"""
import difflib
import json
import re

import numpy as np
from scipy.special import logsumexp

import ccommon as cc

cfp = cc.cfp
out = {"env": cc.env()}
DOC = (cc.REPO / "docs" / "Forecastability_Full_Derivation_and_AI_Review_ZH.md").read_text(encoding="utf-8")
SRC = (cc.REPO / "original" / "closed_form_pipeline.py").read_text(encoding="utf-8")
REP = json.loads((cc.REPO / "original" / "reported_results_C3.json").read_text())

# ---------------------------------------------------------------- S1
i0 = DOC.index("### C1.")
start = DOC.index("```python\n", i0) + len("```python\n")
end = DOC.index("\n```\n", start)
c1 = DOC[start:end + 1]
diff = list(difflib.unified_diff(c1.splitlines(keepends=True), SRC.splitlines(keepends=True), n=0))
out["S1"] = dict(c1_equals_file=c1 == SRC, c1_rstrip_equals_file_rstrip=c1.rstrip() == SRC.rstrip(),
                 len_c1=len(c1), len_file=len(SRC), n_diff_lines=len(diff),
                 file_tail=repr(SRC[-12:]), c1_tail=repr(c1[-12:]))
print("S1", out["S1"])

# ---------------------------------------------------------------- S2
sec = DOC[DOC.index("### 10. 结果"):DOC.index("### 11.")]
tm, ex = REP["test_metrics"], REP["exact_or_reference"]
rowmap = {"忽略历史": ("zero_mean_baseline", "zero_mean_risk"),
          "已知先验的最优线性": ("analytic_best_linear", "best_linear_risk"),
          "合成数据训练的线性": ("trained_linear", "trained_linear_risk_conditional_on_fitted_weights"),
          "Bayes 混合预测公式": ("analytic_Bayes_mixture", None),
          "合成数据训练的门控": ("trained_quadratic_gate_linear_experts", None),
          "额外获得机制 ID": ("oracle_with_component_ID", "known_component_oracle_risk")}
checks = []


def same(doc_s, val):
    dec = len(doc_s.split(".")[1]) if "." in doc_s and "e" not in doc_s else None
    if dec is None:
        return f"{val:.2e}" == doc_s, f"{val:.2e}"
    return f"{val:.{dec}f}" == doc_s, f"{val:.{dec}f}"


for line in sec.splitlines():
    if not line.startswith("|") or "---" in line:
        continue
    for key, (mk, ek) in rowmap.items():
        if key in line:
            nums = re.findall(r"\d+\.\d+", line)
            vals = ([ex[ek]] if ek else []) + [tm[mk]["mse"], tm[mk]["standard_error"]]
            assert len(nums) == len(vals), (line, nums)
            for s, v in zip(nums, vals):
                ok, f = same(s, v)
                checks.append(dict(where=key, doc=s, json_formatted=f, ok=ok))
inline = {"0.609905": ex["Bayes_risk_history_integral_estimate"],
          "0.002452": ex["Bayes_risk_history_integral_standard_error"],
          "0.774608281": ex["trained_linear_risk_conditional_on_fitted_weights"],
          "0.000687962": ex["trained_linear_finite_sample_excess_risk"],
          "26.1809": 100 * ex["trained_linear_certified_relative_gain"],
          "0.004081": REP["risk_gap_checks"]["trained_quadratic_gate_linear_experts"]["approximation_MSE"],
          "0.168768": REP["risk_gap_checks"]["trained_linear"]["approximation_MSE"],
          "5.55e-15": REP["posterior_formula_max_error"]}
for s, v in inline.items():
    assert s in sec, s
    ok, f = same(s, v)
    checks.append(dict(where="inline", doc=s, json_formatted=f, ok=ok))
checks.append(dict(where="inline", doc="624", json_formatted=str(REP["gate_optimizer"]["iterations"]),
                   ok="624" in sec and REP["gate_optimizer"]["iterations"] == 624))
out["S2"] = dict(n_numbers=len(checks), n_ok=sum(c["ok"] for c in checks),
                 mismatches=[c for c in checks if not c["ok"]],
                 persistence_in_json=tm["persistence_baseline"]["mse"],
                 persistence_in_table=("persistence" in sec.lower()) or ("1.689" in sec))
print("S2 numbers:", out["S2"]["n_numbers"], "string-identical after rounding:", out["S2"]["n_ok"],
      "mismatches:", out["S2"]["mismatches"], "| persistence 1.6895 in table:", out["S2"]["persistence_in_table"])

# ---------------------------------------------------------------- S3
idx = np.triu_indices(cc.L)
W = cfp.exact_gate_coefficients(cc.BANK, cc.PI, cc.L, idx)  # (153, 7)
tol = 1e-12


def nnz(M):
    return int(np.sum(np.abs(M) > tol * max(1.0, np.abs(M).max())))


A_nz = [int(np.sum(np.abs(it["A"]) > 1e-12)) for it in cc.BANK]
reps = {"raw (as exact_gate_coefficients)": W,
        "white column as reference": W - W[:, [0]],
        "class-centred (min-norm)": W - W.mean(axis=1, keepdims=True)}
best = None
for r in range(cc.K):
    n_ = nnz(W - W[:, [r]])
    best = (n_, cc.NAMES[r]) if best is None or n_ < best[0] else best
P_per = cc.BANK[3]["precision"]
lags = np.abs(np.subtract.outer(np.arange(cc.L), np.arange(cc.L)))
zero_lag_mask = np.isin(lags, [2, 6, 10, 14]) & (np.triu(np.ones((cc.L, cc.L)), 1) > 0)
out["S3"] = dict(expert_slope_nonzeros_per_mechanism=dict(zip(cc.NAMES, A_nz)),
                 expert_slope_nonzeros_total=int(sum(A_nz)),
                 A_white_max_abs=float(np.abs(cc.BANK[0]["A"]).max()),
                 gate_nonzeros={k: nnz(v) for k, v in reps.items()},
                 gate_min_nonzeros_over_reference_class=dict(count=best[0], reference=best[1]),
                 gate_linear_rows_max_abs=float(np.abs(W[1:1 + cc.L]).max()),
                 periodic_precision_at_lags_2_6_10_14_max_abs=float(np.abs(P_per[zero_lag_mask]).max()),
                 periodic_precision_n_such_pairs=int(zero_lag_mask.sum()),
                 periodic_precision_other_offdiag_min_abs=float(np.abs(P_per[(~zero_lag_mask)
                                                                       & (np.triu(np.ones((16, 16)), 1) > 0)]).min()))
out["S3"]["verifier_claim_nonzero_total"] = 1718
out["S3"]["exact_solution_nonzero_total_white_reference"] = out["S3"]["gate_nonzeros"]["white column as reference"] + int(sum(A_nz))
print("S3", json.dumps(out["S3"], indent=1))

# ---------------------------------------------------------------- S4
white = cc.BANK[0]
X_adv = np.vstack([np.linspace(-50, 50, 16), 7 * np.ones(16), np.sin(np.arange(16)) * 30])
m_adv, v_adv, _, _ = cfp.bayes_prediction(X_adv, [white], np.array([1.0]))
# Mutation 'S without future measurement noise' applied to the white bank only
mut = dict(white)
mut["S"] = white["S"] - 0.1 * np.eye(cc.H)
_, v_mut, _, _ = cfp.bayes_prediction(X_adv, [mut], np.array([1.0]))
mut2 = dict(white)  # model-side noise variance 0.12 (bank built with noise=0.12)
mut2 = cfp.pattern_bank(cc.L, cc.H, noise=0.12)[0]
_, v_mut2, _, _ = cfp.bayes_prediction(X_adv, [mut2], np.array([1.0]))
out["S4"] = dict(B_white_nonzeros=int(np.count_nonzero(white["covariance"][cc.L:, :cc.L])),
                 mean_on_adversarial_inputs_max_abs=float(np.abs(m_adv).max()),
                 variance_assertion_passes_correct=bool(np.max(np.abs(v_adv - (1.1 + 1e-10))) < 1e-12),
                 variance_assertion_passes_S_without_noise=bool(np.max(np.abs(v_mut - (1.1 + 1e-10))) < 1e-12),
                 variance_assertion_passes_model_noise_0p12=bool(np.max(np.abs(v_mut2 - (1.1 + 1e-10))) < 1e-12))
print("S4", out["S4"])

# ---------------------------------------------------------------- S5
F_, Kc = 153, 7
rng = np.random.default_rng(91)
point = rng.normal(scale=0.005, size=F_ * Kc)
direction = rng.normal(size=point.shape)
direction /= np.linalg.norm(direction)
Wp, Dp = point.reshape(F_, Kc), direction.reshape(F_, Kc)
reg_dd = 1e-5 * float(np.sum(Wp[1:] * Dp[1:]))
bias_dd = 1e-5 * float(np.sum(Wp[0] * Dp[0]))
out["S5"] = dict(missing_regulariser_directional_error=abs(reg_dd),
                 bias_row_penalty_mismatch_directional_error=abs(bias_dd),
                 threshold=1e-7,
                 verifier_reported=dict(G1=7.19e-08, G2=6.41e-10))
print("S5", out["S5"])

# ---------------------------------------------------------------- S6
Cw = white["C"]
kl = {}
for it in cc.BANK:
    Ck = it["C"]
    s, ld_k = np.linalg.slogdet(Ck)
    s2, ld_w = np.linalg.slogdet(Cw)
    kl[it["name"]] = 0.5 * (np.trace(np.linalg.solve(Ck, Cw)) - cc.L + ld_k - ld_w)
out["S6"] = {k: float(v) for k, v in kl.items()}
print("S6 KL(white||k) nats:", {k: round(v, 3) for k, v in kl.items()})

# ---------------------------------------------------------------- S7
A = cc.MOM["A"]
Cbar = cc.MOM["C"]
G = np.hstack([-A, np.eye(cc.H)])          # e = G u, u = (x, y)
Pm = np.hstack([np.eye(cc.L), np.zeros((cc.L, cc.H))])
Ee2 = np.zeros(cc.H)
Exxe2 = np.zeros((cc.H, cc.L, cc.L))
for p, it in zip(cc.PI, cc.BANK):
    S = it["covariance"]
    Ek = G @ S @ G.T
    Fk = Pm @ S @ G.T                         # Cov(x, e)
    Ck = it["C"]
    for h in range(cc.H):
        Ee2[h] += p * Ek[h, h]
        Exxe2[h] += p * (Ck * Ek[h, h] + 2 * np.outer(Fk[:, h], Fk[:, h]))
Cinv = np.linalg.inv(Cbar)
sand = float(np.mean([Ee2[h] + np.trace(Cinv @ Exxe2[h]) for h in range(cc.H)]))
# moments used in the identity: E[z e_h] must be 0
Exe = sum(p * (Pm @ it["covariance"] @ G.T) for p, it in zip(cc.PI, cc.BANK))
out["S7"] = dict(sandwich_constant_exact=sand, homoscedastic_constant=(cc.L + 1) * cc.MOM["Rlin"],
                 max_abs_E_x_e=float(np.abs(Exe).max()), R0=cc.MOM["R0"], Rlin=cc.MOM["Rlin"],
                 Roracle=cc.MOM["Roracle"], verifier_MC_constant=16.253)
print("S7", out["S7"])

# ---------------------------------------------------------------- S8 / S9 / S10 (document's own 20k test stream)
s_train, s_test, s_ctrl = np.random.SeedSequence(cc.DOC_SEED).spawn(3)
test, tl = cfp.sample(cc.BANK, cc.PI, 20000, np.random.default_rng(s_test))
Xt, Yt = test[:, :cc.L], test[:, cc.L:]
art = cc.doc_artifact()
feats, _ = cfp.quadratic_features(Xt)
lg = feats @ art["gate"]
qw = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
aug = np.column_stack((np.ones(len(Xt)), Xt))
g_main = np.einsum("nk,nkh->nh", qw, np.einsum("ni,kih->nkh", aug, art["experts"]))
g_reload = cfp.predict_from_saved(cc.REPO / "original" / "artifacts" / "trained_model.npz", Xt, "gated")
lin_reload = cfp.predict_from_saved(cc.REPO / "original" / "artifacts" / "trained_model.npz", Xt, "linear")
out["S8"] = dict(gated_reload_max_abs_diff_20k=float(np.abs(g_reload - g_main).max()),
                 linear_reload_max_abs_diff_20k=float(np.abs(lin_reload - aug @ art["linear"]).max()),
                 gated_mse_matches_json=abs(np.mean((Yt - g_main) ** 2) - tm["trained_quadratic_gate_linear_experts"]["mse"]) < 1e-12)
print("S8", out["S8"])

lw_ind = cc.log_posterior(Xt)
w_code = cfp.posterior(Xt, cc.BANK, cc.PI)
with np.errstate(divide="ignore"):
    lw_code = np.log(w_code)
fin = np.isfinite(lw_code)
lgx = feats @ cfp.exact_gate_coefficients(cc.BANK, cc.PI, cc.L, idx)
lw_gate = lgx - logsumexp(lgx, axis=1, keepdims=True)
out["S9"] = dict(max_abs_w_indep_vs_code=float(np.abs(np.exp(lw_ind) - w_code).max()),
                 max_abs_logw_indep_vs_gate_all20k=float(np.abs(lw_ind - lw_gate).max()),
                 max_abs_logw_indep_vs_code_finite=float(np.abs(lw_ind - lw_code)[fin].max()),
                 frac_rows_with_underflow_w_eq_0=float(np.mean((w_code == 0).any(axis=1))),
                 frac_rows_min_w_below_1e12=float(np.mean(w_code.min(axis=1) < 1e-12)),
                 min_log_w=float(lw_ind.min()))
print("S9", out["S9"])

mean, var, w, tex = cfp.bayes_prediction(Xt, cc.BANK, cc.PI)
lossf = {"bayes": np.mean((Yt - mean) ** 2, axis=1), "gated": np.mean((Yt - g_main) ** 2, axis=1),
         "oracle": np.mean((Yt - tex[np.arange(20000), tl]) ** 2, axis=1),
         "lin_formula": np.mean((Yt - Xt @ A.T) ** 2, axis=1),
         "lin_trained": np.mean((Yt - aug @ art["linear"]) ** 2, axis=1)}
pairs = {}
for a, b in [("gated", "bayes"), ("bayes", "oracle"), ("lin_trained", "lin_formula")]:
    pairs[f"{a}-{b}"] = cc.mean_se(lossf[a] - lossf[b])
ci = {k: (cc.mean_se(v)[0] - 1.96 * cc.mean_se(v)[1], cc.mean_se(v)[0] + 1.96 * cc.mean_se(v)[1])
      for k, v in lossf.items()}
out["S10"] = dict(paired=pairs, marginal_95ci=ci,
                  bars_overlap_gated_bayes=bool(ci["gated"][0] < ci["bayes"][1]))
print("S10", json.dumps(out["S10"], indent=1))
cc.dump("check_static.json", out)
print("wrote", cc.RESULTS / "check_static.json")
