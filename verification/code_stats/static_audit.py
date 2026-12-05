"""Static-audit companion checks for original/closed_form_pipeline.py.

Everything here is deterministic (document seed 20261204 or fixed seeds) and
re-runnable. Prints every number cited in the report section "Static audit".
  S1  Appendix C1 code == original/closed_form_pipeline.py; C3 JSON == reported JSON
  S2  Section-10 table and inline numbers vs the JSON (rounding-aware)
  S3  Parameter counts of section 8.2/8.3
  S4  "reload max difference = 0" claim (not produced by the code) checked on artifacts
  S5  Paired SEs on the document's own 20k test set (the table only gives marginal SEs)
  S6  Posterior: independent check vs scipy multivariate_normal on 5000 rows;
      quadratic-gate identity on all 20k rows in log space
  S7  White-only negative control is vacuous: B_white == 0 exactly, so the control
      mean is 0 for ANY input and ANY posterior code
  S8  RNG streams: SeedSequence.spawn keys / pairwise independence sanity
"""
import json
import re

import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

import common as c

cfp = c.cfp
DOC = c.REPO / "docs" / "Forecastability_Full_Derivation_and_AI_Review_ZH.md"
REP = json.loads((c.REPO / "original" / "reported_results_C3.json").read_text())
ART = c.REPO / "original" / "artifacts"
out = {}

# ---------------- S1 ----------------
doc = DOC.read_text(encoding="utf-8")
code = re.search(r"### C1\. Python 源码\n\n```python\n(.*?)```", doc, re.S).group(1)
orig = (c.REPO / "original" / "closed_form_pipeline.py").read_text(encoding="utf-8")
c3 = json.loads(re.search(r"### C3\. 本次运行记录\n\n```json\n(.*?)\n```", doc, re.S).group(1))
out["S1"] = dict(code_identical_modulo_trailing_whitespace=code.rstrip() == orig.rstrip(),
                 code_identical_bytewise=code == orig,
                 c3_json_identical=c3 == REP)
print("S1", out["S1"])

# ---------------- S2 ----------------
sec10 = doc[doc.index("### 10. 结果"):doc.index("### 11.")]
rows = [r for r in sec10.splitlines() if r.startswith("| ") and "---" not in r][1:]
tm, ex = REP["test_metrics"], REP["exact_or_reference"]
keys = [("zero_mean_baseline", "zero_mean_risk"), ("analytic_best_linear", "best_linear_risk"),
        ("trained_linear", "trained_linear_risk_conditional_on_fitted_weights"),
        ("analytic_Bayes_mixture", None), ("trained_quadratic_gate_linear_experts", None),
        ("oracle_with_component_ID", "known_component_oracle_risk")]
table_check = []
for row, (mk, ek) in zip(rows, keys):
    cells = [x.strip() for x in row.strip("|").split("|")]
    vals = cells[1:]
    pairs = [(vals[1], tm[mk]["mse"]), (vals[2], tm[mk]["standard_error"])]
    if ek is not None:
        pairs.insert(0, (vals[0], ex[ek]))
    for s, v in pairs:
        ok = abs(float(s) - v) <= 0.5 * 10 ** (-len(s.split(".")[1])) + 1e-15
        table_check.append(dict(row=cells[0], doc=s, json=v, rounds_correctly=ok))
inline = [("0.609905", ex["Bayes_risk_history_integral_estimate"]),
          ("0.002452", ex["Bayes_risk_history_integral_standard_error"]),
          ("0.774608281", ex["trained_linear_risk_conditional_on_fitted_weights"]),
          ("0.000687962", ex["trained_linear_finite_sample_excess_risk"]),
          ("0.261809", ex["trained_linear_certified_relative_gain"]),
          ("0.004081", REP["risk_gap_checks"]["trained_quadratic_gate_linear_experts"]["approximation_MSE"]),
          ("0.168768", REP["risk_gap_checks"]["trained_linear"]["approximation_MSE"]),
          ("5.55e-15", REP["posterior_formula_max_error"])]
for s, v in inline:
    if "e" in s:
        ok = abs(float(s) - v) / v < 5e-3
    else:
        ok = abs(float(s) - v) <= 0.5 * 10 ** (-len(s.split(".")[1])) + 1e-15
    table_check.append(dict(row="inline", doc=s, json=v, rounds_correctly=ok))
table_check.append(dict(row="inline", doc="624", json=REP["gate_optimizer"]["iterations"],
                        rounds_correctly=REP["gate_optimizer"]["iterations"] == 624))
out["S2"] = dict(all_match=all(t["rounds_correctly"] for t in table_check), n_numbers=len(table_check),
                 mismatches=[t for t in table_check if not t["rounds_correctly"]])
print("S2 table/inline numbers vs JSON:", out["S2"]["all_match"], "n =", len(table_check),
      "mismatches:", out["S2"]["mismatches"])
print("S2 sec10 states 'reload max diff = 0':", "重新加载后的预测" in sec10,
      "; JSON has a reload field:", any("reload" in k for k in REP))

# ---------------- S3 ----------------
F = 1 + 16 + 16 * 17 // 2
out["S3"] = dict(features=F, gate=F * 7, experts=7 * 17 * 8, total=F * 7 + 7 * 17 * 8, linear=17 * 8,
                 gate_identifiable=(7 - 1) * F,
                 exact_solution_nonzero_gate=(7 - 1) * (1 + 136), exact_solution_nonzero_experts=7 * 16 * 8)
print("S3 parameter counts:", out["S3"])

# ---------------- S4 ----------------
with np.load(ART / "forecast_examples.npz") as z:
    traj, saved_trained = z["trajectories"], z["trained"]
re_pred = cfp.predict_from_saved(ART / "trained_model.npz", traj[:, :c.L], "gated")
out["S4"] = dict(max_abs_diff=float(np.max(np.abs(re_pred - saved_trained))),
                 predict_from_saved_called_in_main="predict_from_saved(" in orig.split("def main")[1])
print("S4 reload check on the 7 saved examples: max|diff| =", out["S4"]["max_abs_diff"],
      "; predict_from_saved called inside main():", out["S4"]["predict_from_saved_called_in_main"])

# ---------------- S5 ----------------
bank, pi = c.BANK, c.PI
s_train, s_test, s_ctrl = np.random.SeedSequence(c.DOC_SEED).spawn(3)
test, tl = cfp.sample(bank, pi, 20000, np.random.default_rng(s_test))
Xt, Yt = test[:, :16], test[:, 16:]
with np.load(ART / "trained_model.npz") as z:
    gate, experts, lin = z["gate"], z["experts"], z["linear"]
mean, var, w, tex = cfp.bayes_prediction(Xt, bank, pi)
feat, _ = cfp.quadratic_features(Xt)
lg = feat @ gate
q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
aug = np.column_stack((np.ones(len(Xt)), Xt))
g = np.einsum("nk,nkh->nh", q, np.einsum("ni,kih->nkh", aug, experts))
mom = c.mixture_moments()
preds = dict(bayes=mean, gated=g, oracle=tex[np.arange(20000), tl], lin_formula=Xt @ mom["A"].T,
             lin_trained=aug @ lin)
loss = {k: np.mean((Yt - v) ** 2, axis=1) for k, v in preds.items()}
assert abs(loss["gated"].mean() - tm["trained_quadratic_gate_linear_experts"]["mse"]) < 1e-12
assert abs(loss["bayes"].mean() - tm["analytic_Bayes_mixture"]["mse"]) < 1e-12
pairs = [("gated", "bayes"), ("bayes", "oracle"), ("lin_formula", "bayes"), ("lin_trained", "lin_formula")]
out["S5"] = {}
for a, b in pairs:
    m_, se_ = c.paired(loss[a], loss[b])
    out["S5"][f"{a}-{b}"] = dict(mean=m_, paired_se=se_,
                                 marginal_se_a=c.mean_se(loss[a])[1], marginal_se_b=c.mean_se(loss[b])[1])
    print(f"S5 doc test set (20k): MSE[{a}]-MSE[{b}] = {m_:.6f} +- {se_:.6f} (paired SE); "
          f"marginal SEs {out['S5'][f'{a}-{b}']['marginal_se_a']:.6f}, {out['S5'][f'{a}-{b}']['marginal_se_b']:.6f}")
pen = c.linear_excess_formula(lin, mom)
d = out["S5"]["lin_trained-lin_formula"]
print(f"S5 section-7.1 penalty (exact, conditional on fitted weights) = {pen:.9f}; paired test estimate "
      f"{d['mean']:.6f} +- {d['paired_se']:.6f}; z = {(d['mean'] - pen) / d['paired_se']:.2f}")
# exact identity check of 7.1 (pure algebra on the population moments, no sampling)
th = lin
Ahat, bhat = th[1:].T, th[0]
direct = (np.trace(mom["D"]) - 2 * np.trace(Ahat @ mom["B"].T) + np.trace(Ahat @ mom["C"] @ Ahat.T)
          + bhat @ bhat) / 8
print(f"S5 7.1 identity, direct population risk of fitted affine map = {direct:.12f}; "
      f"R_lin + penalty = {mom['Rlin'] + pen:.12f}; diff = {direct - mom['Rlin'] - pen:.2e}")
out["S5"]["penalty_formula"] = pen
out["S5"]["direct_risk_minus_formula"] = float(direct - mom["Rlin"] - pen)
approx = np.mean((g - mean) ** 2, axis=1)
print("S5 gated approximation term on doc test set:", c.mean_se(approx))

# ---------------- S6 ----------------
idx = np.arange(5000)
ll = np.stack([multivariate_normal(mean=np.zeros(16), cov=it["covariance"][:16, :16]).logpdf(Xt[idx])
               for it in bank], axis=1) + np.log(pi)
w_scipy = np.exp(ll - logsumexp(ll, axis=1, keepdims=True))
logw_scipy = ll - logsumexp(ll, axis=1, keepdims=True)
w_code = cfp.posterior(Xt[idx], bank, pi)
exactW = cfp.exact_gate_coefficients(bank, pi, 16, np.triu_indices(16))
lg_exact = feat @ exactW
logw_gate = lg_exact - logsumexp(lg_exact, axis=1, keepdims=True)
logw_code = c.true_log_posterior(Xt)
out["S6"] = dict(max_abs_w_code_vs_scipy=float(np.max(np.abs(w_code - w_scipy))),
                 max_abs_logw_code_vs_scipy=float(np.max(np.abs(c.true_log_posterior(Xt[idx]) - logw_scipy))),
                 max_abs_w_gate_vs_posterior_all20k=float(np.max(np.abs(np.exp(logw_gate) - cfp.posterior(Xt, bank, pi)))),
                 max_abs_logw_gate_vs_code_all20k=float(np.max(np.abs(logw_gate - logw_code))),
                 frac_rows_min_weight_below_1e12=float(np.mean(w.min(axis=1) < 1e-12)))
print("S6", out["S6"])

# ---------------- S7 ----------------
white = bank[0]
Bw = white["covariance"][16:, :16]
periodic_hist = bank[3]["chol"] @ np.random.default_rng(5).normal(size=24)
X_adv = np.vstack([periodic_hist[:16], 10 * np.ones(16), np.linspace(-50, 50, 16)])
m_adv, v_adv, _, _ = cfp.bayes_prediction(X_adv, [white], np.array([1.0]))
out["S7"] = dict(B_white_max_abs=float(np.abs(Bw).max()), A_white_max_abs=float(np.abs(white["A"]).max()),
                 control_mean_on_non_white_inputs=float(np.abs(m_adv).max()),
                 control_var_minus_1p1=float(np.abs(v_adv - (1.1 + 1e-10)).max()))
print("S7 white-only control: max|B_white| =", out["S7"]["B_white_max_abs"], "max|A_white| =",
      out["S7"]["A_white_max_abs"], "; control mean on periodic/constant/ramp inputs =",
      out["S7"]["control_mean_on_non_white_inputs"])

# ---------------- S8 ----------------
kids = np.random.SeedSequence(c.DOC_SEED).spawn(3)
draws = [np.random.default_rng(k).normal(size=200000) for k in kids]
corr = np.corrcoef(draws)
out["S8"] = dict(spawn_keys=[list(k.spawn_key) for k in kids],
                 entropy_same=len({k.entropy for k in kids}) == 1,
                 max_abs_offdiag_corr_200k=float(np.max(np.abs(corr - np.eye(3)))),
                 identical_first_state=any(np.array_equal(kids[i].generate_state(4), kids[j].generate_state(4))
                                           for i in range(3) for j in range(i + 1, 3)))
print("S8", out["S8"], "(|corr| ~ 1/sqrt(2e5) = 0.0022 expected under independence)")

(c.RESULTS / "static_audit.json").write_text(json.dumps(out, indent=2))
print("wrote", c.RESULTS / "static_audit.json")
