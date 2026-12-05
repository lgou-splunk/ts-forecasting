"""Collect the verifier's key numbers from the individual result files into v_summary.json
(machine-generated index of evidence; every number traces to the listed source file)."""
import json

VD = "/home/user/ts-forecasting/rsi/round_01/realdata/verify"
L = lambda f: json.load(open(f"{VD}/{f}"))
mre, rep, st, th = L("v_mre_results.json"), L("v_reproduce_results.json"), L("v_stats_results.json"), L("v_theory_results.json")
cov, d2, syn, ex = L("v_coverage_fix_results.json"), L("v_diag2_results.json"), L("v_synth_checks_results.json"), L("v_stats_extra_results.json")
lr6, lr4 = L("v_learned_results_r6.json"), L("v_learned_results_r4.json")
P = st["paired_test_mse"]
pick = lambda k: {x: P[k][x] for x in ("est", "se_6d", "t_6d", "t_12d", "t_NW7", "t_NW14", "mbb12_ci95")}
S = {
    "data_and_protocol": {
        "sha256_match_pinned": True,
        "window_counts_test": {ds: rep["datasets"][ds]["test_n_tau"] for ds in rep["datasets"]},
        "const_history_frac_test": {ds: round(rep["datasets"][ds]["test_const_history_frac"], 4) for ds in rep["datasets"]},
        "max_abs_diff_per_time_losses_vs_implementer": st["max_abs_diff_verifier_vs_implementer_per_time_test_losses"],
        "source": "v_reproduce.py, v_stats.py"},
    "MRE_is_not_posterior_mean": {k: {x: mre[k][x] for x in ("n", "nMSE_posterior_mean", "nMSE_MRE_wQinv",
                                                             "paired_diff_MRE_minus_PM", "paired_se", "paired_t",
                                                             "exponent_scan_first100k")}
                                  for k in mre if k.startswith("seed")} | {"source": "v_mre.py"},
    "falsification_with_true_MRE": {k: pick(k) for k in ("d_ols_noint - f", "d_ols_noint - f_star_MRE",
                                                          "d_ols_noint - g_star_MRE", "d_ols_noint - hB_star_MRE",
                                                          "f_star_MRE - f", "hB_star_MRE - hB")},
    "rsi_steps": {k: pick(k) for k in ("g - f", "hB_theirpi - g", "h0 - f", "i_iK4series - hB_theirpi",
                                       "i_iK4series - d3_ols_series", "i_iK4series - d_ols_int",
                                       "i_iK1series - d3_ols_series", "f - e_revin", "e2_student - e_revin")},
    "mlp_baselines": {k: pick(k) for k in P if ("mlp_s" in k or "mlpser" in k or "d2_mlp" in k) and k.startswith(("i_", "irefit"))}
                     | {"val_pooled": {k: v for k, v in ex.items() if k.startswith("val_pooled")},
                        "mae": {k: {x: v[x] for x in ("est", "t_6d", "t_12d")} for k, v in ex.items() if k.startswith("MAE")}},
    "learned_refit": {k: pick(k) for k in P if k.startswith("irefit")}
                     | {"collapsed_mass_r6": {k: v["collapsed_mass"] for k, v in lr6.items() if k.endswith("K4") and v["collapsed_mass"] > 0.05},
                        "meanloglik_ridge_dependence": {k: [lr6[k]["meanloglik"], lr4[k]["meanloglik"]] for k in lr6
                                                        if k.endswith("K4") and abs(lr6[k]["meanloglik"] - lr4[k]["meanloglik"]) > 0.5}},
    "coverage80_tie_bug": cov["pooled_equal_weight"],
    "calibration_inprior": th["T2_calibration"],
    "quadrature_t_predictive_max_abs_err": max(d["absdiff"] for d in th["T1_quadrature_vs_closed_form_logpdf"]),
    "shape_ll_reference_oof": th["T3_shape_ll_reference"],
    "two_sided_new_seed": th["T4_two_sided"],
    "heldout_shape_ll_and_student": {ds: {k: d2[ds][k] for k in ("train_shape_ll", "val_shape_ll", "test_shape_ll",
                                                                 "student_gap_revin_units_per_step", "e_cov80_all",
                                                                 "e_cov80_nondeg", "e2_minus_e_mse")} for ds in d2},
    "posterior_mass_nondeg": {ds: rep["datasets"][ds]["test_mean_post_mass_proto_uniform_nondeg"] for ds in rep["datasets"]},
    "synthetic_checks": syn,
    "logscore_paired": {k: {x: v[x] for x in ("est", "t_6d", "per_dataset")} for k, v in st["paired_test_logscore"].items()},
}
json.dump(S, open(f"{VD}/v_summary.json", "w"), indent=1, default=float)
print("wrote", f"{VD}/v_summary.json")
