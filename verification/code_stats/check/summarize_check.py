"""Collects the adversarial-check numbers (results/*.json) next to the verifier's claims, plus the
machine facts behind the user's question 'where does the computation run?'. Output: logs/summary.log.
No new computation except reading /proc and the JSON files written by the other check scripts."""
import glob
import json
import os
import platform

import ccommon as cc

R = {os.path.basename(p)[:-5]: json.loads(open(p).read()) for p in glob.glob(str(cc.RESULTS / "*.json"))}
st, ols, ref, stu = R["check_static"], R["check_ols_theory"], R["check_reference"], R["check_students"]
sec, conv, mlp = R["check_se_calibration"], R["check_convergence"], R["check_mlp_n24000"]


def line(fid, what, verifier, check):
    print(f"{fid:14s} | {what:58s} | verifier: {verifier:34s} | check: {check}")


print("=== Machine (user question: where do CPU/memory computations run?) ===")
cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
flags = next(l for l in open("/proc/cpuinfo") if l.startswith("flags"))
mem = next(l.split(":", 1)[1].strip() for l in open("/proc/meminfo") if l.startswith("MemTotal"))
gpu = any(os.path.exists(p) for p in ("/dev/nvidia0", "/dev/nvidiactl", "/proc/driver/nvidia"))
cmd = open("/proc/cmdline").read()
print(f"cpu={cpu}; logical CPUs={os.cpu_count()}; 'hypervisor' cpu flag={' hypervisor' in flags}; "
      f"kernel={platform.release()}; firecracker-init in kernel cmdline={'firecracker-init' in cmd}; "
      f"MemTotal={mem}; NVIDIA GPU device present={gpu}; loadavg now={os.getloadavg()}")
print("verifier scripts with network code (requests/urllib/http/socket):",
      [p for p in glob.glob(str(cc.VERIFIER / "*.py")) if any(s in open(p).read() for s in
                                                              ("import requests", "urllib", "http.client", "import socket"))])
print()
print("=== Verifier claim vs independent re-computation ===")
line("01", "C1 vs shipped file", "equal modulo 1 trailing newline",
     f"equal after rstrip={st['S1']['c1_rstrip_equals_file_rstrip']}, len {st['S1']['len_c1']} vs {st['S1']['len_file']}")
line("01", "sec-10 numbers vs JSON", "25/25", f"{st['S2']['n_ok']}/{st['S2']['n_numbers']}")
tr = open(cc.LOGS / "train.log").read()
line("01", "doc-stream retrain == artifact", "bit-for-bit, 624 it",
     tr.split("max|diff| vs artifact:")[1].strip().splitlines()[0] + "; it=624" * ("doc_retrain: " in tr and "it=624" in tr))
line("04", "posterior indep. (Cholesky) vs code, log-space, 20k", "1.0e-12 (gate), 2.8e-12 (scipy)",
     f"{st['S9']['max_abs_logw_indep_vs_gate_all20k']:.1e} (gate), {st['S9']['max_abs_logw_indep_vs_code_finite']:.1e} (code)")
line("04", "SE calibration SD/SE (gated, paired, Bayes-int)", "1.19, 0.99, 0.96 (40 sets)",
     f"{sec['gated_mse']['ratio']:.3f}, {sec['paired_gated_minus_bayes']['ratio']:.3f}, "
     f"{sec['bayes_history_integral']['ratio']:.3f} (120 sets, boot SE ~0.055)")
line("05", "P(detect) oracle-row=Bayes-mean bug (6 SE, doc SEs)", "passes (err/tol 0.50)",
     f"{ref['R2']['M1 oracle row = Bayes mean']['p_detect']:.3f}")
line("05", "P(detect) 7.1 penalty dropped / x20", "passes",
     f"{ref['R2']['M2 7.1 penalty dropped']['p_detect']:.1e} / {ref['R2']['M2b 7.1 penalty x20']['p_detect']:.1e}")
line("05", "P(detect) data noise 0.12 (oracle row)", "passes every assertion (doc seed)",
     f"{ref['R2']['M7 oracle row, data noise 0.12 (exact shift)']['p_detect']:.3f}")
line("07", "white control: variance assertion catches S w/o noise", "'equally trivial'",
     f"passes with bug? {st['S4']['variance_assertion_passes_S_without_noise']} (i.e. bug caught)")
line("09", "reload predict_from_saved max|diff| (all 20k rows)", "0.0 on 7 examples",
     f"{st['S8']['gated_reload_max_abs_diff_20k']} gated, {st['S8']['linear_reload_max_abs_diff_20k']} linear")
line("10", "paired gated-Bayes on doc 20k test", "0.003809 +- 0.000507",
     f"{st['S10']['paired']['gated-bayes'][0]:.6f} +- {st['S10']['paired']['gated-bayes'][1]:.6f}")
line("11", "missing-regulariser directional error", "7.2e-8 (< 1e-7)",
     f"{st['S5']['missing_regulariser_directional_error']:.3g} (analytic from rng(91))")
line("12", "prototype stop vs gmax~1e-8 continuation: d approx", "<= +7e-6",
     f"{conv['approx_continued_minus_prototype'][0]:+.1e} +- {conv['approx_continued_minus_prototype'][1]:.1e}"
     f" (independent rep0); from-zero restart diff {conv['approx_fromzero_minus_continued'][0]:.1e}")
cm = stu["compare_with_verifier"]
for k in ("gated_minus_bayes", "approx_term", "gate_KL", "expert_err_true_gate", "gate_err_true_experts",
          "hard_minus_bayes", "linear_penalty_7_1", "iterations"):
    line("13", f"24k replicate mean +- sd: {k}", f"{cm[k]['theirs_mean']:.5g} +- {cm[k]['theirs_sd']:.2g} (20)",
         f"{cm[k]['mine_mean']:.5g} +- {cm[k]['mine_sd']:.2g} (6 indep.), Welch z {cm[k]['welch_z']:+.2f}")
line("14", "sandwich constant c (penalty ~ c/n)", "16.25 (MC)", f"{st['S7']['sandwich_constant_exact']:.3f} (exact Isserlis)")
for n in ("3000", "6000", "12000", "24000", "48000", "96000"):
    o = ols[n]
    line("14/15", f"n={n}: penalty/(c/n); expert excess/theory (200 reps)",
         f"{ols['verifier_replicates_vs_theory'][n]['linear_ratio_exact_c']:.3f}; "
         f"{ols['verifier_replicates_vs_theory'][n]['expert_ratio']:.3f} ({ols['verifier_replicates_vs_theory'][n]['reps']} reps)",
         f"{o['linear_penalty']['ratio']:.4f} (z {o['linear_penalty']['z']:+.1f}); "
         f"{o['expert_excess']['ratio']:.4f} (z {o['expert_excess']['z']:+.1f})")
r1 = ref["R1"]
line("16", "MAP - Bayes; Bayes - oracle; MAP accuracy", "0.00771; 0.02090; 0.862",
     f"{r1['map_minus_bayes'][0]:.5f}; {r1['bayes_minus_oracle'][0]:.5f}; {r1['map_accuracy']:.3f}")
line("17", "id-cost share RBF+locper+AR+; ARpos->RBF", "66%; 18.4%",
     f"{100 * r1['share_RBF_localper_ARpos']:.1f}%; {100 * r1['confusion']['ARpos->RBF']:.1f}%")
b = ref["R3"]["results"]
line("18", "best simple per-series baseline", "local AR(2) OLS 0.881",
     f"{ref['R3']['best_simple']} {b[ref['R3']['best_simple']]['mse'][0]:.4f} (OLS AR2 {b['OLS_AR2']['mse'][0]:.4f})")
line("18", "Bayes advantage over best simple baseline", "+0.273",
     f"{b[ref['R3']['best_simple']]['minus_bayes'][0]:+.4f} +- {b[ref['R3']['best_simple']]['minus_bayes'][1]:.4f}")
line("18", "YW-AR4 vs analytic best linear / label-oracle simple", "0.7736 / 0.728",
     f"{b['YW_AR4']['mse'][0]:.4f} vs {b['linear_formula (global, needs prior)']['mse'][0]:.4f}")
line("18", "generic ML-II GP (RBF / Matern grids, not true bank)", "not run",
     f"{b['GP_RBF_ML2_grid']['mse'][0]:.4f} / {b['GP_Matern32_ML2_grid']['mse'][0]:.4f}")
line("18", "ID-free MLP (24k train, 19.7k params)", "not run",
     f"{mlp['mse'][0]:.4f} (Bayes +{mlp['minus_bayes'][0]:.4f})")
r4 = ref["R4"]
line("19", "white: E||m||^2/M; MSE(m)-MSE(0)", "0.00931; 0.00948",
     f"{r4['bayes_mean_sq'][0]:.5f}; {r4['bayes_minus_zero'][0]:.5f}")
line("19", "KL(white||AR+-) nats", "13.2", f"{st['S6']['AR_positive_OU']:.3f}")
line("19", "doc student on white; its white expert exact", "0.0157; (0.0054 = 24k mean)",
     f"{r4['student_mean_sq'][0]:.5f}; {r4['student_white_expert_exact_mean_sq']:.5f} (doc model)")
s3 = st["S3"]
line("20", "exact-solution non-zero parameters", "822 + 896 = 1718",
     f"gate {s3['gate_nonzeros']['white column as reference']} (white ref) / "
     f"{s3['gate_min_nonzeros_over_reference_class']['count']} (min) + experts {s3['expert_slope_nonzeros_total']}")
