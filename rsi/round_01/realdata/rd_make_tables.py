"""Generate Markdown tables (TABLES.md) from the JSON outputs, so the report contains no hand-copied numbers."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "test_results.json")))
FS = json.load(open(os.path.join(HERE, "fit_select_results.json")))
LR = json.load(open(os.path.join(HERE, "learned_results.json")))
DG = json.load(open(os.path.join(HERE, "diagnostics_results.json")))
IC = json.load(open(os.path.join(HERE, "inprior_cost_results.json")))
CK = json.load(open(os.path.join(HERE, "checks_output.json")))
DS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
sel = R["selection"]
H, I = sel["h"], "i_learned_" + sel["i"]
VAL = {**{k: v["mse"] for k, v in FS["val_pooled"].items()},
       **{("i_learned_" + k if k.startswith("iK") else k): v for k, v in LR["val_pooled_mse"].items()}}
NAMES = {
    "a_last_value": "a last value", "b_history_mean": "b history mean", "c_drift": "c drift",
    sel["d_ols"]: "d OLS pooled (selected)", "d3_ols_series": "d3 OLS per series", sel["d2_mlp"]: "d2 MLP pooled (selected)",
    "e_revin_proto_bayes": "e proto bank + RevIN", "e2_revin_proto_student": "e2 proto student + RevIN",
    "f_haar_proto_uniform": "f Haar proto uniform", "g_haar_proto_EB": "g Haar proto EB",
    H: f"h Haar library EB ({H.split('_')[0]}, selected)", I: f"i Haar learned ({sel['i']}, selected)"}
MAIN = list(NAMES.keys())
out = []


def f4(x):
    return f"{x:.4f}"


def mse_cell(src):
    return f"{src['mse']:.4f} ± {src['mse_se']:.4f}"


# T1 main table
out.append("### T1. Test MSE (z-units, mean over 8 steps) ± batch-means SE; pooled = equal-weight mean of datasets\n")
out.append("| forecaster | val pooled | ETTh1 | ETTh2 | ETTm1 | ETTm2 | **test pooled** | test pooled MAE |")
out.append("|---|---|---|---|---|---|---|---|")
for k in sorted(MAIN, key=lambda n: R["pooled"][n]["mse"]):
    row = [NAMES[k], f4(VAL[k]) if k in VAL else "-"]
    row += [mse_cell(R["datasets"][d][k]) for d in DS]
    p = R["pooled"][k]
    row += [f"**{p['mse']:.4f} ± {p['mse_se']:.4f}**", f"{p['mae']:.4f} ± {p['mae_se']:.4f}"]
    out.append("| " + " | ".join(row) + " |")

# T2 all variants
out.append("\n### T2. All candidate variants (selection by pooled validation MSE; test shown for transparency)\n")
out.append("| variant | val pooled MSE | test pooled MSE ± SE | selected |")
out.append("|---|---|---|---|")
variants = ["d_ols[int]", "d_ols[noint]", "d2_mlp(32, 32)", "d2_mlp(128, 128)", "h0_lib_uniform", "hA_lib_EB_dataset",
            "hB_lib_EB_series", "hC_lib_EB_global", "hD4_lib_top4_EB", "hD8_lib_top8_EB", "hD12_lib_top12_EB",
            "hD16_lib_top16_EB"] + ["i_learned_" + v for v in ["iK1", "iK2", "iK4", "iK8", "iK1series", "iK2series", "iK4series"]]
chosen = set([sel["d_ols"], sel["d2_mlp"], H, I])
for v in variants:
    p = R["pooled"][v]
    out.append(f"| {v} | {f4(VAL[v]) if v in VAL else '-'} | {p['mse']:.4f} ± {p['mse_se']:.4f} | {'yes' if v in chosen else ''} |")

# T3 paired
out.append("\n### T3. Paired test differences (first minus second; negative = first better)\n")
out.append("SE from 20 calendar-aligned 6-day batch means of the pooled per-time difference; SE(12d) uses 10 batches of 12 days; ac1 = lag-1 autocorrelation of the 20 batch means.\n")
out.append("| comparison | Δ MSE pooled | SE | t | SE(12d) | ac1 | ETTh1 Δ (t) | ETTh2 Δ (t) | ETTm1 Δ (t) | ETTm2 Δ (t) | Δ MAE pooled (t) |")
out.append("|---|---|---|---|---|---|---|---|---|---|---|")
for key, v in R["paired_mse"].items():
    a, b = key.split(" - ")
    lab = f"{NAMES.get(a, a)} − {NAMES.get(b, b)}"
    per = " | ".join(f"{v['per_dataset'][d]['diff']:+.4f} ({v['per_dataset'][d]['t']:+.1f})" for d in DS)
    m = R["paired_mae"][key]
    out.append(f"| {lab} | {v['pooled_diff']:+.4f} | {v['pooled_se']:.4f} | {v['pooled_t']:+.1f} | {v['pooled_se_12day']:.4f} | "
               f"{v['batch_ac1']:+.2f} | {per} | {m['pooled_diff']:+.4f} ({m['pooled_t']:+.1f}) |")

# T4 probabilistic
out.append("\n### T4. Probabilistic forecasts on test (pooled over datasets; per-step marginals)\n")
out.append("Coverage of central intervals (all windows, constant-history windows predicted as point masses); "
           "'nd' = non-degenerate windows only; log score = joint log predictive density per step (z-units, nats, non-degenerate windows); "
           "val cov80 for context.\n")
out.append("| forecaster | cov50 | cov80 ± SE | cov95 | cov80 nd | log score/step ± SE | mean 80% width (nd) | val cov80 |")
out.append("|---|---|---|---|---|---|---|---|")
for k in ["e_revin_proto_bayes", "f_haar_proto_uniform", "g_haar_proto_EB", "h0_lib_uniform", "hA_lib_EB_dataset", H, "hC_lib_EB_global",
          "i_learned_iK1", "i_learned_iK4", "i_learned_iK1series", I]:
    pr = [R["datasets"][d][k]["prob"] for d in DS]
    avg = lambda key: sum(p[key] for p in pr) / 4
    width = (f"{avg('width80_mean'):.3f}" if all("width80_mean" in p for p in pr) else "-")
    vc = sum(R["val_calibration"][d][k]["coverage80"] for d in DS) / 4
    out.append(f"| {NAMES.get(k, k)} | {avg('coverage50'):.3f} | {R['pooled'][k]['cov80']:.3f} ± {R['pooled'][k]['cov80_se']:.3f} | "
               f"{avg('coverage95'):.3f} | {avg('coverage80_nondegenerate'):.3f} | "
               f"{R['pooled'][k]['logscore']:.3f} ± {R['pooled'][k]['logscore_se']:.3f} | {width} | {vc:.3f} |")
out.append("\nPer-dataset 80% coverage (test):\n")
out.append("| forecaster | " + " | ".join(DS) + " | degenerate frac |")
out.append("|---|---|---|---|---|---|")
for k in ["e_revin_proto_bayes", "f_haar_proto_uniform", "g_haar_proto_EB", H, I]:
    out.append(f"| {NAMES.get(k, k)} | " + " | ".join(f"{R['datasets'][d][k]['prob']['coverage80']:.3f}" for d in DS)
               + " | " + ", ".join(f"{R['datasets'][d][k]['prob']['degenerate_frac']:.3f}" for d in DS) + " |")
out.append("\nPaired log-score differences (pooled; positive = first better):\n")
out.append("| comparison | Δ log score/step | SE | t |")
out.append("|---|---|---|---|")
for key, v in R["paired_logscore"].items():
    a, b = key.split(" - ")
    out.append(f"| {NAMES.get(a, a)} − {NAMES.get(b, b)} | {v['pooled_diff']:+.4f} | {v['pooled_se']:.4f} | {v['pooled_t']:+.1f} |")

# T5 posterior mass
out.append("\n### T5. Mean posterior mass on real TEST windows, prototype bank, uniform prior (in-prior value is exactly 1/7 = 0.143)\n")
mech = list(DG["D1_posterior_mass"]["ETTh1"]["test"]["proto_uniform_mean_posterior"].keys())
out.append("| dataset | " + " | ".join(mech) + " | mean max_k w_k |")
out.append("|---" * (len(mech) + 2) + "|")
for d in DS:
    t = DG["D1_posterior_mass"][d]["test"]
    out.append(f"| {d} | " + " | ".join(f"{t['proto_uniform_mean_posterior'][m]:.3f}" for m in mech)
               + f" | {t['proto_uniform_mean_max_posterior']:.3f} |")
out.append("\nLibrary under its per-dataset EB prior, mass aggregated by family (test windows):\n")
fams = sorted(DG["D1_posterior_mass"]["ETTh1"]["test"]["lib_EB_family_mass"].keys())
out.append("| dataset | " + " | ".join(fams) + " |")
out.append("|---" * (len(fams) + 1) + "|")
for d in DS:
    t = DG["D1_posterior_mass"][d]["test"]["lib_EB_family_mass"]
    out.append(f"| {d} | " + " | ".join(f"{t[f]:.3f}" for f in fams) + " |")
out.append("\nEB weights (train) of the prototype bank (forecaster g):\n")
out.append("| dataset | " + " | ".join(mech) + " |")
out.append("|---" * (len(mech) + 1) + "|")
for d in DS:
    pi = FS["datasets"][d]["EB"]["proto_EB_pi"]
    out.append(f"| {d} | " + " | ".join(f"{pi[m]:.3f}" for m in mech) + " |")

# T6 OOF
out.append("\n### T6. Out-of-family screen: fraction of real windows with shape log-likelihood below the in-prior 1% (0.1%) quantile\n")
out.append("In-prior reference: 100k synthetic windows from the same bank and prior (30k per series for the learned per-series bank); "
           "by construction the in-prior fractions are 1% (0.1%). 'above q99' = fraction above the in-prior 99% quantile; 'const' = constant-history windows (excluded; probability zero under every continuous location-scale model).\n")
out.append("| dataset | bank | train <q1% | val <q1% | test <q1% | test <q0.1% | test above q99 | test mean ell (in-prior mean) | const (test) |")
out.append("|---|---|---|---|---|---|---|---|---|")
for d in DS:
    for b, e in DG["D2_out_of_family"][d].items():
        if "inprior_mean" in e:
            out.append(f"| {d} | {b} | {e['train']['frac_below_q01']:.4f} | {e['val']['frac_below_q01']:.4f} | {e['test']['frac_below_q01']:.4f} | "
                       f"{e['test']['frac_below_q001']:.4f} | {e['test']['frac_above_inprior_q99']:.3f} | {e['test']['mean']:.2f} ({e['inprior_mean']:.2f}) | "
                       f"{e['test']['degenerate_frac']:.3f} |")
        else:
            out.append(f"| {d} | {b} | {e['train']['frac_below_q01']:.4f} | {e['val']['frac_below_q01']:.4f} | {e['test']['frac_below_q01']:.4f} | "
                       f"{e['test']['frac_below_q001']:.4f} | - | - | {e['test']['degenerate_frac']:.3f} |")

# T7 in-prior cost
out.append(f"\n### T7. Two-sided accounting: normalized MSE on the original synthetic benchmark B-loc-scale (f = {IC['f_haar_proto_uniform']:.4f} ± {IC['f_se']:.4f}, the minimum-risk equivariant rule there)\n")
cols = list(IC["per_dataset"]["ETTh1"].keys())
out.append("| forecaster (adapted on) | " + " | ".join(DS) + " |")
out.append("|---|---|---|---|---|")
for c in cols:
    out.append(f"| {c} | " + " | ".join(f"{IC['per_dataset'][d][c]['nMSE']:.3f} (Δ {IC['per_dataset'][d][c]['diff_vs_f']:+.3f})" for d in DS) + " |")

# T8 student gap
out.append("\n### T8. Prototype student vs its Bayes target on real test inputs (per step)\n")
out.append("In-prior reference (seed P2): 0.00414 per step in normalized units.\n")
out.append("| dataset | E||e2 − e||² (z-units) | same, RevIN-normalized units |")
out.append("|---|---|---|")
for d in DS:
    g = R["datasets"][d]["_student_gap"]
    out.append(f"| {d} | {g['z_units_per_step']:.5f} | {g['revin_units_per_step']:.5f} |")

# T9 checks
out.append("\n### T9. Synthetic implementation checks (rd_checks.py)\n")
c = CK
out.append("| check | result |")
out.append("|---|---|")
out.append(f"| C1 reproduce seed P3 (n=200k, seed 4242) | equivariant nMSE {c['C1_seed_reproduction']['equivariant_nMSE']:.6f} (|Δ| {c['C1_seed_reproduction']['abs_diff_equivariant']:.1e}); RevIN {c['C1_seed_reproduction']['revin_nMSE']:.6f} (|Δ| {c['C1_seed_reproduction']['abs_diff_revin']:.1e}) |")
out.append(f"| C2 equivariance, 45-mechanism bank | max rel. error {c['C2_equivariance_max_rel_err']:.1e} |")
out.append(f"| C3 invariance to a11'+1v'+v1' | mean {c['C3_origin_invariance']['mean_max_abs']:.1e}, shape ll {c['C3_origin_invariance']['shape_ll_max_abs']:.1e} |")
out.append(f"| C4 t-predictive = ratio of Haar marginals | single {c['C4_t_density_vs_marginal_ratio']['single_max_abs']:.1e}, mixture {c['C4_t_density_vs_marginal_ratio']['mixture_max_abs']:.1e} |")
cc = c["C5_inprior_calibration_library_bank_random_pi"]
out.append(f"| C5 exact in-prior calibration (n={cc['n_windows']}) | cov50 {cc['coverage50']:.4f}±{cc['se50']:.4f}, cov80 {cc['coverage80']:.4f}±{cc['se80']:.4f}, cov95 {cc['coverage95']:.4f}±{cc['se95']:.4f}, KS p={cc['ks_step1_pvalue']:.2f} |")
cb = c["C5b_prototype_prior_coverage80"]
out.append(f"| C5b prototype prior, random (c,s), cov80 | RevIN Gaussian mixture {cb['revin_plugin']:.4f}±{cb['revin_se']:.4f}; Haar t-mixture {cb['haar_equivariant']:.4f}±{cb['haar_se']:.4f} |")
out.append(f"| C6 shape-density normalisation E[1/p_U]=1 | " + ", ".join(f"{k}: {v['mean_inv_density']:.4f}±{v['se']:.4f}" for k, v in c["C6_shape_density_normalisation"].items()) + " |")
c7 = c["C7_em_recovery"]
out.append(f"| C7 EB recovers sparse pi (n=100k) | TV {c7['tv_distance']:.3f}, off-support mass {c7['mass_off_support']:.3f}, KKT gap {c7['kkt_gap']:.1e} |")
for lab, v in LR["synthetic_check"].items():
    out.append(f"| C8 learned-mechanism recovery: {lab} | MSE learned − true prior {v['diff']:+.5f} ± {v['diff_se']:.5f} (n_test=40k) |")
open(os.path.join(HERE, "TABLES.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
