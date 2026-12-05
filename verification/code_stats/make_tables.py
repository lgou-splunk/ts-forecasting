"""Render all result tables (Markdown-formatted text) from results/*.json to stdout.
Run as: python make_tables.py > logs/tables.log"""
import json
import re

import numpy as np

import common as c

R = c.RESULTS
ev = json.loads((R / "students_eval.json").read_text())
sm = json.loads((R / "summary.json").read_text())
ra = json.loads((R / "reference_analysis.json").read_text())
cv = json.loads((R / "convergence_check.json").read_text())
L = []


def f(x, d=5):
    return f"{x:.{d}f}"


# ---- T2 per-seed table
L.append("### Table T2a. Per-replicate results, n_train = 24,000 (common 250k test set, paired SEs)\n")
L.append("| replicate | gated MSE - Bayes MSE (paired SE) | approx E‖g-m‖²/M | E KL(w‖q) [nats] | expert err (true gate) | gate err (true experts) | hard-routed student - Bayes | linear 7.1 penalty (exact) | linear test excess (paired SE) | L-BFGS it / gmax |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
tags = sorted([t for t in ev if re.fullmatch(r"n24000_s\d+", t)], key=lambda t: int(t.split("_s")[1])) + ["doc_artifact"]
for t in tags:
    r = ev[t]
    o = r["optimizer"]
    L.append(f"| {t.replace('n24000_', '') if t != 'doc_artifact' else 'document model (artifact)'} | "
             f"{f(r['gated_minus_bayes'][0])} ({f(r['gated_minus_bayes'][1])}) | {f(r['approx_term'][0])} | "
             f"{f(r['gate_KL'][0], 4)} | {f(r['approx_true_gate_learned_experts'][0])} | "
             f"{f(r['approx_learned_gate_true_experts'][0])} | {f(r['hard_student_minus_bayes'][0], 4)} | "
             f"{f(r['linear_penalty_7_1'], 6)} | {f(r['linear_minus_formula_test'][0], 6)} ({f(r['linear_minus_formula_test'][1], 6)}) | "
             f"{o.get('iterations')} / {o.get('gradient_max_abs', float('nan')):.1e} |")
b = sm["by_n"]["24000"]
L.append(f"| **mean ± sd (20 replicates)** | {f(b['gated_minus_bayes']['mean'])} ± {f(b['gated_minus_bayes']['sd'])} | "
         f"{f(b['approx_term']['mean'])} ± {f(b['approx_term']['sd'])} | {f(b['gate_KL']['mean'], 4)} ± {f(b['gate_KL']['sd'], 4)} | "
         f"{f(b['approx_true_gate_learned_experts']['mean'])} ± {f(b['approx_true_gate_learned_experts']['sd'])} | "
         f"{f(b['approx_learned_gate_true_experts']['mean'])} ± {f(b['approx_learned_gate_true_experts']['sd'])} | "
         f"{f(b['hard_student_minus_bayes']['mean'], 4)} ± {f(b['hard_student_minus_bayes']['sd'], 4)} | "
         f"{f(b['linear_penalty_7_1']['mean'], 6)} ± {f(b['linear_penalty_7_1']['sd'], 6)} | "
         f"{f(b['linear_minus_formula_test']['mean'], 6)} ± {f(b['linear_minus_formula_test']['sd'], 6)} | "
         f"{b['gate_iterations']['mean']:.0f} ± {b['gate_iterations']['sd']:.0f} |")
L.append("")

# ---- T3 learning curves
L.append("### Table T3a. Learning curves (mean ± sd over replicates; prototype protocol, max_iter = 800)\n")
L.append("| n_train | reps | stopped at max_iter | gated - Bayes (test) | approx E‖g-m‖²/M | expert err (true gate) | gate err (true experts) | E KL(w‖q) | theory d/(2n) | expert oracle-routing excess (exact) | theory (Gaussian OLS) | linear 7.1 penalty | sandwich theory 16.25/n |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n_, b in sorted(sm["by_n"].items(), key=lambda kv: int(kv[0])):
    def ms(k, d=5):
        sd = b[k]["sd"]
        return f"{b[k]['mean']:.{d}f} ± {sd:.{d}f}" if sd is not None else f"{b[k]['mean']:.{d}f}"
    L.append(f"| {int(n_):,} | {b['n_seeds']} | {b['n_hit_maxiter']} | {ms('gated_minus_bayes')} | {ms('approx_term')} | "
             f"{ms('approx_true_gate_learned_experts')} | {ms('approx_learned_gate_true_experts')} | {ms('gate_KL', 4)} | "
             f"{b['theory_gate_KL']:.4f} | {ms('expert_oracle_routing_excess_exact')} | {b['theory_expert_oracle_routing']:.5f} | "
             f"{ms('linear_penalty_7_1', 6)} | {b['theory_linear_penalty']:.6f} |")
L.append("")
if sm.get("slopes"):
    L.append("### Table T3b. Log-log slopes (OLS on replicate-level points; SE from residuals)\n")
    L.append("| quantity | slope (all n) | SE | slope (n ≥ 12k) |")
    L.append("|---|---|---|---|")
    for k, v in sm["slopes"].items():
        L.append(f"| {k} | {v['slope']:+.3f} | {v['se']:.3f} | {v['slope_n_ge_12k']:+.3f} |")
    L.append("")

# ---- convergence
L.append("### Table T2b. Optimizer: prototype stop vs tight continuation (ftol=1e-15, gtol=1e-9)\n")
L.append("| model | objective (prototype → tight) | max grad (→) | extra it | E KL (→) | approx (→) | paired Δapprox (SE) |")
L.append("|---|---|---|---|---|---|---|")
for t, r in cv.items():
    L.append(f"| {t} | {r['objective_prototype']:.9f} → {r['objective_tight']:.9f} | {r['grad_max_prototype']:.1e} → "
             f"{r['grad_max_tight']:.1e} | {r['extra_iterations']} | {r['prototype']['gate_KL'][0]:.4f} → "
             f"{r['tight']['gate_KL'][0]:.4f} | {r['prototype']['approx'][0]:.6f} → {r['tight']['approx'][0]:.6f} | "
             f"{r['approx_tight_minus_prototype'][0]:+.6f} ({r['approx_tight_minus_prototype'][1]:.6f}) |")
L.append("")

# ---- T4 per mechanism
L.append("### Table T4a. Per-mechanism breakdown (common test set; oracle exact = tr(S_k)/M)\n")
L.append("| mechanism | n | oracle exact | Bayes MSE (SE) | MAP plug-in | best linear | identification cost E[‖m_k-m‖²/M ∣ Z=k] (SE) | share of total | MAP recall | E[w_true] | student excess over Bayes (24k, mean ± sd) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
pm24 = sm.get("per_mechanism_24k", {})
for nm, d in ra["per_mechanism"].items():
    st = pm24.get(nm, {}).get("excess")
    L.append(f"| {nm} | {d['n']} | {d['oracle_exact']:.4f} | {d['bayes'][0]:.4f} ({d['bayes'][1]:.4f}) | {d['map'][0]:.4f} | "
             f"{d['linear_formula'][0]:.4f} | {d['id_cost_E_norm_mk_minus_m'][0]:.5f} ({d['id_cost_E_norm_mk_minus_m'][1]:.5f}) | "
             f"{100 * d['id_cost_share']:.1f}% | {d['map_recall']:.3f} | {d['mean_posterior_on_true']:.3f} | "
             f"{(f'{st[0]:.5f} ± {st[1]:.5f}') if st else '-'} |")
L.append("")
L.append("### Table T4b. MAP confusion matrix (rows: true mechanism; columns: MAP mechanism; row-normalized)\n")
L.append("| true \\ MAP | " + " | ".join(c.NAMES) + " |")
L.append("|---|" + "---|" * c.K)
for nm, row in zip(c.NAMES, ra["map_confusion_row_normalized"]):
    L.append(f"| {nm} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
L.append("")

# ---- T5 baselines
L.append("### Table T5. Baselines on the common test set (MSE ± SE; paired difference to Bayes ± paired SE; per-mechanism MSE)\n")
L.append("| predictor | MSE (SE) | MSE - Bayes (paired SE) | " + " | ".join(c.NAMES) + " |")
L.append("|---|---|---|" + "---|" * c.K)
for nm, d in ra["baselines"].items():
    extra = f" [explosive fits {100 * d['frac_explosive']:.1f}%]" if "frac_explosive" in d else ""
    L.append(f"| {nm}{extra} | {d['mse'][0]:.4f} ({d['mse'][1]:.4f}) | {d['minus_bayes'][0]:+.4f} ({d['minus_bayes'][1]:.4f}) | "
             + " | ".join(f"{d['per_mechanism'][m]:.4f}" for m in c.NAMES) + " |")
L.append("")
L.append(f"Best simple (non-GP) baseline per mechanism chosen WITH the true label: {ra['best_simple_baseline_per_mechanism']} "
         f"→ mixture MSE {ra['mse_if_best_simple_baseline_chosen_with_true_label']:.4f}.\n")

# ---- T6 hallucination
h = ra["hallucination_white"]
L.append("### Table T6. White-noise trajectories (extra 200k white-only test set)\n")
L.append("| predictor | E‖ĝ(x)‖²/M (SE) | MSE(ĝ) - MSE(0) (paired SE) |")
L.append("|---|---|---|")
L.append(f"| zero predictor (= oracle for white) | 0 | 0 (MSE {h['zero_mse'][0]:.4f}) |")
L.append(f"| mixture Bayes m(x) | {h['bayes_mean_sq'][0]:.5f} ({h['bayes_mean_sq'][1]:.5f}) | {h['bayes_minus_zero_mse'][0]:.5f} ({h['bayes_minus_zero_mse'][1]:.5f}) |")
L.append(f"| document's gated student | {h['doc_student_mean_sq'][0]:.5f} ({h['doc_student_mean_sq'][1]:.5f}) | {h['doc_student_minus_zero_mse'][0]:.5f} ({h['doc_student_minus_zero_mse'][1]:.5f}) |")
L.append(f"| analytic best linear (exact) | {h['linear_exact_mean_sq']:.5f} | = E‖Ax‖²/M (y ⟂ x under white) |")
L.append("")
L.append("| w_white(x) bin | fraction of white trajectories | mean ‖m(x)‖²/M | share of Bayes excess |")
L.append("|---|---|---|---|")
for bb in h["bayes_mean_sq_by_w_white_bin"]:
    L.append(f"| [{bb['bin'][0]}, {bb['bin'][1]}) | {bb['frac']:.4f} | {bb['mean_sq']:.2e} | {100 * bb['share_of_excess']:.1f}% |")
L.append("")
print("\n".join(L))
