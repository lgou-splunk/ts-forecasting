"""Evaluate saved students on the ONE common test set (paired comparisons).

Usage: python evaluate_students.py [model tags ...]   (default: every models/*.npz + document artifact)
Writes results/students_eval.json (merged, keyed by tag) and prints one line per model.

Per model:
  gated:  MSE, paired excess over Bayes, approximation term E||g-m||^2/M, identity residual,
          gate excess CE  E_x KL(w(x)||q(x)) (w known in closed form),
          swaps: true gate + learned experts ("expert error"), learned gate + true experts ("gate error"),
          oracle-routed expert excess (exact, per-mechanism 7.1 analogue),
          hard (argmax) routing of the student, per-mechanism excess, white-noise hallucination.
  linear: MSE, paired excess over the analytic best linear map, section-7.1 penalty (exact).
"""
import json
import sys
import time

import numpy as np

import common as c


def expert_oracle_routing_excess(experts):
    """sum_k pi_k E[||h_k(x)-m_k(x)||^2 | Z=k]/M, exact (x|Z=k ~ N(0,C_k))."""
    tot, per = 0.0, []
    for k, it in enumerate(c.BANK):
        dA = experts[k][1:].T - it["A"]
        e = (np.square(experts[k][0]).sum() + np.trace(dA @ it["C"] @ dA.T)) / c.H
        per.append(float(e))
        tot += c.PI[k] * e
    return float(tot), per


def evaluate(ts, model, tag):
    n = ts.n
    lab = ts.labels
    logq, q, ex, g = c.student_parts(ts, model)
    loss_g = ts.loss(g)
    approx = np.mean((g - ts.bayes) ** 2, axis=1)
    r = dict(tag=tag, optimizer=model.get("optimizer", {}))
    r["gated_mse"] = c.mean_se(loss_g)
    r["gated_minus_bayes"] = c.paired(loss_g, ts.loss_bayes)
    r["approx_term"] = c.mean_se(approx)
    r["identity_residual"] = c.mean_se(loss_g - ts.loss_bayes - approx)
    kl = c.kl_w_q(ts.logw, logq)
    r["gate_KL"] = c.mean_se(kl)
    r["gate_test_CE_minus_bayes_CE"] = c.paired(-logq[np.arange(n), lab], -ts.logw[np.arange(n), lab])
    g_tg = np.einsum("nk,nkh->nh", ts.w, ex)
    g_te = np.einsum("nk,nkh->nh", q, ts.true_experts)
    r["approx_true_gate_learned_experts"] = c.mean_se(np.mean((g_tg - ts.bayes) ** 2, axis=1))
    r["approx_learned_gate_true_experts"] = c.mean_se(np.mean((g_te - ts.bayes) ** 2, axis=1))
    r["expert_oracle_routing_excess_exact"], r["expert_oracle_routing_excess_per_mech"] = \
        expert_oracle_routing_excess(model["experts"])
    khat = q.argmax(axis=1)
    kmap = ts.w.argmax(axis=1)
    g_hard = ex[np.arange(n), khat]
    r["hard_student_minus_bayes"] = c.paired(ts.loss(g_hard), ts.loss_bayes)
    r["gate_argmax_eq_MAP"] = float(np.mean(khat == kmap))
    r["gate_argmax_eq_label"] = float(np.mean(khat == lab))
    lin = ts.aug @ model["linear"]
    loss_lin = ts.loss(lin)
    loss_linf = ts.loss(ts.X @ ts.mom["A"].T)
    r["linear_mse"] = c.mean_se(loss_lin)
    r["linear_minus_formula_test"] = c.paired(loss_lin, loss_linf)
    r["linear_penalty_7_1"] = c.linear_excess_formula(model["linear"], ts.mom)
    r["linear_risk_7_1"] = ts.mom["Rlin"] + r["linear_penalty_7_1"]
    per = {}
    for k, name in enumerate(c.NAMES):
        m = lab == k
        per[name] = dict(gated_minus_bayes=c.paired(loss_g[m], ts.loss_bayes[m]),
                         approx=c.mean_se(approx[m]), gate_KL=c.mean_se(kl[m]),
                         gated_mse=c.mean_se(loss_g[m]))
    r["per_mechanism"] = per
    m0 = lab == 0
    r["white_student_mean_sq"] = c.mean_se(np.mean(g[m0] ** 2, axis=1))
    r["white_student_minus_zero"] = c.paired(loss_g[m0], np.mean(ts.Y[m0] ** 2, axis=1))
    r["white_linear_mean_sq"] = c.mean_se(np.mean(lin[m0] ** 2, axis=1))
    return r


def main():
    t0 = time.time()
    ts = c.TestSet()
    print(json.dumps(c.env_info()))
    print(f"common test set: n={ts.n}, built in {ts.build_seconds:.1f}s; class counts "
          f"{np.bincount(ts.labels, minlength=c.K).tolist()}")
    print(f"Bayes MSE on common test = {c.mean_se(ts.loss_bayes)}; E trV/M = {c.mean_se(ts.bayes_var.mean(axis=1))}")
    tags = sys.argv[1:] or sorted(p.stem for p in c.MODELS.glob("*.npz")) + ["doc_artifact"]
    out_path = c.RESULTS / "students_eval.json"
    allres = json.loads(out_path.read_text()) if out_path.exists() else {}
    for tag in tags:
        if tag == "doc_artifact":
            with np.load(c.REPO / "original" / "artifacts" / "trained_model.npz") as z:
                model = dict(gate=z["gate"], experts=z["experts"], linear=z["linear"],
                             optimizer=json.loads((c.REPO / "original" / "reported_results_C3.json")
                                                  .read_text())["gate_optimizer"])
        else:
            model = c.load_model(c.MODELS / f"{tag}.npz")
        r = evaluate(ts, model, tag)
        allres[tag] = r
        o = r["optimizer"]
        print(f"{tag:22s} gated-Bayes={r['gated_minus_bayes'][0]:.5f}+-{r['gated_minus_bayes'][1]:.5f} "
              f"approx={r['approx_term'][0]:.5f}+-{r['approx_term'][1]:.5f} "
              f"KL={r['gate_KL'][0]:.5f} TG={r['approx_true_gate_learned_experts'][0]:.5f} "
              f"TE={r['approx_learned_gate_true_experts'][0]:.5f} "
              f"hard-Bayes={r['hard_student_minus_bayes'][0]:.5f} "
              f"lin_pen={r['linear_penalty_7_1']:.6f} lin_test={r['linear_minus_formula_test'][0]:.6f}"
              f"+-{r['linear_minus_formula_test'][1]:.6f} it={o.get('iterations')} gmax={o.get('gradient_max_abs', 0):.1e}",
              flush=True)
    out_path.write_text(json.dumps(allres, indent=1))
    print(f"wrote {out_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
