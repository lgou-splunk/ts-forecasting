"""Adversarial check, part T: independent multi-seed re-computation (code_stats-12/13/15).

Six 24k replicates trained by train_one.py on streams SeedSequence(CHECK_ROOT, (13, r)) and the
document artifact are evaluated on the INDEPENDENT 200k test set (CHECK_ROOT, (10,)). The verifier's
20-replicate summary (results/summary.json) is then compared with these independent replicates.
KL(w||q) uses the independent Cholesky log-posterior of ccommon (not the bank's precision matrices).
"""
import json
import time

import numpy as np

import ccommon as cc

t0 = time.time()
ts = cc.Test()
n, lab = ts.n, ts.lab
linf = ts.X @ cc.MOM["A"].T
loss_linf = ts.loss(linf)


def penalty(theta, A, C):
    dA = theta[1:].T - A
    return float((np.square(theta[0]).sum() + np.trace(dA @ C @ dA.T)) / cc.H)


def evaluate(model):
    logq, q, ex, g = ts.student(model["gate"], model["experts"])
    lg = ts.loss(g)
    appr = np.mean((g - ts.m) ** 2, axis=1)
    kl = np.sum(np.where(ts.w > 0, ts.w * (ts.logw - logq), 0.0), axis=1)
    g_tg = np.einsum("nk,nkh->nh", ts.w, ex)
    g_te = np.einsum("nk,nkh->nh", q, ts.experts)
    hard = ex[np.arange(n), q.argmax(axis=1)]
    lin = ts.aug @ model["linear"]
    r = dict(gated_minus_bayes=cc.mean_se(lg - ts.loss_m), approx_term=cc.mean_se(appr),
             identity_residual=cc.mean_se(lg - ts.loss_m - appr), gate_KL=cc.mean_se(kl),
             expert_err_true_gate=cc.mean_se(np.mean((g_tg - ts.m) ** 2, axis=1)),
             gate_err_true_experts=cc.mean_se(np.mean((g_te - ts.m) ** 2, axis=1)),
             hard_minus_bayes=cc.mean_se(ts.loss(hard) - ts.loss_m),
             linear_penalty_7_1=penalty(model["linear"], cc.MOM["A"], cc.MOM["C"]),
             linear_test_excess=cc.mean_se(ts.loss(lin) - loss_linf),
             white_subset_student_mean_sq=cc.mean_se(np.mean(g[lab == 0] ** 2, axis=1)))
    return r


res = {}
tags = [f"rep{r}" for r in range(6)] + ["doc_artifact"]
for tag in tags:
    if tag == "doc_artifact":
        model = cc.doc_artifact()
        opt = json.loads((cc.REPO / "original" / "reported_results_C3.json").read_text())["gate_optimizer"]
    else:
        with np.load(cc.MODELS / f"{tag}.npz") as z:
            model = dict(gate=z["gate"], experts=z["experts"], linear=z["linear"])
            opt = json.loads(str(z["optimizer"]))
    r = evaluate(model)
    r["iterations"] = opt["iterations"]
    r["message"] = opt["message"]
    r["gmax"] = opt["gradient_max_abs"]
    res[tag] = r
    print(f"{tag:12s} gated-Bayes {cc.fmt(r['gated_minus_bayes'])} approx {cc.fmt(r['approx_term'])} "
          f"KL {r['gate_KL'][0]:.4f} TG {r['expert_err_true_gate'][0]:.5f} TE {r['gate_err_true_experts'][0]:.5f} "
          f"hard {r['hard_minus_bayes'][0]:.4f} linpen {r['linear_penalty_7_1']:.6f} lintest "
          f"{cc.fmt(r['linear_test_excess'], 6)} it {r['iterations']} gmax {r['gmax']:.1e}", flush=True)

# compare with the verifier's 20 replicates at 24k
summ = json.loads((cc.VERIFIER / "results" / "summary.json").read_text())["by_n"]["24000"]
keymap = {"gated_minus_bayes": "gated_minus_bayes", "approx_term": "approx_term", "gate_KL": "gate_KL",
          "expert_err_true_gate": "approx_true_gate_learned_experts",
          "gate_err_true_experts": "approx_learned_gate_true_experts",
          "hard_minus_bayes": "hard_student_minus_bayes", "linear_penalty_7_1": "linear_penalty_7_1",
          "iterations": "gate_iterations"}
reps = [res[f"rep{r}"] for r in range(6)]
cmp = {}
print("\nindependent replicates (6, own test set) vs verifier's 20 replicates (its common test set):")
for mine, theirs in keymap.items():
    v = np.array([x[mine][0] if isinstance(x[mine], (list, tuple)) else x[mine] for x in reps], dtype=float)
    tv = np.array(summ[theirs]["values"], dtype=float)
    se = np.sqrt(v.var(ddof=1) / len(v) + tv.var(ddof=1) / len(tv))
    cmp[mine] = dict(mine_mean=float(v.mean()), mine_sd=float(v.std(ddof=1)), theirs_mean=float(tv.mean()),
                     theirs_sd=float(tv.std(ddof=1)), welch_z=float((v.mean() - tv.mean()) / se),
                     mine_within_theirs_range=bool((v.min() >= tv.min() - 3 * tv.std(ddof=1)) and
                                                  (v.max() <= tv.max() + 3 * tv.std(ddof=1))))
    c_ = cmp[mine]
    print(f"   {mine:24s} mine {c_['mine_mean']:.6g} +- {c_['mine_sd']:.2g} | verifier {c_['theirs_mean']:.6g} +- "
          f"{c_['theirs_sd']:.2g} | Welch z {c_['welch_z']:+.2f}")
doc = res["doc_artifact"]
v = np.array([x["gated_minus_bayes"][0] for x in reps])
print(f"\ndocument model on the independent test set: gated-Bayes {cc.fmt(doc['gated_minus_bayes'])}, approx "
      f"{cc.fmt(doc['approx_term'])}, KL {doc['gate_KL'][0]:.4f}; Bayes MSE on this set {cc.fmt(cc.mean_se(ts.loss_m))}")
cc.dump("check_students.json", dict(env=cc.env(), per_model=res, compare_with_verifier=cmp))
print(f"wrote results/check_students.json ({time.time() - t0:.0f}s)")
