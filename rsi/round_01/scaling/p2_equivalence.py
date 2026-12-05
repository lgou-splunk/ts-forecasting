"""Part 2 (R07) check 1: the closed-form Bayes forecaster for state-space mechanisms equals a bank of
Kalman filters with a softmax over accumulated innovation log-likelihoods (MMAE).

Compares, on common random histories, the Kalman bank against the prototype's dense formulas
(original/closed_form_pipeline.py: pattern_bank / posterior / bayes_prediction):
  (a) the 5 Markov mechanisms (white, AR+0.85, AR-0.85, periodic as 2-state rotation, linear trend as
      2-state integrated) with pi = 1/5;
  (b) the full 7-mechanism prior, Kalman for the 5 Markov mechanisms + dense for RBF / local-periodic;
  (c) SSM-implied covariance vs the prototype kernel matrices (the "exactly matched initialisation").
Done at L = 16 (required) and L = 64, 256, 1024 (stability of the recursion vs dense algebra).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, posterior, bayes_prediction  # noqa: E402
import ss_lib as ss  # noqa: E402

M = 8
out = {}
for L in (16, 64, 256, 1024):
    t0 = time.time()
    bank = pattern_bank(L, M)
    names = [b["name"] for b in bank]
    ssms = ss.prototype_ssms(L)
    idx = [names.index(m.name) for m in ssms]
    # (c) covariance identity, full window L+M
    cov_err = {m.name: float(np.max(np.abs(m.covariance(L + M) - bank[i]["covariance"])))
               for m, i in zip(ssms, idx)}
    # common histories drawn from the full 7-mechanism prior (all mechanisms represented)
    rng = np.random.default_rng(np.random.SeedSequence([20261205, 7, L]))
    n = 2000 if L <= 256 else 500
    pi7 = np.full(7, 1 / 7)
    traj, lab = sample(bank, pi7, n, rng)
    X = traj[:, :L]
    # (a) 5-mechanism SS sub-bank
    sub = [bank[i] for i in idx]
    pi5 = np.full(5, 1 / 5)
    mean_d, var_d, w_d, _ = bayes_prediction(X, sub, pi5)
    kb = ss.KalmanBank(ssms, L, M)
    mean_k, var_k, w_k, ll_k, means_k = kb.predict(X)
    ll_d = np.stack([-0.5 * (L * np.log(2 * np.pi) + b["logdet"] + np.einsum("ni,ij,nj->n", X, b["precision"], X))
                     for b in sub], 1)
    experts_d = np.stack([X @ b["A"].T for b in sub], 1)
    res_a = dict(max_abs_loglik=float(np.max(np.abs(ll_k - ll_d))),
                 max_rel_loglik=float(np.max(np.abs(ll_k - ll_d) / np.abs(ll_d))),
                 max_abs_weight=float(np.max(np.abs(w_k - w_d))),
                 max_abs_expert_mean=float(np.max(np.abs(means_k - experts_d))),
                 max_abs_mixture_mean=float(np.max(np.abs(mean_k - mean_d))),
                 max_abs_mixture_var=float(np.max(np.abs(var_k - var_d))),
                 max_abs_expert_var=float(max(np.max(np.abs(kb.pre[j]["V"] - np.diag(sub[j]["S"])))
                                              for j in range(5))))
    # (b) hybrid 7-mechanism: Kalman for SS mechanisms, dense for RBF and local_periodic
    mean7_d, var7_d, w7_d, ex7_d = bayes_prediction(X, bank, pi7)
    ll7 = np.empty((n, 7))
    ex7 = np.empty((n, 7, M))
    V7 = np.empty((7, M))
    for j, i in enumerate(idx):
        ll7[:, i] = ll_k[:, j]
        ex7[:, i] = means_k[:, j]
        V7[i] = kb.pre[j]["V"]
    for i, b in enumerate(bank):
        if i in idx:
            continue
        ll7[:, i] = -0.5 * (L * np.log(2 * np.pi) + b["logdet"] + np.einsum("ni,ij,nj->n", X, b["precision"], X))
        ex7[:, i] = X @ b["A"].T
        V7[i] = np.diag(b["S"])
    lg = ll7 + np.log(pi7)[None, :]
    w7 = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    m7 = np.einsum("nk,nkh->nh", w7, ex7)
    v7 = w7 @ V7 + np.einsum("nk,nkh->nh", w7, (ex7 - m7[:, None, :]) ** 2)
    res_b = dict(max_abs_weight=float(np.max(np.abs(w7 - w7_d))),
                 max_abs_mixture_mean=float(np.max(np.abs(m7 - mean7_d))),
                 max_abs_mixture_var=float(np.max(np.abs(v7 - var7_d))))
    # conditioning information for context
    conds = {b["name"]: float(np.linalg.cond(b["C"])) for b in bank}
    out[f"L{L}"] = dict(n_histories=n, covariance_identity_max_abs=cov_err,
                        ss_subbank_5=res_a, hybrid_bank_7=res_b, dense_cond_C=conds,
                        elapsed_s=time.time() - t0)
    print(f"L={L}: covariance identity {max(cov_err.values()):.2e}; 5-bank loglik {res_a['max_abs_loglik']:.2e} "
          f"(rel {res_a['max_rel_loglik']:.1e}) weight {res_a['max_abs_weight']:.2e} mean {res_a['max_abs_mixture_mean']:.2e} "
          f"var {res_a['max_abs_mixture_var']:.2e}; 7-hybrid mean {res_b['max_abs_mixture_mean']:.2e} "
          f"({time.time()-t0:.1f}s)", flush=True)
with open(os.path.join(HERE, "results", "p2_equivalence.json"), "w") as fh:
    json.dump(out, fh, indent=1)
