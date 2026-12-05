"""Local (second-order) comparison of the forecast gate term and the excess cross-entropy inside the student's own
gate class (quadratic-feature softmax, 153 features x 7 classes), at the exact Bayes gate W* (which the class contains).

For logits l = W' phi(x) and a perturbation dW (gauge fixed: dW_K = 0), q = softmax(l* + dl):
    dCE(dW)       = E KL(w || q)              = 1/2 dW' F_CE dW   + O(|dW|^3),   F_CE  = E[ Omega (x) phi phi' ]
    gate(dW) * M  = E||sum_k (q_k - w_k)(h_k - m)||^2 = dW' F_pr dW + O(|dW|^3),   F_pr = E[ Omega H H' Omega (x) phi phi' ]
with Omega = diag(w) - w w', H = [h_k - m]_k (K x M).  Hence gate*M/dCE ranges over 2*[lambda_min, lambda_max] of the
generalised eigenproblem F_pr v = lambda F_CE v (on the subspace where F_CE is numerically non-degenerate).
Matrices are Monte Carlo estimates (two independent samples are used to check stability).
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "original"))
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features, exact_gate_coefficients

L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
saved = np.load(os.path.join(ROOT, "original", "artifacts", "trained_model.npz"))
W_student = saved["gate"]
t0 = time.time()


def fisher_pair(n, seed):
    Z, _ = sample(bank, pi, n, np.random.default_rng(seed))
    X = Z[:, :L]
    F, idx = quadratic_features(X)
    sc = F.std(axis=0)
    sc[0] = 1.0
    Fs = F / sc
    m, _, w, h = bayes_prediction(X, bank, pi)
    H = h - m[:, None, :]                                   # (n,K,M)
    Om = np.einsum("nk,kl->nkl", w, np.eye(K)) - np.einsum("nk,nl->nkl", w, w)
    B = np.einsum("nkl,nlm->nkm", Om, H)                    # Omega H
    Gpr = np.einsum("nkm,nlm->nkl", B, B)                   # Omega H H' Omega
    d = Fs.shape[1]
    Kf = K - 1
    Fce = np.zeros((Kf * d, Kf * d))
    Fpr = np.zeros((Kf * d, Kf * d))
    for k in range(Kf):
        for l in range(k, Kf):
            a = (Fs * Om[:, k, l][:, None]).T @ Fs / n
            b = (Fs * Gpr[:, k, l][:, None]).T @ Fs / n
            Fce[k * d:(k + 1) * d, l * d:(l + 1) * d] = a
            Fpr[k * d:(k + 1) * d, l * d:(l + 1) * d] = b
            if l != k:
                Fce[l * d:(l + 1) * d, k * d:(k + 1) * d] = a.T
                Fpr[l * d:(l + 1) * d, k * d:(k + 1) * d] = b.T
    return Fce, Fpr, sc, idx


def gen_eigs(Fce, Fpr, tau):
    ev, U = np.linalg.eigh(Fce)
    keep = ev > tau * ev.max()
    T = U[:, keep] / np.sqrt(ev[keep])
    lam = np.linalg.eigvalsh(T.T @ Fpr @ T)
    return lam, int(keep.sum()), T


out = {}
mats = []
for rep, seed in enumerate((101, 202)):
    Fce, Fpr, sc, idx = fisher_pair(60_000, seed)
    mats.append((Fce, Fpr, sc))
    for tau in (1e-6, 1e-8):
        lam, nk, _ = gen_eigs(Fce, Fpr, tau)
        out[f"sample{rep}_tau{tau:g}"] = dict(n_kept=nk, ratio_max=float(2 * lam.max()), ratio_min=float(2 * lam.min()),
                                             ratio_quantiles={f"p{p}": float(2 * np.percentile(lam, p)) for p in (1, 10, 50, 90, 99)},
                                             frac_ratio_below_0p01=float(np.mean(2 * lam < 0.01)))
    print(f"[{time.time() - t0:.0f}s] sample {rep} done", flush=True)

# local prediction for the trained student: dW = W_student - W*, gauge fixed (subtract last column), scaled features
Wstar = exact_gate_coefficients(bank, pi, L, idx)
dW = (W_student - Wstar)
dW = dW - dW[:, [K - 1]]
Fce, Fpr, sc = mats[0]
dvec = np.concatenate([dW[:, k] * sc for k in range(K - 1)])     # parameters w.r.t. scaled features
out["student_local_pred"] = dict(dCE_quadratic=float(0.5 * dvec @ Fce @ dvec), gateM_quadratic=float(dvec @ Fpr @ dvec),
                                 note="compare with measured dCE = 0.0196, gate*M = 8 * 0.00169 = 0.0135 (rsi/seed)")
out["student_local_pred"]["ratio"] = out["student_local_pred"]["gateM_quadratic"] / out["student_local_pred"]["dCE_quadratic"]
out["elapsed_s"] = time.time() - t0
with open(os.path.join(HERE, "out", "p2_local_ratio.json"), "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
