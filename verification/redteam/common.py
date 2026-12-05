"""Shared utilities for the red-team verification (verification/redteam).

Imports the 7-mechanism bank and the closed-form Bayes predictor verbatim from
original/closed_form_pipeline.py and adds:
  * naive / local baselines (zero, last value, history mean, drift, seasonal
    naive, local AR(p) OLS on the 16-point history),
  * a location-scale equivariant version of the bank predictor (steelman),
  * generic finite Gaussian mixtures built from arbitrary covariances,
  * MSE / paired-difference statistics and posterior diagnostics.
All functions are vectorised with numpy; nothing here draws random numbers
except through an explicitly passed Generator.
"""
import os
import sys
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "original"))

import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

from closed_form_pipeline import (pattern_bank, posterior, bayes_prediction,  # noqa: E402,F401
                                  sample, fit_linear)

L, M, NOISE = 16, 8, 0.1
T = np.arange(-L + 1, M + 1, dtype=float)          # t = -15..8
LAG = T[:, None] - T[None, :]
NAMES = ["white", "AR_positive_OU", "AR_negative", "periodic",
         "local_periodic", "RBF", "linear_trend"]
SHORT = ["white", "AR+", "AR-", "per8", "locper", "RBF3", "trend"]


# ----------------------------------------------------------------------------
# Bank and generic Gaussian components
# ----------------------------------------------------------------------------
def get_bank():
    bank = pattern_bank(L, M, NOISE)
    pi = np.full(len(bank), 1.0 / len(bank))
    assert [b["name"] for b in bank] == NAMES
    return bank, pi


def bank_linear(bank, pi):
    """Best linear predictor under the bank prior (zero means)."""
    cov = sum(p * it["covariance"] for p, it in zip(pi, bank))
    C, B = cov[:L, :L], cov[L:, :L]
    A = np.linalg.solve(C, B.T).T
    return A, cov


def component(cov, name="component"):
    """Same dict layout as pattern_bank() for an arbitrary 24x24 covariance."""
    cov = np.asarray(cov, dtype=float)
    cov = 0.5 * (cov + cov.T)
    chol = np.linalg.cholesky(cov)
    C, B, V = cov[:L, :L], cov[L:, :L], cov[L:, L:]
    factor = cho_factor(C, lower=True)
    A = cho_solve(factor, B.T).T
    S = V - A @ B.T
    return dict(name=name, covariance=cov, chol=chol, C=C, A=A, S=S,
                precision=cho_solve(factor, np.eye(L)),
                logdet=2 * np.log(np.diag(factor[0])).sum())


def gaussian_windows(cov, n, rng):
    chol = np.linalg.cholesky(0.5 * (cov + cov.T))
    return rng.normal(size=(n, cov.shape[0])) @ chol.T


def best_linear_from_cov(cov):
    """A = Sigma_yx Sigma_xx^{-1} (zero-mean best linear / Gaussian cond. mean)."""
    C, B = cov[:L, :L], cov[L:, :L]
    return np.linalg.solve(C, B.T).T


# Kernels used for out-of-bank mechanisms -------------------------------------
def k_ar(phi):
    return np.sign(phi) ** np.abs(LAG).astype(int) * np.abs(phi) ** np.abs(LAG) if phi < 0 \
        else phi ** np.abs(LAG)


def k_cos(period):
    return np.cos(2 * np.pi * LAG / period)


def k_trend(c0=0.6, c1=0.4):
    ts = T / (L - 1)
    return c0 + c1 * np.outer(ts, ts)


def k_rw(q, v0=1.0):
    s = T - T[0]                     # 0..23 steps since window start
    return v0 + q * np.minimum(s[:, None], s[None, :])


def noise(var=NOISE):
    return var * np.eye(len(T))


# ----------------------------------------------------------------------------
# Predictors
# ----------------------------------------------------------------------------
def pred_zero(X):
    return np.zeros((len(X), M))


def pred_last(X):
    return np.repeat(X[:, -1:], M, axis=1)


def pred_mean(X):
    return np.repeat(X.mean(axis=1, keepdims=True), M, axis=1)


def pred_seasonal(X, s):
    """Seasonal naive with period s (needs s <= history length)."""
    Lh = X.shape[1]
    if s > Lh:
        raise ValueError(f"seasonal period {s} exceeds history length {Lh}")
    h = np.arange(1, M + 1)
    idx = Lh - 1 + h - s * np.ceil(h / s).astype(int)
    return X[:, idx]


def pred_drift(X):
    """OLS straight line through the history, extrapolated."""
    Lh = X.shape[1]
    t = np.arange(Lh, dtype=float)
    tc = t - t.mean()
    slope = (X - X.mean(1, keepdims=True)) @ tc / (tc @ tc)
    tf = np.arange(Lh, Lh + M, dtype=float) - t.mean()
    return X.mean(1, keepdims=True) + slope[:, None] * tf[None, :]


def pred_local_ar(X, p, ridge=1e-8):
    """Per-window AR(p) with intercept fitted by OLS on the history, iterated."""
    N, Lh = X.shape
    rows = Lh - p
    D = np.ones((N, rows, p + 1))
    for j in range(1, p + 1):
        D[:, :, j] = X[:, p - j:Lh - j]
    target = X[:, p:]
    G = np.einsum("nri,nrj->nij", D, D) + ridge * np.eye(p + 1)
    g = np.einsum("nri,nr->ni", D, target)
    beta = np.linalg.solve(G, g[..., None])[..., 0]
    buf = np.concatenate([X, np.zeros((N, M))], axis=1)
    for h in range(M):
        t = Lh + h
        val = beta[:, 0].copy()
        for j in range(1, p + 1):
            val += beta[:, j] * buf[:, t - j]
        buf[:, t] = val
    return buf[:, Lh:]


def bank_bayes(X, bank, pi):
    mean, var, W, experts = bayes_prediction(X, bank, pi)
    return mean, var, W, experts


def ls_equivariant(X, bank, pi, tiny=1e-300):
    """Location-scale equivariant Bayes predictor for the bank (steelman).

    Model: window = a*1 + s*Z, Z ~ N(0, Sigma_k), improper prior da ds/s
    (right Haar measure of the affine group). Integrating a and s out:
      w_k(x) ∝ pi_k |C_k|^{-1/2} (1'P_k 1)^{-1/2} Q_k(x)^{-(L-1)/2},
      Q_k(x) = x'P_k x - (1'P_k x)^2 / (1'P_k 1),
      E[y | x, k] = A_k x + a_hat_k(x) (1_M - A_k 1_L),  a_hat_k = 1'P_k x / 1'P_k 1.
    Exactly equivariant: m(alpha x + beta 1) = alpha m(x) + beta 1.
    """
    Lh = X.shape[1]
    one_x, one_y = np.ones(Lh), np.ones(M)
    logits, experts = [], []
    for k, it in enumerate(bank):
        P, A = it["precision"], it["A"]
        P1 = P @ one_x
        s = one_x @ P1
        u = X @ P1
        a_hat = u / s
        Q = np.einsum("ni,ij,nj->n", X, P, X) - u ** 2 / s
        Q = np.maximum(Q, tiny)
        logits.append(np.log(pi[k]) - 0.5 * it["logdet"] - 0.5 * np.log(s)
                      - 0.5 * (Lh - 1) * np.log(Q))
        experts.append(X @ A.T + a_hat[:, None] * (one_y - A @ one_x)[None, :])
    logits = np.stack(logits, axis=1)
    W = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    experts = np.stack(experts, axis=1)
    return np.einsum("nk,nkh->nh", W, experts), W


def revin(X, eps=1e-8):
    """History-only per-window standardisation (ddof=0)."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True)
    sd = np.maximum(sd, eps)
    return (X - mu) / sd, mu, sd


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def row_mse(Y, P):
    return np.mean((Y - P) ** 2, axis=1)


def mse_se(Y, P):
    r = row_mse(Y, P)
    return float(r.mean()), float(r.std(ddof=1) / np.sqrt(len(r)))


def paired(Y, P1, P2):
    """Mean and SE of per-window MSE(P1) - MSE(P2)."""
    d = row_mse(Y, P1) - row_mse(Y, P2)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def post_diag(W, true_k=None):
    K = W.shape[1]
    out = dict(mean_weight=W.mean(0).round(4).tolist(),
               map_freq=(np.bincount(W.argmax(1), minlength=K) / len(W)).round(4).tolist(),
               mean_max_weight=float(W.max(1).mean()),
               frac_max_weight_gt_0p99=float((W.max(1) > 0.99).mean()),
               mean_entropy_nats=float(-(W * np.log(np.clip(W, 1e-300, 1))).sum(1).mean()))
    if true_k is not None:
        out["map_accuracy"] = float((W.argmax(1) == true_k).mean())
        out["mean_weight_on_true"] = float(W[:, true_k].mean())
    return out


def fmt(m, s, w=8):
    return f"{m:{w}.4f}±{s:.4f}"
