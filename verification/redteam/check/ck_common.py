"""Independent helpers for the adversarial check of verification/redteam.

Written from scratch; imports ONLY the prototype (original/closed_form_pipeline.py),
never the verifier's common.py, so that baselines/generators are re-implemented.
No randomness here except through an explicitly passed numpy Generator.
"""
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
sys.dont_write_bytecode = True          # never write .pyc next to the prototype

from pathlib import Path  # noqa: E402

CHECK = Path(__file__).resolve().parent            # .../verification/redteam/check
REPO = CHECK.parents[2]                            # .../ts-forecasting
sys.path.insert(0, str(REPO / "original"))

import numpy as np  # noqa: E402
from scipy.linalg import cho_factor, cho_solve  # noqa: E402

from closed_form_pipeline import pattern_bank, bayes_prediction, posterior, sample  # noqa: E402,F401

L, M, NOISE = 16, 8, 0.1
TT = np.arange(-L + 1, M + 1, dtype=float)          # t = -15..8 (24 points)
DT = TT[:, None] - TT[None, :]
NAMES = ["white", "AR+", "AR-", "per8", "locper", "RBF3", "trend"]


def bank_and_pi():
    bank = pattern_bank(L, M, NOISE)
    return bank, np.full(len(bank), 1.0 / len(bank))


def gauss_component(cov):
    """Conditional-Gaussian quantities for an arbitrary 24x24 covariance (zero mean)."""
    cov = 0.5 * (cov + cov.T)
    C, B, D = cov[:L, :L], cov[L:, :L], cov[L:, L:]
    f = cho_factor(C, lower=True)
    A = cho_solve(f, B.T).T
    S = D - A @ B.T
    return dict(cov=cov, C=C, B=B, D=D, A=A, S=S, chol=np.linalg.cholesky(cov),
                precision=cho_solve(f, np.eye(L)), logdet=2 * np.log(np.diag(f[0])).sum())


def draw(cov, n, rng):
    return rng.standard_normal((n, cov.shape[0])) @ np.linalg.cholesky(0.5 * (cov + cov.T)).T


# --- kernels (re-implemented) --------------------------------------------------
def ker_ar(phi):
    a = np.abs(DT).astype(int)
    return np.power(float(phi), a)          # works for negative phi with integer lags


def ker_cos(period):
    return np.cos(2 * np.pi * DT / period)


def ker_rbf(ell):
    return np.exp(-DT ** 2 / (2.0 * ell ** 2))


def ker_trend(c0=0.6, c1=0.4, Lctx=L):
    ts = TT / (Lctx - 1)
    return c0 + c1 * np.outer(ts, ts)


def ker_rw(q, v0=1.0):
    s = TT - TT[0]
    return v0 + q * np.minimum(s[:, None], s[None, :])


def nz(var=NOISE):
    return var * np.eye(len(TT))


# --- baselines (re-implemented) --------------------------------------------------
def f_zero(X):
    return np.zeros((len(X), M))


def f_last(X):
    return np.tile(X[:, -1:], (1, M))


def f_mean(X):
    return np.tile(X.mean(1, keepdims=True), (1, M))


def f_drift(X):
    n, Lh = X.shape
    t = np.arange(Lh, dtype=float)
    D = np.column_stack([np.ones(Lh), t])
    coef = np.linalg.lstsq(D, X.T, rcond=None)[0]            # 2 x n
    tf = np.arange(Lh, Lh + M, dtype=float)
    return (coef[0][:, None] + coef[1][:, None] * tf[None, :])


def f_seasonal(X, period):
    """y_{T+h} = x_{T+h-period*ceil(h/period)}; needs period <= history length."""
    Lh = X.shape[1]
    assert period <= Lh
    idx = [Lh - 1 + h - period * int(np.ceil(h / period)) for h in range(1, M + 1)]
    return X[:, idx]


def f_local_ar(X, p, ridge=1e-10):
    """Per-window AR(p)+intercept fitted by least squares on the history, iterated forward."""
    n, Lh = X.shape
    rows = Lh - p
    Z = np.empty((n, rows, p + 1))
    Z[:, :, 0] = 1.0
    for j in range(1, p + 1):
        Z[:, :, j] = X[:, p - j:Lh - j]
    tgt = X[:, p:]
    G = np.einsum("nri,nrj->nij", Z, Z) + ridge * np.eye(p + 1)[None]
    beta = np.linalg.solve(G, np.einsum("nri,nr->ni", Z, tgt)[..., None])[..., 0]
    hist = list(X.T)                                          # list of columns
    out = []
    for _ in range(M):
        v = beta[:, 0].copy()
        for j in range(1, p + 1):
            v = v + beta[:, j] * hist[-j]
        hist.append(v)
        out.append(v)
    return np.column_stack(out)


# --- statistics -------------------------------------------------------------------
def rowloss(Y, P):
    return ((Y - P) ** 2).mean(1)


def mean_se(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def paired(Y, P1, P2):
    return mean_se(rowloss(Y, P1) - rowloss(Y, P2))


def block_se(v, block):
    nb = len(v) // block
    bm = np.asarray(v[:nb * block]).reshape(nb, block).mean(1)
    return float(bm.std(ddof=1) / np.sqrt(nb)), nb
