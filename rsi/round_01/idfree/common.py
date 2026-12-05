"""Shared utilities for RSI round 1, item I1 ("idfree"): remove privileged mechanism-ID supervision.

Contents
- prototype prior (K=7 zero-mean Gaussian mechanisms, L=16, M=8) imported from original/closed_form_pipeline.py
- deterministic data streams: ONE test set (200k windows), one validation set (50k windows, used only for
  model-selection decisions such as MLP hyper-parameters and which methods go to 96k), and three training
  streams (seeds 0,1,2) of 96k windows each; the 24k training sets are the first 24k rows of those streams
- exact Bayes predictor m(x) on the test set and the paired evaluation (MSE - Bayes MSE with paired SE,
  and E||g-m||^2/M)
- the quadratic-feature softmax-gated mixture of affine experts ("QMoE") with analytic gradients for
  end-to-end MSE training, gate-only MSE training, and conversion of a Gaussian mixture into its
  Gaussian-mixture-regression (GMR) predictor in exactly the same architecture.

Nothing in this module fits or selects on the test set.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import sys
import json
import time

import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

ROOT = "/home/user/ts-forecasting"
sys.path.insert(0, os.path.join(ROOT, "original"))
from closed_form_pipeline import (pattern_bank, sample, posterior, bayes_prediction,  # noqa: E402
                                  quadratic_features, train_gate, fit_linear,
                                  exact_gate_coefficients)

OUT = os.path.join(ROOT, "rsi", "round_01", "idfree")
RES = os.path.join(OUT, "results")
PAR = os.path.join(OUT, "params")
L, M = 16, 8
BANK = pattern_bank(L, M)
KT = len(BANK)
PI = np.full(KT, 1.0 / KT)
NAMES = [b["name"] for b in BANK]
QIDX = np.triu_indices(L)
NQ = len(QIDX[0])                       # 136 quadratic monomials
N_TEST = 200_000
N_VAL = 50_000
N_TRAIN_MAX = 96_000
TEST_ENTROPY = 2026120501
VAL_ENTROPY = 2026120502
TRAIN_ENTROPY = 2026120503
TRAIN_SEEDS = (0, 1, 2)


# ----------------------------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------------------------
def make_set(entropy, n, key=None):
    ss = np.random.SeedSequence(entropy if key is None else [entropy, key])
    Z, ids = sample(BANK, PI, n, np.random.default_rng(ss))
    return np.ascontiguousarray(Z[:, :L]), np.ascontiguousarray(Z[:, L:]), ids


def train_set(seed, n):
    """First n rows of training stream `seed` (rows are i.i.d., so any prefix is an i.i.d. sample)."""
    assert n <= N_TRAIN_MAX
    X, Y, ids = make_set(TRAIN_ENTROPY, N_TRAIN_MAX, seed)
    return X[:n].copy(), Y[:n].copy(), ids[:n].copy()


class EvalSet:
    """A fixed evaluation set with the exact Bayes predictor attached."""

    def __init__(self, entropy, n):
        self.X, self.Y, self.ids = make_set(entropy, n)
        self.n = n
        ms, ws = [], []
        for s in range(0, n, 50_000):
            m, _, w, _ = bayes_prediction(self.X[s:s + 50_000], BANK, PI)
            ms.append(m)
            ws.append(w)
        self.m = np.concatenate(ms)
        self.w = np.concatenate(ws)
        self.loss_bayes = np.mean((self.Y - self.m) ** 2, axis=1)


_CACHE = {}


def test_set():
    if "test" not in _CACHE:
        _CACHE["test"] = EvalSet(TEST_ENTROPY, N_TEST)
    return _CACHE["test"]


def val_set():
    if "val" not in _CACHE:
        _CACHE["val"] = EvalSet(VAL_ENTROPY, N_VAL)
    return _CACHE["val"]


def evaluate(g, T, by_mechanism=True):
    """Paired evaluation of predictions g (n x M) on evaluation set T.

    excess = mean_i [ ||y_i-g_i||^2 - ||y_i-m_i||^2 ]/M  with the paired SE of the per-window difference;
    approx = mean_i ||g_i - m_i||^2 / M  (same population mean as `excess` by orthogonality, lower variance).
    """
    loss = np.mean((T.Y - g) ** 2, axis=1)
    diff = loss - T.loss_bayes
    appr = np.mean((g - T.m) ** 2, axis=1)
    n = len(diff)
    out = dict(n=int(n),
               mse=float(loss.mean()), mse_se=float(loss.std(ddof=1) / np.sqrt(n)),
               bayes_mse=float(T.loss_bayes.mean()),
               excess=float(diff.mean()), excess_se=float(diff.std(ddof=1) / np.sqrt(n)),
               approx=float(appr.mean()), approx_se=float(appr.std(ddof=1) / np.sqrt(n)))
    if by_mechanism:
        out["approx_by_mechanism"] = {NAMES[k]: float(appr[T.ids == k].mean()) for k in range(KT)}
    return out


def paired_diff(g1, g2, T):
    """Paired comparison of two forecasters on T: mean of per-window loss(g1)-loss(g2) and its SE."""
    d = np.mean((T.Y - g1) ** 2, axis=1) - np.mean((T.Y - g2) ** 2, axis=1)
    a = np.mean((g1 - T.m) ** 2, axis=1) - np.mean((g2 - T.m) ** 2, axis=1)
    n = len(d)
    return dict(loss_diff=float(d.mean()), loss_diff_se=float(d.std(ddof=1) / np.sqrt(n)),
                approx_diff=float(a.mean()), approx_diff_se=float(a.std(ddof=1) / np.sqrt(n)))


# ----------------------------------------------------------------------------------------------
# quadratic-gate mixture of affine experts (QMoE)
# ----------------------------------------------------------------------------------------------
def gate_features(X, linear=True):
    """[1, x (if linear), x_i x_j (i<=j)] -- identical column order to the prototype."""
    F, _ = quadratic_features(X, QIDX)
    if not linear:
        F = np.concatenate((F[:, :1], F[:, 1 + L:]), axis=1)
    return F


def expert_design(X, intercept=True):
    return np.column_stack((np.ones(len(X)), X)) if intercept else X


def moe_predict(X, W, E, linear=True, intercept=True, chunk=50_000, return_q=False):
    """Raw-coordinate QMoE prediction.  W: (F,K) gate on gate_features; E: (K,D,M) experts."""
    out, qs = [], []
    for s in range(0, len(X), chunk):
        Xc = X[s:s + chunk]
        a = gate_features(Xc, linear) @ W
        q = np.exp(a - logsumexp(a, axis=1, keepdims=True))
        H = np.einsum("nd,kdm->nkm", expert_design(Xc, intercept), E)
        out.append(np.einsum("nk,nkm->nm", q, H))
        if return_q:
            qs.append(q)
    g = np.concatenate(out)
    return (g, np.concatenate(qs)) if return_q else g


def n_params_moe(K, linear=True, intercept=True, gauge_fixed=False):
    F = 1 + (L if linear else 0) + NQ
    D = L + (1 if intercept else 0)
    return (F * (K - 1) if gauge_fixed else F * K) + K * D * M


class Standardizer:
    """Affine re-parameterisation of the gate features (column 0 is the constant)."""

    def __init__(self, F):
        self.mu = F.mean(axis=0)
        self.sd = F.std(axis=0)
        self.mu[0], self.sd[0] = 0.0, 1.0
        self.sd[self.sd < 1e-12] = 1.0

    def apply(self, F):
        return (F - self.mu) / self.sd

    def to_raw(self, Ws):
        Wr = Ws / self.sd[:, None]
        Wr[0] = Ws[0] - (self.mu[1:, None] * Ws[1:] / self.sd[1:, None]).sum(axis=0)
        return Wr

    def to_std(self, Wr):
        Ws = Wr * self.sd[:, None]
        Ws[0] = Wr[0] + (self.mu[1:, None] * Wr[1:]).sum(axis=0)
        return Ws


def moe_objective(Fs, D, Y, K, lam=1e-8, E_fixed=None, gauge_fix=False):
    """MSE objective J = sum ||g-y||^2/(n M) + lam/2 ||W[1:]||^2 and its analytic gradient.

    Fs: standardized gate features (n,F); D: expert design (n,Dd); Y: (n,M).
    Parameters theta = [W.ravel(), E.ravel()] (or only W if E_fixed is given).
    gauge_fix=True keeps the last gate column at zero (removes the softmax shift redundancy).
    """
    n, Fd = Fs.shape
    Dd = D.shape[1]
    Kw = K - 1 if gauge_fix else K
    nW = Fd * Kw

    def unpack(theta):
        Wf = theta[:nW].reshape(Fd, Kw)
        W = np.concatenate((Wf, np.zeros((Fd, 1))), axis=1) if gauge_fix else Wf
        E = E_fixed if E_fixed is not None else theta[nW:].reshape(K, Dd, M)
        return W, E

    def f(theta):
        W, E = unpack(theta)
        a = Fs @ W
        a -= a.max(axis=1, keepdims=True)
        q = np.exp(a)
        q /= q.sum(axis=1, keepdims=True)
        H = (D @ E.transpose(1, 0, 2).reshape(Dd, K * M)).reshape(n, K, M)
        g = np.einsum("nk,nkm->nm", q, H)
        r = g - Y
        J = float((r * r).sum() / (n * M) + 0.5 * lam * (W[1:] ** 2).sum())
        G = (2.0 / (n * M)) * r
        s = np.einsum("nkm,nm->nk", H, G)
        da = q * (s - (q * s).sum(axis=1, keepdims=True))
        dW = Fs.T @ da
        dW[1:] += lam * W[1:]
        if gauge_fix:
            dW = dW[:, :Kw]
        if E_fixed is not None:
            return J, dW.ravel()
        dE = (D.T @ (q[:, :, None] * G[:, None, :]).reshape(n, K * M)).reshape(Dd, K, M).transpose(1, 0, 2)
        return J, np.concatenate((dW.ravel(), dE.ravel()))

    return f, unpack, nW


def fd_check(f, theta, rng, n_dirs=3, eps=1e-6):
    """Central finite-difference check of directional derivatives; returns max relative error."""
    J, g = f(theta)
    errs = []
    for _ in range(n_dirs):
        d = rng.normal(size=theta.shape)
        d /= np.linalg.norm(d)
        fd = (f(theta + eps * d)[0] - f(theta - eps * d)[0]) / (2 * eps)
        an = float(g @ d)
        errs.append(abs(fd - an) / max(1e-12, abs(fd) + abs(an)))
    return float(max(errs))


def fd_check_coords(f, theta, rng, n_coords=6, eps=1e-6):
    J, g = f(theta)
    idx = rng.choice(len(theta), size=n_coords, replace=False)
    errs = []
    for i in idx:
        e = np.zeros_like(theta)
        e[i] = eps
        fd = (f(theta + e)[0] - f(theta - e)[0]) / (2 * eps)
        errs.append(abs(fd - g[i]) / max(1e-10, abs(fd) + abs(g[i])))
    return float(max(errs))


def lbfgs(f, theta0, maxiter=3000, ftol=1e-12, gtol=1e-9, maxcor=20):
    t0 = time.time()
    res = minimize(f, theta0, jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=int(1.25 * maxiter) + 10,
                                ftol=ftol, gtol=gtol, maxcor=maxcor))
    info = dict(success=bool(res.success), message=str(res.message), nit=int(res.nit),
                nfev=int(res.nfev), fun=float(res.fun),
                grad_max_abs=float(np.max(np.abs(res.jac))), seconds=round(time.time() - t0, 1))
    return res.x, info


# ----------------------------------------------------------------------------------------------
# Gaussian mixture -> GMR predictor in QMoE coordinates
# ----------------------------------------------------------------------------------------------
def gmr_params(weights, means, covs, linear=True, intercept=True):
    """Exact GMR predictor of a joint Gaussian mixture on z=[x;y] in raw QMoE coordinates.

    gate logit_k(x) = log pi_k - 1/2 log|Sxx_k| - 1/2 (x-mx_k)' Sxx_k^{-1} (x-mx_k)
    expert_k(x)     = my_k + Syx_k Sxx_k^{-1} (x - mx_k)
    With linear=False / intercept=False the means must be zero (checked).
    """
    K = len(weights)
    F = 1 + (L if linear else 0) + NQ
    W = np.zeros((F, K))
    E = np.zeros((K, L + (1 if intercept else 0), M))
    for k in range(K):
        mx, my = means[k][:L], means[k][L:]
        Sxx, Syx = covs[k][:L, :L], covs[k][L:, :L]
        P = np.linalg.inv(Sxx)
        P = 0.5 * (P + P.T)
        A = Syx @ P
        logdet = np.linalg.slogdet(Sxx)[1]
        quad = np.where(QIDX[0] == QIDX[1], -0.5 * P[QIDX], -P[QIDX])
        if linear:
            W[0, k] = np.log(weights[k]) - 0.5 * logdet - 0.5 * mx @ P @ mx
            W[1:1 + L, k] = P @ mx
            W[1 + L:, k] = quad
        else:
            assert np.allclose(mx, 0)
            W[0, k] = np.log(weights[k]) - 0.5 * logdet
            W[1:, k] = quad
        if intercept:
            E[k, 0] = my - A @ mx
            E[k, 1:] = A.T
        else:
            assert np.allclose(my, 0) and np.allclose(mx, 0)
            E[k] = A.T
    return W, E


def true_moe_params(linear=True, intercept=True):
    """Exact Bayes predictor of the prototype prior in QMoE coordinates."""
    covs = np.stack([b["covariance"] for b in BANK])
    return gmr_params(PI, np.zeros((KT, L + M)), covs, linear=linear, intercept=intercept)


# ----------------------------------------------------------------------------------------------
# misc
# ----------------------------------------------------------------------------------------------
def save_json(obj, path):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def load_json(path):
    with open(path) as fh:
        return json.load(fh)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)
