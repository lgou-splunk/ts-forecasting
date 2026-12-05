"""Independent verification utilities for round-1 item I1 (idfree).

Written from scratch by the verifier: own bank construction (cross-checked against the prototype), own sampler with
seeds disjoint from the implementer's, own exact Bayes predictor, own GMR predictor, own paired evaluation.
The implementer's common.py is NOT imported.  The prototype module is imported only for (i) the cross-check of the
bank and (ii) the document's own CE-gate trainer train_gate (method (a) must be the document's recipe).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import sys
import json
import time
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import solve_triangular

ROOT = "/home/user/ts-forecasting"
VDIR = os.path.join(ROOT, "rsi", "round_01", "idfree", "verify")
VRES = os.path.join(VDIR, "results")
VPAR = os.path.join(VDIR, "params")
L, M = 16, 8
D = L + M
NOISE = 0.1
JIT = 1e-10
# verifier seeds: disjoint from the implementer's (2026120501-3)
V_TEST_ENTROPY = 31415926
V_VAL_ENTROPY = 27182818
V_TRAIN_ENTROPY = 16180339
N_TEST = 250_000
N_VAL = 50_000
N_TRAIN_MAX = 96_000


def my_kernels():
    t = np.arange(-L + 1, M + 1, dtype=float)
    lag = t[:, None] - t[None, :]
    ts = t / 15.0
    per = np.cos(2 * np.pi * lag / 8.0)
    ks = [("white", np.eye(D)),
          ("AR_pos", 0.85 ** np.abs(lag)),
          ("AR_neg", np.where(np.abs(lag).astype(int) % 2 == 0, 1.0, -1.0) * 0.85 ** np.abs(lag)),
          ("periodic", per),
          ("local_periodic", per * np.exp(-lag ** 2 / (2 * 144.0))),
          ("RBF", np.exp(-lag ** 2 / 18.0)),
          ("trend", 0.6 + 0.4 * np.outer(ts, ts))]
    return [(n, k + (NOISE + JIT) * np.eye(D)) for n, k in ks]


KER = my_kernels()
NAMES = [n for n, _ in KER]
K0 = len(KER)
PI = np.full(K0, 1.0 / K0)
COV = np.stack([c for _, c in KER])
CHOL = np.linalg.cholesky(COV)


def comp_parts(cov):
    Cxx, Cyx, Cyy = cov[:L, :L], cov[L:, :L], cov[L:, L:]
    Lx = np.linalg.cholesky(Cxx)
    A = np.linalg.solve(Cxx, Cyx.T).T
    S = Cyy - A @ Cyx.T
    return dict(Lx=Lx, A=A, S=S, logdet=2 * np.log(np.diag(Lx)).sum(), mx=np.zeros(L), my=np.zeros(M))


PARTS = [comp_parts(c) for c in COV]


def sample(n, ss):
    rng = np.random.default_rng(ss)
    ids = rng.choice(K0, size=n, p=PI)
    Z = np.empty((n, D))
    for k in range(K0):
        r = np.flatnonzero(ids == k)
        Z[r] = rng.standard_normal((len(r), D)) @ CHOL[k].T
    return Z, ids


def make_set(entropy, n, key=None):
    ss = np.random.SeedSequence(entropy if key is None else [entropy, key])
    Z, ids = sample(n, ss)
    return np.ascontiguousarray(Z[:, :L]), np.ascontiguousarray(Z[:, L:]), ids


def train_set(seed, n):
    X, Y, ids = make_set(V_TRAIN_ENTROPY, N_TRAIN_MAX, seed)
    return X[:n].copy(), Y[:n].copy(), ids[:n].copy()


def gauss_logpdf_x(X, part):
    r = solve_triangular(part["Lx"], (X - part["mx"]).T, lower=True)
    return -0.5 * part["logdet"] - 0.5 * (r * r).sum(0) - 0.5 * L * np.log(2 * np.pi)


def bayes(X, parts=PARTS, weights=PI):
    """Exact posterior w(x), experts h_k(x) and Bayes mean m(x) for a Gaussian mixture on [x;y]."""
    lw = np.stack([np.log(weights[k]) + gauss_logpdf_x(X, p) for k, p in enumerate(parts)], axis=1)
    w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
    h = np.stack([p["my"] + (X - p["mx"]) @ p["A"].T for p in parts], axis=1)
    m = np.einsum("nk,nkm->nm", w, h)
    return m, w, h


def gmr_parts(weights, means, covs):
    parts = []
    for k in range(len(weights)):
        c = covs[k]
        Cxx, Cyx, Cyy = c[:L, :L], c[L:, :L], c[L:, L:]
        Lx = np.linalg.cholesky(Cxx)
        A = np.linalg.solve(Cxx, Cyx.T).T
        parts.append(dict(Lx=Lx, A=A, S=Cyy - A @ Cyx.T, logdet=2 * np.log(np.diag(Lx)).sum(),
                          mx=means[k][:L].copy(), my=means[k][L:].copy()))
    return parts


def gmr_predict(X, weights, means, covs, chunk=50_000):
    parts = gmr_parts(weights, means, covs)
    out = []
    for s in range(0, len(X), chunk):
        out.append(bayes(X[s:s + chunk], parts, np.asarray(weights))[0])
    return np.concatenate(out)


class EvalSet:
    def __init__(self, entropy, n):
        self.X, self.Y, self.ids = make_set(entropy, n)
        ms, ws = [], []
        for s in range(0, n, 50_000):
            m, w, _ = bayes(self.X[s:s + 50_000])
            ms.append(m)
            ws.append(w)
        self.m = np.concatenate(ms)
        self.w = np.concatenate(ws)
        self.lb = np.mean((self.Y - self.m) ** 2, axis=1)
        self.n = n


_C = {}


def test_set():
    if "t" not in _C:
        _C["t"] = EvalSet(V_TEST_ENTROPY, N_TEST)
    return _C["t"]


def val_set():
    if "v" not in _C:
        _C["v"] = EvalSet(V_VAL_ENTROPY, N_VAL)
    return _C["v"]


def evaluate(g, T):
    lo = np.mean((T.Y - g) ** 2, axis=1)
    d = lo - T.lb
    a = np.mean((g - T.m) ** 2, axis=1)
    n = len(d)
    return dict(mse=float(lo.mean()), excess=float(d.mean()), excess_se=float(d.std(ddof=1) / np.sqrt(n)),
                approx=float(a.mean()), approx_se=float(a.std(ddof=1) / np.sqrt(n)))


def paired(g1, g2, T):
    d = np.mean((T.Y - g1) ** 2, 1) - np.mean((T.Y - g2) ** 2, 1)
    a = np.mean((g1 - T.m) ** 2, 1) - np.mean((g2 - T.m) ** 2, 1)
    n = len(d)
    return dict(dmse=float(d.mean()), dmse_se=float(d.std(ddof=1) / np.sqrt(n)),
                dapprox=float(a.mean()), dapprox_se=float(a.std(ddof=1) / np.sqrt(n)))


# quadratic features in the prototype's column order [1, x, x_i x_j (i<=j)]
QI = np.triu_indices(L)


def qfeat(X, linear=True):
    cols = [np.ones((len(X), 1))]
    if linear:
        cols.append(X)
    cols.append(X[:, QI[0]] * X[:, QI[1]])
    return np.concatenate(cols, axis=1)


def softmax(a):
    a = a - a.max(axis=1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=1, keepdims=True)


def save_json(obj, name):
    with open(os.path.join(VRES, name), "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def crosscheck_prototype():
    sys.path.insert(0, os.path.join(ROOT, "original"))
    from closed_form_pipeline import pattern_bank, bayes_prediction
    bank = pattern_bank(L, M)
    err_cov = max(float(np.abs(b["covariance"] - c).max()) for b, (_, c) in zip(bank, KER))
    X, _, _ = make_set(123, 5000)
    m_p = bayes_prediction(X, bank, PI)[0]
    m_v = bayes(X)[0]
    return dict(max_abs_cov_diff=err_cov, max_abs_bayes_mean_diff=float(np.abs(m_p - m_v).max()))


if __name__ == "__main__":
    print(crosscheck_prototype())
