"""Shared helpers for the ADVERSARIAL CHECK of verification/code_stats.

Independent of the verifier's common.py: own seeds, own test sets, own estimators.
The prototype functions are imported (never modified) from original/closed_form_pipeline.py.

Seeding (all derived from CHECK_ROOT; none of these streams is used by the verifier,
whose root entropy is 271828182845, nor by the document, whose seed is 20261204):
  (10,)        independent mixture test set (N_TEST trajectories)
  (11,)        independent white-only test set
  (12, n, r)   OLS-only replicate r at training size n (linear student + experts)
  (13, r)      gate+experts training replicate r at n = 24,000
  (14, j)      SE-calibration test set j (20k each)
  (15, n)      ID-free MLP baseline training set of size n
"""
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = os.environ.get(_k, "2")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True  # never write .pyc into original/

import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
REPO = Path("/home/user/ts-forecasting")
sys.path.insert(0, str(REPO / "original"))
import closed_form_pipeline as cfp  # noqa: E402

L, H = 16, 8
CHECK_ROOT = 314159265358979
DOC_SEED = 20261204
N_TEST = 200_000
LOGS = HERE / "logs"
RESULTS = HERE / "results"
MODELS = HERE / "models"
for _d in (LOGS, RESULTS, MODELS):
    _d.mkdir(exist_ok=True)

BANK = cfp.pattern_bank(L, H)
K = len(BANK)
PI = np.full(K, 1.0 / K)
NAMES = [b["name"] for b in BANK]
VERIFIER = REPO / "verification" / "code_stats"


def ss(*key):
    return np.random.SeedSequence(CHECK_ROOT, spawn_key=tuple(int(k) for k in key))


def mixture_moments():
    cov = sum(p * it["covariance"] for p, it in zip(PI, BANK))
    C, B, D = cov[:L, :L], cov[L:, :L], cov[L:, L:]
    A = np.linalg.solve(C, B.T).T
    return dict(cov=cov, C=C, B=B, D=D, A=A, R0=float(np.trace(D) / H),
                Rlin=float(np.trace(D - A @ B.T) / H),
                Roracle=float(sum(p * np.trace(it["S"]) / H for p, it in zip(PI, BANK))))


MOM = mixture_moments()


def log_posterior(X):
    """Independent log-space posterior via Cholesky solves (does NOT use bank['precision'])."""
    cols = []
    for k, it in enumerate(BANK):
        Lc = np.linalg.cholesky(it["covariance"][:L, :L])
        z = np.linalg.solve(Lc, X.T)  # L^{-1} x
        cols.append(np.log(PI[k]) - np.log(np.diag(Lc)).sum() - 0.5 * np.sum(z * z, axis=0))
    lg = np.stack(cols, axis=1)
    return lg - logsumexp(lg, axis=1, keepdims=True)


def mean_se(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def fmt(ms, d=5):
    return f"{ms[0]:.{d}f} +- {ms[1]:.{d}f}"


class Test:
    def __init__(self, n=N_TEST, key=(10,)):
        t0 = time.time()
        traj, lab = cfp.sample(BANK, PI, n, np.random.default_rng(ss(*key)))
        self.n, self.lab = n, lab
        self.X, self.Y = traj[:, :L].copy(), traj[:, L:].copy()
        self.logw = log_posterior(self.X)
        self.w = np.exp(self.logw)
        self.experts = np.stack([self.X @ it["A"].T for it in BANK], axis=1)  # (n,K,H)
        self.m = np.einsum("nk,nkh->nh", self.w, self.experts)
        within = self.w @ np.stack([np.diag(it["S"]) for it in BANK])
        between = np.einsum("nk,nkh->nh", self.w, (self.experts - self.m[:, None, :]) ** 2)
        self.V = within + between
        self.oracle = self.experts[np.arange(n), lab]
        self.aug = np.column_stack((np.ones(n), self.X))
        self.loss_m = self.loss(self.m)
        self.loss_or = self.loss(self.oracle)
        self.seconds = time.time() - t0
        self._F = None

    def loss(self, P):
        return np.mean((self.Y - P) ** 2, axis=1)

    @property
    def F(self):
        if self._F is None:
            self._F, _ = cfp.quadratic_features(self.X)
        return self._F

    def student(self, gate, experts):
        lg = self.F @ gate
        logq = lg - logsumexp(lg, axis=1, keepdims=True)
        q = np.exp(logq)
        ex = np.einsum("ni,kih->nkh", self.aug, experts)
        return logq, q, ex, np.einsum("nk,nkh->nh", q, ex)


def doc_artifact():
    with np.load(REPO / "original" / "artifacts" / "trained_model.npz") as z:
        return dict(gate=z["gate"].copy(), experts=z["experts"].copy(), linear=z["linear"].copy())


def env():
    import platform
    import scipy
    d = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
             blas_threads=os.environ.get("OPENBLAS_NUM_THREADS"), nproc=os.cpu_count())
    try:
        d["load_avg"] = os.getloadavg()
    except OSError:
        pass
    return d


def dump(name, obj):
    (RESULTS / name).write_text(json.dumps(obj, indent=1, default=float))
