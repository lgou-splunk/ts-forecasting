"""Shared helpers for the code_stats verification (independent driver).

Imports the prototype functions verbatim from original/closed_form_pipeline.py
(never modified) and builds ONE large common test set so that every predictor
is evaluated on the same trajectories (paired comparisons).

Seeding: every random stream is derived from ROOT_ENTROPY with an explicit
SeedSequence spawn_key, so streams are independent and re-runnable:
  (0,)          common test set
  (1, n, s)     training set of size n, replicate s
  (2,)          extra white-only test set (hallucination check)
"""
import os
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = os.environ.get(_k, "2")
sys.dont_write_bytecode = True  # do not write .pyc into original/

import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "original"))
import closed_form_pipeline as cfp  # noqa: E402

L, H = 16, 8
ROOT_ENTROPY = 271828182845
N_TEST = 250_000
DOC_SEED = 20261204
MODELS = HERE / "models"
LOGS = HERE / "logs"
RESULTS = HERE / "results"
for _d in (MODELS, LOGS, RESULTS):
    _d.mkdir(exist_ok=True)

BANK = cfp.pattern_bank(L, H)
K = len(BANK)
PI = np.full(K, 1.0 / K)
NAMES = [b["name"] for b in BANK]


def seed_seq(*key):
    return np.random.SeedSequence(ROOT_ENTROPY, spawn_key=tuple(int(k) for k in key))


def mixture_moments(bank=BANK, pi=PI):
    cov = sum(p * item["covariance"] for p, item in zip(pi, bank))
    C, B, D = cov[:L, :L], cov[L:, :L], cov[L:, L:]
    A = np.linalg.solve(C, B.T).T
    return dict(cov=cov, C=C, B=B, D=D, A=A,
                R0=float(np.trace(D) / H),
                Rlin=float(np.trace(D - A @ B.T) / H),
                Roracle=float(sum(p * np.trace(it["S"]) / H for p, it in zip(pi, bank))))


def linear_excess_formula(theta, mom):
    """Section 7.1: R(g_hat) - R_lin = (||d||^2 + tr[(Ahat-A) C (Ahat-A)^T]) / M (zero means)."""
    dA = theta[1:].T - mom["A"]
    return float((np.square(theta[0]).sum() + np.trace(dA @ mom["C"] @ dA.T)) / H)


def true_log_posterior(X, bank=BANK, pi=PI):
    logits = np.stack([np.log(pi[k]) - 0.5 * it["logdet"]
                       - 0.5 * np.einsum("ni,ij,nj->n", X, it["precision"], X)
                       for k, it in enumerate(bank)], axis=1)
    return logits - logsumexp(logits, axis=1, keepdims=True)


class TestSet:
    """Common test set with all model-free reference predictions cached in memory."""

    def __init__(self, n=N_TEST, key=(0,), bank=BANK, pi=PI):
        t0 = time.time()
        traj, labels = cfp.sample(bank, pi, n, np.random.default_rng(seed_seq(*key)))
        self.n = n
        self.traj = traj
        self.X = traj[:, :L].copy()
        self.Y = traj[:, L:].copy()
        self.labels = labels
        mean, var, w, experts = cfp.bayes_prediction(self.X, bank, pi)
        self.bayes = mean            # m(x)
        self.bayes_var = var         # diag V(x)
        self.w = w                   # true posterior w(x)
        self.logw = true_log_posterior(self.X, bank, pi)
        self.true_experts = experts  # m_k(x) = A_k x, shape (n,K,H)
        self.oracle = experts[np.arange(n), labels]
        self.aug = np.column_stack((np.ones(n), self.X))
        self.mom = mixture_moments(bank, pi)
        self.loss_bayes = np.mean((self.Y - self.bayes) ** 2, axis=1)
        self.loss_oracle = np.mean((self.Y - self.oracle) ** 2, axis=1)
        self._features = None
        self.build_seconds = time.time() - t0

    @property
    def features(self):
        if self._features is None:
            self._features, _ = cfp.quadratic_features(self.X)
        return self._features

    def loss(self, pred):
        return np.mean((self.Y - pred) ** 2, axis=1)


def mean_se(v):
    v = np.asarray(v, dtype=float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def paired(loss_a, loss_b):
    """Mean of loss_a - loss_b with paired SE (same trajectories)."""
    return mean_se(loss_a - loss_b)


def student_parts(ts, model):
    """Gate log-weights, expert predictions, mixture prediction of a saved student."""
    logits = ts.features @ model["gate"]
    logq = logits - logsumexp(logits, axis=1, keepdims=True)
    q = np.exp(logq)
    experts = np.einsum("ni,kih->nkh", ts.aug, model["experts"])
    g = np.einsum("nk,nkh->nh", q, experts)
    return logq, q, experts, g


def kl_w_q(logw, logq):
    w = np.exp(logw)
    return np.sum(np.where(w > 0, w * (logw - logq), 0.0), axis=1)


def train_student(n, ss, max_iter=800):
    """Train exactly as the prototype main() does, on n fresh trajectories."""
    t0 = time.time()
    train, labels = cfp.sample(BANK, PI, n, np.random.default_rng(ss))
    X, Y = train[:, :L], train[:, L:]
    learned_linear = cfp.fit_linear(X, Y)
    features, indices = cfp.quadratic_features(X)
    gate, opt = cfp.train_gate(features, labels, K, max_iter)
    experts = np.stack([cfp.fit_linear(X[labels == k], Y[labels == k]) for k in range(K)])
    # in-sample cross-entropies: student vs exact posterior (training optimism diagnostic)
    logits = features @ gate
    logq = logits - logsumexp(logits, axis=1, keepdims=True)
    logw = true_log_posterior(X)
    ce_student = float(-logq[np.arange(n), labels].mean())
    ce_bayes = float(-logw[np.arange(n), labels].mean())
    opt.update(train_ce_student=ce_student, train_ce_bayes=ce_bayes,
               train_seconds=time.time() - t0,
               class_counts=np.bincount(labels, minlength=K).tolist())
    return dict(gate=gate, experts=experts, linear=learned_linear), opt


def save_model(path, model, opt):
    np.savez_compressed(path, gate=model["gate"], experts=model["experts"],
                        linear=model["linear"], optimizer=json.dumps(opt))


def load_model(path):
    with np.load(path) as z:
        out = dict(gate=z["gate"], experts=z["experts"], linear=z["linear"])
        out["optimizer"] = json.loads(str(z["optimizer"])) if "optimizer" in z else {}
    return out


def env_info():
    import platform
    import scipy
    info = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                threads=os.environ.get("OPENBLAS_NUM_THREADS"), nproc=os.cpu_count())
    try:
        with open("/proc/cpuinfo") as f:
            info["cpu"] = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
        with open("/proc/meminfo") as f:
            info["mem_total"] = next(l.split(":", 1)[1].strip() for l in f if l.startswith("MemTotal"))
    except Exception:
        pass
    return info
