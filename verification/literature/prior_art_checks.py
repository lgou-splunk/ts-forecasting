#!/usr/bin/env python
"""Literature dimension: numerical illustrations that the document's closed-form
chain instantiates standard (prior-art) constructions.

Every number cited in the literature verifier's structured output is printed by
this script (log: prior_art_checks.log). CPU only, fixed seeds.
Run:  . .venv/bin/activate && python verification/literature/prior_art_checks.py

Checks
  A  QDA posterior + Gaussian mixture regression (GMR, Sung 2004 / Ghahramani &
     Jordan 1994) computed with an INDEPENDENT implementation (scikit-learn
     GaussianMixture.predict_proba with the true parameters injected) equals the
     document's w_k(x), m(x), diag V(x) (Sec. 4-5).
  B  Multiple-model adaptive estimation (Magill 1965; Lainiotis 1976): a bank of
     Kalman filters on explicit state-space forms of 5 of the 7 mechanisms gives the
     same log-likelihoods, 8-step predictions and posterior weights as the
     document's Gaussian conditioning (Sec. 3-5).
  C  Parameter/feature counts (153 = 1+L+L(L+1)/2; softmax shift redundancy).
  D  KernelSynth (Chronos, Algorithm 2) is itself a FINITE mixture of zero-mean
     Gaussians; count of kernel programs for J=5.
  E  The fitted-affine-model risk identity (Sec. 7.1) is distribution-free: exact
     check on a discrete, non-Gaussian, non-mixture distribution.
  F  Generative vs discriminative gate (Efron 1975; Ng & Jordan 2001): plug-in QDA
     gate vs the document's ID-supervised logistic gate, paired on one test set.
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import sys

sys.dont_write_bytecode = True  # do not write __pycache__ into original/

import importlib.util
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.mixture import GaussianMixture

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
spec = importlib.util.spec_from_file_location(
    "proto", REPO / "original" / "closed_form_pipeline.py")
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)

L, H = 16, 8
NOISE = 0.1 + 1e-10
SEED = 20261205  # this script's own seed (different from the prototype's)
results = {}


def header(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78)


def environment():
    header("Environment (where this computation runs)")
    mem = "unknown"
    try:
        with open("/proc/meminfo") as fh:
            for line in fh:
                if line.startswith("MemTotal"):
                    mem = line.split(":", 1)[1].strip()
    except OSError:
        pass
    env = dict(python=platform.python_version(), numpy=np.__version__,
               scipy=scipy.__version__, sklearn=sklearn.__version__,
               machine=platform.machine(), system=platform.system(),
               kernel=platform.release(), logical_cpus=os.cpu_count(),
               mem_total=mem, blas_threads=os.environ["OPENBLAS_NUM_THREADS"])
    for k, v in env.items():
        print(f"  {k:14s} {v}")
    results["environment"] = env


def bank_and_prior():
    bank = proto.pattern_bank(L, H)
    pi = np.full(len(bank), 1.0 / len(bank))
    return bank, pi


def draw(bank, pi, n, rng):
    """Independent sampler (own Cholesky), not the prototype's `sample`."""
    K = len(bank)
    z = rng.choice(K, size=n, p=pi)
    out = np.empty((n, L + H))
    for k in range(K):
        idx = np.flatnonzero(z == k)
        chol = np.linalg.cholesky(bank[k]["covariance"])
        out[idx] = rng.standard_normal((len(idx), L + H)) @ chol.T
    return out, z


# --------------------------------------------------------------------------- A
def check_A(bank, pi):
    header("A. QDA posterior + Gaussian mixture regression (independent sklearn GMM)")
    rng = np.random.default_rng(SEED)
    W, _ = draw(bank, pi, 20000, rng)
    X = W[:, :L]
    mean_doc, var_doc, w_doc, _ = proto.bayes_prediction(X, bank, pi)
    K = len(bank)
    Cs = np.stack([b["covariance"][:L, :L] for b in bank])
    gm = GaussianMixture(n_components=K, covariance_type="full")
    gm.weights_ = pi.copy()
    gm.means_ = np.zeros((K, L))
    gm.covariances_ = Cs
    gm.precisions_cholesky_ = np.stack(
        [solve_triangular(np.linalg.cholesky(C), np.eye(L), lower=True).T for C in Cs])
    gm.precisions_ = np.stack([np.linalg.inv(C) for C in Cs])
    gm.n_features_in_ = L
    gm.converged_ = True
    gm.n_iter_ = 0
    gm.lower_bound_ = 0.0
    w_sk = gm.predict_proba(X)
    # GMR (Sung 2004): m_k(x)=S_yx S_xx^{-1} x (zero means); m=sum w_k m_k;
    # Cov = sum w_k (S_k + m_k m_k^T) - m m^T
    mk = []
    Sk = []
    for b in bank:
        S = b["covariance"]
        Sxx, Syx, Syy = S[:L, :L], S[L:, :L], S[L:, L:]
        Ak = np.linalg.solve(Sxx, Syx.T).T
        mk.append(X @ Ak.T)
        Sk.append(Syy - Ak @ Syx.T)
    mk = np.stack(mk, axis=1)  # n,K,H
    m_gmr = np.einsum("nk,nkh->nh", w_sk, mk)
    second = np.einsum("nk,kh->nh", w_sk, np.stack([np.diag(s) for s in Sk])) \
        + np.einsum("nk,nkh->nh", w_sk, mk ** 2)
    v_gmr = second - m_gmr ** 2
    out = dict(n=len(X),
               max_abs_weight_diff=float(np.max(np.abs(w_sk - w_doc))),
               max_abs_mean_diff=float(np.max(np.abs(m_gmr - mean_doc))),
               max_abs_var_diag_diff=float(np.max(np.abs(v_gmr - var_doc))),
               mean_abs_mean=float(np.mean(np.abs(mean_doc))))
    for k, v in out.items():
        print(f"  {k:26s} {v:.3e}" if isinstance(v, float) else f"  {k:26s} {v}")
    results["A_gmr_qda_equivalence"] = out


# --------------------------------------------------------------------------- B
def state_space_models():
    t = np.arange(-L + 1, H + 1, dtype=float)
    omega = 2 * np.pi / 8
    rot = np.array([[np.cos(omega), np.sin(omega)], [-np.sin(omega), np.cos(omega)]])
    ts = t / (L - 1)
    phi2 = 1 - 0.85 ** 2
    one = lambda i: np.array([[1.0]])
    return {
        "white": dict(F=np.zeros((1, 1)), Q=np.eye(1), P0=np.eye(1), Hf=one),
        "AR_positive_OU": dict(F=np.array([[0.85]]), Q=np.array([[phi2]]),
                               P0=np.eye(1), Hf=one),
        "AR_negative": dict(F=np.array([[-0.85]]), Q=np.array([[phi2]]),
                            P0=np.eye(1), Hf=one),
        "periodic": dict(F=rot, Q=np.zeros((2, 2)), P0=np.eye(2),
                         Hf=lambda i: np.array([[1.0, 0.0]])),
        "linear_trend": dict(F=np.eye(2), Q=np.zeros((2, 2)), P0=np.diag([0.6, 0.4]),
                             Hf=lambda i: np.array([[1.0, ts[i]]])),
    }


def kalman_bank_member(X, model):
    """Exact Kalman filter for x_i = H_i s_i + e_i, s_{i+1} = F s_i + w_i.
    Returns log-likelihood of the L observed values and the mean of the next H."""
    F, Q, P, Hf = model["F"], model["Q"], model["P0"].copy(), model["Hf"]
    n = X.shape[0]
    d = F.shape[0]
    m = np.zeros((n, d))
    loglik = np.zeros(n)
    for i in range(L):
        if i > 0:
            m = m @ F.T
            P = F @ P @ F.T + Q
        Hi = Hf(i)
        S = (Hi @ P @ Hi.T).item() + NOISE
        v = X[:, i] - (m @ Hi.T)[:, 0]
        loglik += -0.5 * (np.log(2 * np.pi * S) + v ** 2 / S)
        Kg = (P @ Hi.T) / S  # d x 1
        m = m + v[:, None] * Kg[:, 0][None, :]
        P = P - Kg @ Kg.T * S
    pred = np.empty((n, H))
    for h in range(H):
        m = m @ F.T
        P = F @ P @ F.T + Q
        pred[:, h] = (m @ Hf(L + h).T)[:, 0]
    return loglik, pred


def check_B(bank, pi):
    header("B. Kalman-filter bank (MMAE, Magill 1965) vs Gaussian conditioning")
    rng = np.random.default_rng(SEED + 1)
    names = [b["name"] for b in bank]
    models = state_space_models()
    sub = [names.index(nm) for nm in models]
    subbank = [bank[k] for k in sub]
    subpi = np.full(len(sub), 1.0 / len(sub))
    W, _ = draw(subbank, subpi, 20000, rng)
    X = W[:, :L]
    per = {}
    logliks = []
    for k, nm in zip(sub, models):
        ll_kf, pred_kf = kalman_bank_member(X, models[nm])
        b = bank[k]
        ll_g = -0.5 * (L * np.log(2 * np.pi) + b["logdet"]
                       + np.einsum("ni,ij,nj->n", X, b["precision"], X))
        pred_g = X @ b["A"].T
        per[nm] = dict(max_abs_loglik_diff=float(np.max(np.abs(ll_kf - ll_g))),
                       max_abs_pred_diff=float(np.max(np.abs(pred_kf - pred_g))))
        logliks.append(ll_kf)
        print(f"  {nm:16s} |dloglik|max={per[nm]['max_abs_loglik_diff']:.2e}  "
              f"|dpred|max={per[nm]['max_abs_pred_diff']:.2e}")
    logits = np.log(subpi)[None, :] + np.stack(logliks, axis=1)
    w_mmae = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    w_doc = proto.posterior(X, subbank, subpi)
    diff = float(np.max(np.abs(w_mmae - w_doc)))
    print(f"  MMAE posterior weights vs document posterior (5-mechanism sub-bank): "
          f"max|diff| = {diff:.2e}")
    print("  local_periodic (cos x RBF) and RBF have no exact finite-dimensional "
          "state-space form (only approximations, e.g. Hartikainen & Sarkka 2010).")
    results["B_mmae_equivalence"] = dict(per_mechanism=per, max_abs_weight_diff=diff,
                                         n=len(X), mechanisms=list(models))


# --------------------------------------------------------------------------- C
def check_C(bank):
    header("C. Feature and parameter counts (Sec. 6, 8.3)")
    K = len(bank)
    feats = 1 + L + L * (L + 1) // 2
    gate = feats * K
    experts = K * (L + 1) * H
    out = dict(features=feats, gate_params=gate, expert_params=experts,
               total=gate + experts,
               gate_params_modulo_softmax_shift=feats * (K - 1),
               total_identifiable=feats * (K - 1) + experts,
               qda_free_params_per_class_cov_plus_mean=L * (L + 1) // 2 + L)
    for k, v in out.items():
        print(f"  {k:40s} {v}")
    results["C_counts"] = out


# --------------------------------------------------------------------------- D
def check_D():
    header("D. KernelSynth is a finite Gaussian mixture: number of kernel programs")
    out = {}
    for bank_size in (33, 34):
        J = 5
        programs = sum(bank_size ** j * 2 ** (j - 1) for j in range(1, J + 1))
        out[f"bank_{bank_size}"] = programs
        print(f"  |bank|={bank_size}, J={J}: ordered (kernel sequence, operator) "
              f"programs = {programs:,d} (~{programs:.2e}); distinct covariances fewer "
              f"(commutativity/duplicates), still >> 7")
    results["D_kernelsynth_components"] = out


# --------------------------------------------------------------------------- E
def check_E():
    header("E. Sec. 7.1 risk identity is distribution-free (exact, discrete law)")
    rng = np.random.default_rng(SEED + 2)
    n, dx, dy = 400, 5, 3
    p = rng.dirichlet(np.full(n, 0.3))
    x = np.column_stack([rng.exponential(1.0, n), rng.uniform(-2, 3, n),
                         rng.standard_t(3, n), rng.integers(0, 4, n).astype(float),
                         rng.lognormal(0, 0.7, n)])
    Wm = rng.normal(size=(dy, dx))
    y = np.tanh(x @ Wm.T) + 0.3 * x[:, :3] ** 2 + rng.gamma(2.0, 0.5, (n, dy))
    mx, my = p @ x, p @ y
    xc, yc = x - mx, y - my
    Cxx = (xc * p[:, None]).T @ xc
    Cyx = (yc * p[:, None]).T @ xc
    Cyy = (yc * p[:, None]).T @ yc
    A = np.linalg.solve(Cxx, Cyx.T).T
    R_lin = np.trace(Cyy - A @ Cyx.T) / dy
    worst = 0.0
    for _ in range(5):
        Ahat = A + rng.normal(scale=0.5, size=A.shape)
        bhat = rng.normal(size=dy)
        exact = p @ np.sum((y - x @ Ahat.T - bhat) ** 2, axis=1) / dy
        d = bhat + Ahat @ mx - my
        dA = Ahat - A
        formula = R_lin + (d @ d + np.trace(dA @ Cxx @ dA.T)) / dy
        worst = max(worst, abs(exact - formula) / exact)
    print(f"  support={n}, dims x={dx}, y={dy}; worst relative |exact - identity| "
          f"over 5 random affine predictors = {worst:.2e}")
    results["E_distribution_free_identity"] = dict(worst_relative_error=worst)


# --------------------------------------------------------------------------- F
def gate_from_logits(logits):
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def check_F(bank, pi):
    header("F. Generative plug-in gate (QDA) vs document's discriminative ID-trained gate")
    K = len(bank)
    # The prototype's own training set (bit-for-bit, same SeedSequence and sampler)
    s_train, _, _ = np.random.SeedSequence(20261204).spawn(3)
    train, labels = proto.sample(bank, pi, 24000, np.random.default_rng(s_train))
    Xtr, Ytr = train[:, :L], train[:, L:]
    saved = np.load(REPO / "original" / "artifacts" / "trained_model.npz")
    experts_doc = saved["experts"]  # per-mechanism OLS on labelled data (K,17,8)
    experts_check = np.stack([proto.fit_linear(Xtr[labels == k], Ytr[labels == k])
                              for k in range(K)])
    regen_gap = float(np.max(np.abs(experts_check - experts_doc)))
    print(f"  regenerated prototype training set: max|OLS experts - saved| = {regen_gap:.1e}")
    # independent test set (this script's seed)
    rng = np.random.default_rng(SEED + 3)
    Wte, _ = draw(bank, pi, 200000, rng)
    Xte = Wte[:, :L]
    m_bayes, _, _, _ = proto.bayes_prediction(Xte, bank, pi)
    aug = np.column_stack((np.ones(len(Xte)), Xte))
    exp_pred = np.einsum("ni,kih->nkh", aug, experts_doc)

    def approx_term(pred):
        return np.mean((pred - m_bayes) ** 2, axis=1)  # per-window E||g-m||^2/M

    # (1) document's saved student: discriminative logistic gate on 153 features
    feats, _ = proto.quadratic_features(Xte)
    w_doc = gate_from_logits(feats @ saved["gate"])
    a_doc = approx_term(np.einsum("nk,nkh->nh", w_doc, exp_pred))
    # (2) generative plug-in gate: sklearn QDA on the same labelled training set
    qda = QuadraticDiscriminantAnalysis(priors=pi, reg_param=0.0)
    qda.fit(Xtr, labels)
    w_qda = qda.predict_proba(Xte)
    a_qda = approx_term(np.einsum("nk,nkh->nh", w_qda, exp_pred))
    # (3) zero-mean generative plug-in for BOTH gate and experts (full 24x24 cov)
    covs = [train[labels == k].T @ train[labels == k] / np.sum(labels == k)
            for k in range(K)]
    logits, preds = [], []
    for k, S in enumerate(covs):
        Sxx, Syx = S[:L, :L], S[L:, :L]
        sign, logdet = np.linalg.slogdet(Sxx)
        P = np.linalg.inv(Sxx)
        logits.append(np.log(pi[k]) - 0.5 * logdet
                      - 0.5 * np.einsum("ni,ij,nj->n", Xte, P, Xte))
        preds.append(Xte @ np.linalg.solve(Sxx, Syx.T))
    w_gen = gate_from_logits(np.stack(logits, axis=1))
    a_gen = approx_term(np.einsum("nk,nkh->nh", w_gen, np.stack(preds, axis=1)))
    out = {}
    for name, a in [("doc_student_logistic_gate", a_doc),
                    ("qda_plugin_gate_doc_experts", a_qda),
                    ("zero_mean_generative_plugin", a_gen)]:
        out[name] = dict(approx_term=float(a.mean()),
                         se=float(a.std(ddof=1) / np.sqrt(len(a))))
        print(f"  {name:30s} E||g-m||^2/M = {a.mean():.5f} +- {out[name]['se']:.5f}")
    for name, a in [("doc_minus_qda", a_doc - a_qda), ("doc_minus_generative", a_doc - a_gen)]:
        out[name] = dict(mean=float(a.mean()), paired_se=float(a.std(ddof=1) / np.sqrt(len(a))))
        print(f"  paired {name:24s} {a.mean():+.5f} +- {out[name]['paired_se']:.5f}")
    # stability of the generative plug-in across 4 more training seeds
    extra = []
    for s in range(4):
        r = np.random.default_rng(SEED + 10 + s)
        tr, lab = draw(bank, pi, 24000, r)
        lg, pr = [], []
        for k in range(K):
            S = tr[lab == k].T @ tr[lab == k] / np.sum(lab == k)
            Sxx, Syx = S[:L, :L], S[L:, :L]
            _, logdet = np.linalg.slogdet(Sxx)
            P = np.linalg.inv(Sxx)
            lg.append(np.log(pi[k]) - 0.5 * logdet
                      - 0.5 * np.einsum("ni,ij,nj->n", Xte[:50000], P, Xte[:50000]))
            pr.append(Xte[:50000] @ np.linalg.solve(Sxx, Syx.T))
        g = np.einsum("nk,nkh->nh", gate_from_logits(np.stack(lg, axis=1)), np.stack(pr, axis=1))
        extra.append(float(np.mean((g - m_bayes[:50000]) ** 2)))
    print(f"  zero-mean generative plug-in, 4 other training seeds (50k test windows): "
          + ", ".join(f"{v:.5f}" for v in extra))
    out["generative_extra_seeds"] = extra
    out["regenerated_experts_max_abs_diff"] = regen_gap
    out["n_test"] = len(Xte)
    results["F_generative_vs_discriminative_gate"] = out


def main():
    t0 = time.time()
    environment()
    bank, pi = bank_and_prior()
    check_A(bank, pi)
    check_B(bank, pi)
    check_C(bank)
    check_D()
    check_E()
    check_F(bank, pi)
    results["seconds"] = round(time.time() - t0, 1)
    (HERE / "prior_art_checks_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {HERE / 'prior_art_checks_results.json'}  ({results['seconds']} s)")


if __name__ == "__main__":
    main()
