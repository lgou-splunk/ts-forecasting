"""Synthetic-to-real transfer inequality (R02), evaluated for the trained prototype student.

For a student f, the prior-Bayes target m_P and a deployment history law Q_x << P_x, with u = ||f - m_P||^2 / M,
    E_Q[u] <= (E_P[u^{a'}])^{1/a'} * exp(((a-1)/a) D_a(Q_x || P_x)),   a > 1, 1/a + 1/a' = 1      (Hoelder)
and the Donsker-Varadhan variant  E_Q[u] <= inf_{lam>0} (KL(Q||P) + log E_P[e^{lam u}]) / lam.
D_a(Q||P) for the mixture P = sum pi_k P_k is bounded in closed form (Q Gaussian) by the geometric-mixture bound
    D_a(Q||P) <= min_{lambda in simplex} (1/(a-1)) log int q^a prod_k (pi_k p_k / lambda_k)^{(1-a) lambda_k}
(weighted AM-GM: p >= prod_k (pi_k p_k/lambda_k)^{lambda_k}, and t -> t^{1-a} is decreasing), and estimated by MC.
KL(Q||P) <= -log sum_k pi_k exp(-KL(Q||P_k)) (Jensen).

Deployment laws (zero-mean Gaussian, same noise 0.1 as the bank, t = -15..8):
  Q_AR05 : stationary AR(1), phi = 0.5, unit latent variance            (out of bank: bank has phi = +-0.85)
  Q_SIN12: random-phase sinusoid of period 12, unit latent variance      (out of bank: bank period is 8)
  Q_RBF  : the bank's own RBF(3) component (in-prior sub-population; sanity reference, dQ/dP <= 7)
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "original"))
from p1_lib import prototype_mixture, gexp_integral, LOG2PI
from closed_form_pipeline import sample, bayes_prediction, quadratic_features

t0 = time.time()
mix, bank = prototype_mixture()
K, L, M = mix.K, mix.L, mix.M
pi = mix.pi
saved = np.load(os.path.join(ROOT, "original", "artifacts", "trained_model.npz"))
Wg, Ex = saved["gate"], saved["experts"]


def student(X):
    F, _ = quadratic_features(X)
    lg = F @ Wg
    q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    aug = np.column_stack((np.ones(len(X)), X))
    return np.einsum("nk,nkh->nh", q, np.einsum("ni,kih->nkh", aug, Ex))


def u_and_parts(X):
    f = student(X)
    mP = bayes_prediction(X, bank, pi)[0]
    return np.sum((f - mP) ** 2, axis=1) / M, f, mP


# ----------------------------------------------------------------------------------------------- deployment laws
t = np.arange(-L + 1, M + 1, dtype=float)
lag = t[:, None] - t[None, :]
noise = 0.1 + 1e-10
QS = {"Q_AR05": 0.5 ** np.abs(lag) + noise * np.eye(L + M),
      "Q_SIN12": np.cos(2 * np.pi * lag / 12) + noise * np.eye(L + M),
      "Q_RBF": bank[5]["covariance"]}


def gauss_exponent(C):
    P = np.linalg.inv(C)
    P = 0.5 * (P + P.T)
    return P, np.zeros(len(C)), -0.5 * len(C) * LOG2PI - 0.5 * np.linalg.slogdet(C)[1]


def log_mass(P, eta, c):
    gi = gexp_integral(P, eta, c, np.zeros((1, len(eta))), np.zeros(1))
    return None if gi is None else gi["log_mass"]


def renyi_gauss_geo(a, EQ, lam):
    """(1/(a-1)) log int q^a prod_k (pi_k p_k / lam_k)^{(1-a) lam_k} dx ; +inf if not integrable."""
    PQ, eQ, cQ = EQ
    P = a * PQ + (1 - a) * np.einsum("k,kij->ij", lam, mix.P)
    eta = a * eQ + (1 - a) * lam @ mix.eta
    pos = lam > 0
    c = a * cQ + (1 - a) * (lam @ mix.c + float(np.sum(lam[pos] * (np.log(pi[pos]) - np.log(lam[pos])))))
    lm = log_mass(P, eta, c)
    return np.inf if lm is None else lm / (a - 1)


def renyi_upper(a, EQ, n_starts=8, rng=None):
    """min over lambda in the simplex (softmax parametrisation, multi-start) of the geometric-mixture bound."""
    rng = np.random.default_rng(0) if rng is None else rng
    best = (np.inf, None)
    for k in range(K):                      # single-component bounds: log(1/pi_k) + D_a(Q||P_k)
        lam = np.eye(K)[k]
        v = renyi_gauss_geo(a, EQ, lam)
        if v < best[0]:
            best = (v, lam)
    starts = [np.log(np.maximum(best[1], 1e-6))] if best[1] is not None else []
    # feasibility phase: maximise lambda_min(a P_Q + (1-a) sum_k lam_k P_k) over the simplex, from every vertex
    PQ = EQ[0]
    lmin = lambda z: np.linalg.eigvalsh(a * PQ + (1 - a) * np.einsum("k,kij->ij", np.exp(z - logsumexp(z)), mix.P)).min()
    for k0 in range(K):
        z0 = np.full(K, -8.0)
        z0[k0] = 0.0
        r = minimize(lambda z: -lmin(z), z0, method="Nelder-Mead", options=dict(maxiter=3000))
        if -r.fun > 0:
            starts.append(r.x)
    starts += [rng.normal(size=K) for _ in range(n_starts)]
    for z0 in starts:
        f = lambda z: min(renyi_gauss_geo(a, EQ, np.exp(z - logsumexp(z))), 1e6)
        if f(z0) >= 1e6:
            continue
        r = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-7, fatol=1e-10))
        if r.fun < best[0]:
            best = (float(r.fun), np.exp(r.x - logsumexp(r.x)))
    return best


def kl_gauss(CQ, Ck):
    Pk = np.linalg.inv(Ck)
    return 0.5 * (np.trace(Pk @ CQ) - len(CQ) + np.linalg.slogdet(Ck)[1] - np.linalg.slogdet(CQ)[1])


# ----------------------------------------------------------------------------------------------- in-prior moments
rngP = np.random.default_rng(99)
uP = []
for chunk in range(10):
    Z, _ = sample(bank, pi, 200_000, rngP)
    uP.append(u_and_parts(Z[:, :L])[0])
uP = np.concatenate(uP)
nP = len(uP)
res = dict(n_prior=nP, E_P_u=float(uP.mean()), E_P_u_se=float(uP.std(ddof=1) / np.sqrt(nP)))


def moment_norm(u, ap):
    """(E u^{a'})^{1/a'} with a delta-method SE."""
    v = u ** ap
    mu = v.mean()
    se_mu = v.std(ddof=1) / np.sqrt(len(v))
    val = mu ** (1 / ap)
    return float(val), float(val * se_mu / (ap * mu))


a_grid = [1.02, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.6, 1.75, 1.9, 2.0, 2.1, 2.2, 2.25, 2.5, 3.0, 4.0, 6.0, 10.0]
lam_grid = [0.5, 1, 2, 5, 10, 20, 50, 100]
print(f"[{time.time() - t0:.0f}s] prior moments done", flush=True)

for name, Cfull in QS.items():
    CQ = Cfull[:L, :L]
    EQ = gauss_exponent(CQ)
    AQ = np.linalg.solve(CQ, Cfull[:L, L:]).T
    SQ = Cfull[L:, L:] - AQ @ Cfull[:L, L:]
    out = dict(R_Q_mQ=float(np.trace(SQ) / M))
    # measured transfer quantities
    rngQ = np.random.default_rng({"Q_AR05": 501, "Q_SIN12": 1202, "Q_RBF": 305}[name])
    chol = np.linalg.cholesky(Cfull)
    uQ, mm, ff, yy = [], [], [], []
    for chunk in range(4):
        Z = rngQ.standard_normal((100_000, L + M)) @ chol.T
        X, Y = Z[:, :L], Z[:, L:]
        u, f, mP = u_and_parts(X)
        mQ = X @ AQ.T
        uQ.append(u)
        mm.append(np.sum((mP - mQ) ** 2, axis=1) / M)
        ff.append(np.sum((f - mQ) ** 2, axis=1) / M)
        yy.append(np.c_[np.sum((Y - f) ** 2, axis=1) / M, np.sum((Y - mP) ** 2, axis=1) / M, np.sum((Y - mQ) ** 2, axis=1) / M])
    uQ, mm, ff, yy = map(np.concatenate, (uQ, mm, ff, yy))
    se = lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))
    out.update(E_Q_u_measured=float(uQ.mean()), E_Q_u_se=se(uQ),
               prior_mismatch_E_Q_mP_minus_mQ=float(mm.mean()), prior_mismatch_se=se(mm),
               total_excess_E_Q_f_minus_mQ=float(ff.mean()), total_excess_se=se(ff),
               risk_f=float(yy[:, 0].mean()), risk_mP=float(yy[:, 1].mean()), risk_mQ=float(yy[:, 2].mean()),
               risk_se=[se(yy[:, i]) for i in range(3)],
               triangle_rhs=float((np.sqrt(uQ.mean()) + np.sqrt(mm.mean())) ** 2))
    # exact log-likelihood ratio under Q for MC Renyi / KL
    Xq = (rngQ.standard_normal((400_000, L + M)) @ chol.T)[:, :L]
    logq = (-0.5 * L * LOG2PI - 0.5 * np.linalg.slogdet(CQ)[1]
            - 0.5 * np.einsum("ni,ij,nj->n", Xq, EQ[0], Xq))
    logp = logsumexp(mix.log_a(Xq), axis=1)
    llr = logq - logp
    kls = np.array([kl_gauss(CQ, mix.C[k]) for k in range(K)])
    out["KL_components"] = kls.tolist()
    out["KL_upper_jensen"] = float(-logsumexp(-kls, b=pi))
    out["KL_MC"] = float(llr.mean())
    out["KL_MC_se"] = se(llr)
    rows = []
    for a in a_grid:
        ap = a / (a - 1)
        Dub, lam = renyi_upper(a, EQ)
        z = (a - 1) * llr
        lme = logsumexp(z) - np.log(len(z))
        wts = np.exp(z - logsumexp(z))
        ess = 1.0 / np.sum(wts ** 2)
        Dmc = lme / (a - 1)
        Dmc_se = float(np.sqrt(np.var(np.exp(z - z.max())) / len(z)) / np.mean(np.exp(z - z.max())) / (a - 1))
        mom, mom_se = moment_norm(uP, ap)
        row = dict(a=a, a_prime=ap, D_a_upper=float(Dub), lambda_opt=None if lam is None else np.round(lam, 4).tolist(),
                   D_a_MC=float(Dmc), D_a_MC_se=Dmc_se, D_a_MC_ESS=float(ess),
                   moment=mom, moment_se=mom_se,
                   bound_with_upper=float(mom * np.exp((a - 1) / a * Dub)) if np.isfinite(Dub) else np.inf,
                   bound_with_MC_D=float(mom * np.exp((a - 1) / a * Dmc)))
        rows.append(row)
    out["holder_rows"] = rows
    fin = [r for r in rows if np.isfinite(r["bound_with_upper"])]
    out["best_holder_bound"] = min(fin, key=lambda r: r["bound_with_upper"]) if fin else None
    # Donsker-Varadhan
    dv = []
    for lam_ in lam_grid:
        lmgf = float(logsumexp(lam_ * uP) - np.log(nP))
        dv.append(dict(lam=lam_, log_mgf=lmgf, bound=(out["KL_upper_jensen"] + lmgf) / lam_))
    out["dv_rows"] = dv
    out["best_dv_bound"] = min(dv, key=lambda r: r["bound"])
    res[name] = out
    print(f"[{time.time() - t0:.0f}s] {name}: E_Q u = {out['E_Q_u_measured']:.5f}  best Hoelder = "
          f"{out['best_holder_bound']['bound_with_upper'] if out['best_holder_bound'] else None}  "
          f"best DV = {out['best_dv_bound']['bound']:.4f}", flush=True)

res["elapsed_s"] = time.time() - t0
with open(os.path.join(HERE, "out", "r02_transfer.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps(res, indent=1, default=float)[:6000])
