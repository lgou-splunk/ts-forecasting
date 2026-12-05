"""Verifier: R02 Hoelder-Renyi transfer bound for the trained prototype student (own code, fresh seeds).

Q_AR05 = 0.5^|lag| + 0.1 I ; Q_SIN12 = cos(2 pi lag / 12) + 0.1 I (Gaussian, zero mean); Q_RBF = bank RBF component.
(1) measured E_Q u, u = ||f - m_P||^2 / M; prior mismatch E_Q||m_P - m_Q||^2/M; paired R_Q(f) - R_Q(m_P).
(2) in-prior moment (E_P u^{a'})^{1/a'} with fresh samples and a sub-sample convergence table.
(3) own closed-form geometric-mixture Renyi upper bound (optimised over lambda in the simplex).
(4) finiteness of the TRUE D_a(Q||P): search for a certificate of infiniteness (v with v'(aP_Q-(a-1)P_k)v < 0 for all k);
    the closed-form bound's threshold (convex-combination condition) is only a LOWER bound on the true threshold.
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
sv = np.load("/home/user/ts-forecasting/original/artifacts/trained_model.npz")
Wg, EX = sv["gate"], sv["experts"]
LOG2PI = np.log(2 * np.pi)
Pk = np.array([np.linalg.inv(b["C"]) for b in bank])
ldk = np.array([np.linalg.slogdet(b["C"])[1] for b in bank])


def student(X):
    F, _ = quadratic_features(X)
    lg = F @ Wg
    q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    return np.einsum("nk,nkh->nh", q, np.einsum("ni,kih->nkh", np.column_stack((np.ones(len(X)), X)), EX))


t = np.arange(-L + 1, M + 1, dtype=float)
lag = t[:, None] - t[None, :]
QS = {"Q_AR05": 0.5 ** np.abs(lag) + (0.1 + 1e-10) * np.eye(L + M),
      "Q_SIN12": np.cos(2 * np.pi * lag / 12) + (0.1 + 1e-10) * np.eye(L + M),
      "Q_RBF": bank[5]["covariance"]}


def logmass(P, c):
    """log int exp(-x'Px/2 + c) dx, zero linear term; None if not PD."""
    ev = np.linalg.eigvalsh(0.5 * (P + P.T))
    if ev.min() <= 0:
        return None
    return c + 0.5 * L * LOG2PI - 0.5 * np.sum(np.log(ev))


def renyi_geo(a, PQ, ldQ, lam):
    lam = np.asarray(lam)
    P = a * PQ + (1 - a) * np.einsum("k,kij->ij", lam, Pk)
    pos = lam > 0
    # log q^a = a(-L/2 log2pi - ldQ/2) - a x'PQ x/2 ; log (pi_k p_k / lam_k) = log pi_k - log lam_k - L/2 log2pi - ld_k/2 - x'P_k x/2
    c = a * (-0.5 * L * LOG2PI - 0.5 * ldQ) + (1 - a) * np.sum(lam[pos] * (np.log(pi[pos]) - np.log(lam[pos]) - 0.5 * L * LOG2PI - 0.5 * ldk[pos]))
    lm = logmass(P, c)
    return np.inf if lm is None else lm / (a - 1)


def renyi_upper(a, PQ, ldQ, rng):
    best = (np.inf, None)
    for k in range(K):
        v = renyi_geo(a, PQ, ldQ, np.eye(K)[k])
        if v < best[0]:
            best = (v, np.eye(K)[k])
    starts = [rng.normal(size=K) * 2 for _ in range(30)]
    if best[1] is not None:
        starts.append(np.log(np.maximum(best[1], 1e-8)))
    for z0 in starts:
        f = lambda z: min(renyi_geo(a, PQ, ldQ, np.exp(z - logsumexp(z))), 1e6)
        if f(z0) >= 1e6:
            continue
        r = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=6000, xatol=1e-9, fatol=1e-12))
        if r.fun < best[0]:
            best = (float(r.fun), np.exp(r.x - logsumexp(r.x)))
    return best


def min_max_quadform(a, PQ, rng, n_starts=60):
    """approx min over unit v of max_k v'(a PQ - (a-1) P_k) v: smoothed (log-sum-exp, increasing beta) with analytic
    gradients, many starts; returns the exact max_k at the best v found.  A negative value is a CERTIFICATE that
    D_a(Q||P) = infinity (for some v all quadratic forms are negative); a positive value is only suggestive."""
    Ms = np.array([a * PQ - (a - 1) * P for P in Pk])
    best = np.inf
    bestv = None
    cands = [rng.standard_normal(L) for _ in range(n_starts)]
    for Mk in Ms:
        ev, U = np.linalg.eigh(Mk)
        cands += [U[:, i] for i in range(2)]

    def fg(v, beta):
        nv = v @ v
        Mv = np.einsum("kij,j->ki", Ms, v)
        qk = Mv @ v / nv
        z = beta * qk
        lse = logsumexp(z)
        s = np.exp(z - lse)
        grad = 2 * np.einsum("k,ki->i", s, Mv - qk[:, None] * v[None, :]) / nv
        return lse / beta, grad

    for v0 in cands:
        for beta in (20.0, 200.0, 2000.0):
            r = minimize(fg, v0, args=(beta,), jac=True, method="BFGS", options=dict(maxiter=500))
            v0 = r.x / np.linalg.norm(r.x)
        val = float(np.max(np.einsum("i,kij,j->k", v0, Ms, v0)))
        if val < best:
            best, bestv = val, v0
    return best, bestv


out = {}
rngP = np.random.default_rng(555777)
uP = []
for c in range(20):
    Z, _ = sample(bank, pi, 200_000, rngP)
    X = Z[:, :L]
    uP.append(np.sum((student(X) - bayes_prediction(X, bank, pi)[0]) ** 2, axis=1) / M)
uP = np.concatenate(uP)
out["n_prior"] = len(uP)
out["E_P_u"] = [float(uP.mean()), float(uP.std(ddof=1) / np.sqrt(len(uP)))]
mom = {}
for ap in (7 / 3, 1.15 / 0.15, 6 / 5, 1.6 / 0.6):
    row = {}
    for nsub in (250_000, 500_000, 1_000_000, 2_000_000, 4_000_000):
        row[nsub] = float(np.mean(uP[:nsub] ** ap) ** (1 / ap))
    mom[f"{ap:.4f}"] = row
out["moment_norm_convergence"] = mom
print(f"[{time.time() - t0:.0f}s] prior moments: {json.dumps(out)}", flush=True)

for name, Cf in QS.items():
    CQ = Cf[:L, :L]
    PQ = np.linalg.inv(CQ); PQ = 0.5 * (PQ + PQ.T)
    ldQ = np.linalg.slogdet(CQ)[1]
    AQ = np.linalg.solve(CQ, Cf[:L, L:]).T
    rng = np.random.default_rng({"Q_AR05": 1717, "Q_SIN12": 2929, "Q_RBF": 3131}[name])
    ch = np.linalg.cholesky(Cf)
    acc = {k: [] for k in ("u", "mm", "ff", "dRisk", "rf", "rp", "rq")}
    for c in range(4):
        Z = rng.standard_normal((100_000, L + M)) @ ch.T
        X, Y = Z[:, :L], Z[:, L:]
        f = student(X); mP = bayes_prediction(X, bank, pi)[0]; mQ = X @ AQ.T
        acc["u"].append(np.sum((f - mP) ** 2, axis=1) / M)
        acc["mm"].append(np.sum((mP - mQ) ** 2, axis=1) / M)
        acc["ff"].append(np.sum((f - mQ) ** 2, axis=1) / M)
        lf = np.sum((Y - f) ** 2, axis=1) / M; lp = np.sum((Y - mP) ** 2, axis=1) / M
        acc["dRisk"].append(lf - lp); acc["rf"].append(lf); acc["rp"].append(lp)
        acc["rq"].append(np.sum((Y - mQ) ** 2, axis=1) / M)
    acc = {k: np.concatenate(v) for k, v in acc.items()}
    ms = lambda v: [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]
    o = {k: ms(v) for k, v in acc.items()}
    SQ = Cf[L:, L:] - AQ @ Cf[:L, L:]
    o["R_Q_mQ_closed"] = float(np.trace(SQ) / M)
    o["ratio_mismatch_over_u"] = o["mm"][0] / o["u"][0]
    rows = []
    for a in ((1.15, 1.75, 2.0, 2.25) if name != "Q_RBF" else (1.15, 1.75, 2.0, 6.0)):
        Dub, lam = renyi_upper(a, PQ, ldQ, np.random.default_rng(1))
        ap = a / (a - 1)
        mn = float(np.mean(uP ** ap) ** (1 / ap))
        rows.append(dict(a=a, D_a_upper=Dub, moment=mn, bound=float(mn * np.exp((a - 1) / a * Dub)) if np.isfinite(Dub) else None,
                         bound_over_measured=(float(mn * np.exp((a - 1) / a * Dub)) / o["u"][0]) if np.isfinite(Dub) else None))
    o["holder_rows"] = rows
    # finiteness: single-component, convex-combination and certificate search
    singles = []
    for k in range(K):
        rho = np.linalg.eigvalsh(np.linalg.solve(np.linalg.cholesky(Pk[k]), np.linalg.solve(np.linalg.cholesky(Pk[k]), PQ).T)).min()
        singles.append(1 / (1 - rho) if rho < 1 else np.inf)
    o["single_component_threshold_max"] = float(max(singles))
    cert = {}
    for a in (1.27, 1.6, 2.0, 2.29, 2.35, 2.5, 3.0, 4.0, 6.0):
        val, v = min_max_quadform(a, PQ, np.random.default_rng(int(a * 100)), n_starts=60)
        cert[str(a)] = val
    o["min_over_v_max_over_k"] = cert
    out[name] = o
    print(f"[{time.time() - t0:.0f}s] {name}: {json.dumps(o)}", flush=True)
    json.dump(out, open(os.path.join(HERE, "out_v7_r02.json"), "w"), indent=1, default=float)
out["elapsed_s"] = time.time() - t0
json.dump(out, open(os.path.join(HERE, "out_v7_r02.json"), "w"), indent=1, default=float)
