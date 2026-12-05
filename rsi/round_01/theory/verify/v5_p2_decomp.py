"""Verifier: P2 decomposition, bounds, Theorem A, C1, C2 on fresh random numbers (own code).

A: trained prototype student on 2e5 fresh histories (rng 4321; implementer used 777).
B: C1 (coinciding experts) re-derived: pure AR(1) phi=0.8, variances 1, 4 -> identical experts.
C: C2 tail-localised family on 6e5 fresh histories (rng 8642; implementer used 2024), lambda = 1/2.
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
sv = np.load("/home/user/ts-forecasting/original/artifacts/trained_model.npz")
W, EX = sv["gate"], sv["experts"]


def ms(v):
    v = np.asarray(v, float)
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]


def diam2(h):
    d = np.zeros(h.shape[0])
    for k in range(h.shape[1]):
        for j in range(k + 1, h.shape[1]):
            d = np.maximum(d, np.sum((h[:, k] - h[:, j]) ** 2, axis=1))
    return d


def eps_cvar(D, eps):
    """int_0^inf min(eps, P(D>t)) dt for the empirical law = (1/n) * [sum of top floor(eps n) + fractional]."""
    n = len(D)
    if eps >= 1:
        return float(D.mean())
    s = np.sort(D)[::-1]
    m = int(np.floor(eps * n))
    return float((s[:m].sum() + (eps * n - m) * (s[m] if m < n else 0.0)) / n)


out = {}
# ------------------------------------------------------------------ A
rng = np.random.default_rng(4321)
n = 200_000
Zs, ids = sample(bank, pi, n, rng)
X = Zs[:, :L]
m, _, w, h = bayes_prediction(X, bank, pi)
F, _ = quadratic_features(X)
lg = F @ W
logq = lg - logsumexp(lg, axis=1, keepdims=True)
q = np.exp(logq)
aug = np.column_stack((np.ones(n), X))
hh = np.einsum("ni,kih->nkh", aug, EX)
g = np.einsum("nk,nkh->nh", q, hh)
e = hh - h
E1 = np.einsum("nk,nkh->nh", q, e); E2 = np.einsum("nk,nkh->nh", q - w, h - m[:, None, :])
E1p = np.einsum("nk,nkh->nh", w, e); E2p = np.einsum("nk,nkh->nh", q - w, hh)
A = dict(max_abs_decomp_err_I=float(np.max(np.abs(g - m - E1 - E2))), max_abs_decomp_err_II=float(np.max(np.abs(g - m - E1p - E2p))))
tot = np.sum((g - m) ** 2, axis=1) / M
A["total"] = ms(tot)
A["E1"] = ms(np.sum(E1 ** 2, axis=1) / M); A["E2"] = ms(np.sum(E2 ** 2, axis=1) / M)
A["E1p"] = ms(np.sum(E1p ** 2, axis=1) / M); A["E2p"] = ms(np.sum(E2p ** 2, axis=1) / M)
logw = np.log(np.clip(w, 1e-300, None))
KL = np.sum(w * (logw - logq), axis=1)
TV = 0.5 * np.sum(np.abs(q - w), axis=1)
chi2 = np.sum((q - w) ** 2 / np.clip(w, 1e-300, None), axis=1)
Vw = np.sum(w * np.sum((h - m[:, None, :]) ** 2, axis=2), axis=1)
Dh, Dhh = diam2(h), diam2(hh)
mx = np.max(np.sum((h - m[:, None, :]) ** 2, axis=2), axis=1)
nE2 = np.sum(E2 ** 2, axis=1); nE2p = np.sum(E2p ** 2, axis=1)
A["pointwise_violations"] = dict(
    chi2V=int(np.sum(nE2 > chi2 * Vw * (1 + 1e-9) + 1e-12)), TVdiam=int(np.sum(nE2 > TV ** 2 * Dh * (1 + 1e-9) + 1e-12)),
    diam_le_4max=int(np.sum(Dh > 4 * mx * (1 + 1e-9) + 1e-12)), pinsker=int(np.sum(TV ** 2 > np.minimum(1, KL / 2) * (1 + 1e-9) + 1e-12)),
    TVdiam_learned=int(np.sum(nE2p > TV ** 2 * Dhh * (1 + 1e-9) + 1e-12)))
A["bound_chi2V_min_4TV2max"] = ms(np.minimum(chi2 * Vw, 4 * TV ** 2 * mx) / M)
A["bound_chi2V_alone"] = ms(chi2 * Vw / M)
A["bound_TV2diam"] = ms(TV ** 2 * Dh / M)
A["bound_4TV2max"] = ms(4 * TV ** 2 * mx / M)
A["bound_halfKL_diam_learned"] = ms(0.5 * np.minimum(KL, 2) * Dhh / M)
dCE = float(KL.mean())
A["dCE"] = ms(KL)
A["ThmA_eps_CVaR_true_diam"] = eps_cvar(Dh, min(1, dCE / 2)) / M
# expert term closed forms
cf = 0.0
for k, it in enumerate(bank):
    c = EX[k][0]; Dk = EX[k][1:].T - it["A"]
    cf += pi[k] * (c @ c + np.trace(Dk @ it["C"] @ Dk.T))
A["expert_closed_form"] = float(cf / M)
A["expert_jensen_I"] = ms(np.sum(q * np.sum(e ** 2, axis=2), axis=1) / M)
A["minkowski_total_bound_II_halfKL"] = float((np.sqrt(cf / M) + np.sqrt(A["bound_halfKL_diam_learned"][0])) ** 2)
out["A"] = A
print(f"[{time.time() - t0:.0f}s] A done: {json.dumps(A)}", flush=True)

# ------------------------------------------------------------------ B (C1)
phi = 0.8
tt = np.arange(L + M)
lag = np.abs(tt[:, None] - tt[None, :])
As = []
for s2 in (1.0, 4.0):
    cov = s2 * phi ** lag
    As.append(np.linalg.solve(cov[:L, :L], cov[:L, L:]).T)
B = dict(max_abs_A_diff=float(np.max(np.abs(As[0] - As[1]))),
         max_abs_A_minus_phi_power=float(np.max(np.abs(As[0] - np.outer(phi ** np.arange(1, M + 1), np.eye(L)[-1])))))
# dCE of a one-hot-wrong gate is unbounded: KL(w||q) >= w_true * log(w_true/eps) -> infinity as eps -> 0
out["C1"] = B
print(f"[{time.time() - t0:.0f}s] C1: {B}", flush=True)

# ------------------------------------------------------------------ C (C2)
rng2 = np.random.default_rng(8642)
n2 = 600_000
Z2, _ = sample(bank, pi, n2, rng2)
X2 = Z2[:, :L]
m2, _, w2, h2 = bayes_prediction(X2, bank, pi)
dev = np.sum((h2 - m2[:, None, :]) ** 2, axis=2)
js = np.argmax(dev, axis=1)
D2 = diam2(h2)
lam = 0.5
qalt = (1 - lam) * w2 + lam * np.eye(K)[js]
with np.errstate(divide="ignore", invalid="ignore"):
    KLalt = np.sum(np.where(w2 > 0, w2 * (np.log(np.where(w2 > 0, w2, 1.0)) - np.log(np.where(w2 > 0, qalt, 1.0))), 0.0), axis=1)  # direct, not the closed form
E2alt = np.einsum("nk,nkh->nh", qalt - w2, h2 - m2[:, None, :])
gatealt = np.sum(E2alt ** 2, axis=1)
rows = []
for rho in [0.5, 0.1, 0.01, 0.001, 0.0005]:
    t = np.quantile(D2, 1 - rho)
    T = D2 > t
    dce = float(np.mean(KLalt * T)); gate = float(np.mean(gatealt * T))
    rows.append(dict(tail=rho, t=float(t), dCE=dce, gate_per_step=gate / M, M_gate_over_dCE=gate / dce,
                     log_inv_dCE=float(np.log(1 / dce)), ThmA_bound_per_step=eps_cvar(D2, min(1, dce / 2)) / M,
                     lower_bound_check=float(lam ** 2 * t / (4 * np.log(1 / (1 - lam))))))
rr = []
for rho in [0.1]:
    t = np.quantile(D2, rho)
    T = D2 <= t
    rr.append(dict(low=rho, dCE=float(np.mean(KLalt * T)), gate_per_step=float(np.mean(gatealt * T)) / M))
out["C2"] = dict(rows=rows, reverse=rr, max_KL=float(KLalt.max()), KL_cap=float(np.log(2)))
print(f"[{time.time() - t0:.0f}s] C2: {json.dumps(out['C2'])}", flush=True)
json.dump(out, open(os.path.join(HERE, "out_v5_p2_decomp.json"), "w"), indent=1)
