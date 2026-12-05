"""Independent checks of the P1 closed forms.

(d) BC_kj, Sigma_kj, mu_kj, I_kj, G_kj and the Chernoff integrals with NONZERO means, against brute-force
    quadrature on a dense grid (L=1 and L=2) - an independent code path (direct density evaluation).
(e) Reduction to Appendix A.4 (K=2 sign-flip AR, pi=1/2, M=1): symbolic (sympy, n=1..4, symbolic r) and numeric
    (general library code with the AR covariance, n up to 30, r in {0.3,0.6,0.9}).
(c') consistency: Chernoff at alpha=1/2 == seed upper term; Gaussian-weighted CS at Lam=0,eta=0 == seed lower term.
"""
import os
import sys
import json
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
import sympy as sp
from scipy.stats import multivariate_normal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p1_lib import Mixture, pair_closed_forms, chernoff_pair_log, gcs_value, seed_sandwich

out = {}

# ------------------------------------------------------------------------------------------------ (d)
rng = np.random.default_rng(42)
errs = []
for trial in range(12):
    L = 1 if trial < 6 else 2
    M = 2
    K = 3
    D = L + M
    covs, means = [], []
    for k in range(K):
        Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
        covs.append(Q @ np.diag(np.exp(rng.uniform(-1.5, 1.0, D))) @ Q.T)
        means.append(rng.standard_normal(D))
    pi = rng.dirichlet(np.ones(K))
    mix = Mixture.from_joint(pi, np.array(means), np.array(covs), L)
    # grid
    lo = (mix.mu.min(axis=0) - 9 * np.sqrt(np.max(np.diagonal(mix.C, axis1=1, axis2=2), axis=0)))
    hi = (mix.mu.max(axis=0) + 9 * np.sqrt(np.max(np.diagonal(mix.C, axis1=1, axis2=2), axis=0)))
    npts = 6001 if L == 1 else 901
    axes = [np.linspace(lo[d], hi[d], npts) for d in range(L)]
    grids = np.meshgrid(*axes, indexing="ij")
    Xg = np.stack([g.ravel() for g in grids], axis=1)
    cell = np.prod([a[1] - a[0] for a in axes])
    dens = np.stack([multivariate_normal(mix.mu[k], mix.C[k]).pdf(Xg) for k in range(K)], axis=1)
    pmix = dens @ pi
    for (k, j) in [(0, 1), (0, 2), (1, 2)]:
        cf = pair_closed_forms(mix, k, j)
        g = np.sum((Xg @ cf["dA"].T + cf["db"]) ** 2, axis=1)
        gm = np.sqrt(dens[:, k] * dens[:, j])
        BC_q = gm.sum() * cell
        I_q = (gm * g).sum() * cell
        G_q = (pmix * g).sum() * cell
        mu_q = (gm[:, None] * Xg).sum(axis=0) * cell / BC_q
        Sig_q = ((gm[:, None, None] * np.einsum("ni,nj->nij", Xg - mu_q, Xg - mu_q)).sum(axis=0) * cell / BC_q)
        alpha = rng.uniform(0.1, 0.9)
        ch_q = (dens[:, k] ** alpha * dens[:, j] ** (1 - alpha) * g).sum() * cell
        cfac = alpha ** alpha * (1 - alpha) ** (1 - alpha) * pi[k] ** alpha * pi[j] ** (1 - alpha)
        ch_cf = np.exp(chernoff_pair_log(mix, k, j, alpha)) / cfac
        # exact pairwise identification term by quadrature, and the two bounds
        w_k, w_j = pi[k] * dens[:, k] / pmix, pi[j] * dens[:, j] / pmix
        T_q = (pmix * w_k * w_j * g).sum() * cell
        up = 0.5 * np.sqrt(pi[k] * pi[j]) * cf["I"]
        lowb = pi[k] * pi[j] * cf["I"] ** 2 / cf["G"]
        errs.append(dict(L=L, pair=(k, j),
                         BC_rel=abs(cf["BC"] - BC_q) / BC_q, BC_textbook_rel=abs(cf["BC_textbook"] - cf["BC"]) / cf["BC"],
                         I_rel=abs(cf["I"] - I_q) / I_q, G_rel=abs(cf["G"] - G_q) / G_q,
                         mu_abs=float(np.max(np.abs(cf["mu"] - mu_q))), Sigma_abs=float(np.max(np.abs(cf["Sigma"] - Sig_q))),
                         chernoff_rel=abs(ch_cf - ch_q) / ch_q,
                         lower_le_T=bool(lowb <= T_q * (1 + 1e-9)), T_le_upper=bool(T_q <= up * (1 + 1e-9)),
                         ratio_T_upper=T_q / up, ratio_lower_T=lowb / T_q))
out["d_quadrature"] = dict(n_pairs=len(errs),
                           max_BC_rel=max(e["BC_rel"] for e in errs),
                           max_BC_textbook_rel=max(e["BC_textbook_rel"] for e in errs),
                           max_I_rel=max(e["I_rel"] for e in errs),
                           max_G_rel=max(e["G_rel"] for e in errs),
                           max_mu_abs=max(e["mu_abs"] for e in errs),
                           max_Sigma_abs=max(e["Sigma_abs"] for e in errs),
                           max_chernoff_rel=max(e["chernoff_rel"] for e in errs),
                           all_lower_le_T=all(e["lower_le_T"] for e in errs),
                           all_T_le_upper=all(e["T_le_upper"] for e in errs),
                           min_ratio_T_upper=min(e["ratio_T_upper"] for e in errs),
                           max_ratio_lower_T=max(e["ratio_lower_T"] for e in errs))

# ------------------------------------------------------------------------------------------------ (c')
mix = Mixture.from_joint(np.array([0.2, 0.3, 0.5]), rng.standard_normal((3, 5)),
                         np.array([np.eye(5) + 0.3 * (lambda Q: Q @ Q.T)(rng.standard_normal((5, 5))) for _ in range(3)]), 3)
ro, lo_, up_, pairs = seed_sandwich(mix)
cons = []
for (k, j), v in pairs.items():
    ch = np.exp(chernoff_pair_log(mix, k, j, 0.5)) / mix.M
    gc = np.exp(gcs_value(mix, k, j, np.zeros((3, 3)), np.zeros(3))) / mix.M
    cons.append(max(abs(ch - v["upper"]) / v["upper"], abs(gc - v["lower"]) / v["lower"]))
out["consistency_alpha_half_and_Lam0"] = float(max(cons))

# ------------------------------------------------------------------------------------------------ (e) symbolic
# For 0<r<1 the identities below are rational in r, so they can be checked exactly; together they give
#   BC = det(Pbar)^(-1/2) (det C+ det C-)^(-1/4) = (1-r^2)^(1/2) (1+r^2)^(-(n-1)/2) = A_n,
#   Sigma_kj[n,n] = q, hence I = 4 r^2 q A_n and the P1 upper bound q + (1/2)(1/2) I = q + r^2 q^(3/2)(1+r^2)^(-(n-1)/2).
r = sp.symbols("r", positive=True)
q = 1 - r ** 2
sym = {}
for n in range(1, 7):
    N = n + 1
    Cp = sp.Matrix(N, N, lambda a, b: r ** abs(a - b))
    Cm = sp.Matrix(N, N, lambda a, b: (-r) ** abs(a - b))
    Pp, Pm = Cp.inv(), Cm.inv()
    Pbar = (Pp + Pm) / 2
    Sig = Pbar.inv()
    sym[n] = dict(
        detCp_eq_q_pow_n=bool(sp.simplify(Cp.det() - q ** n) == 0),
        detCm_eq_q_pow_n=bool(sp.simplify(Cm.det() - q ** n) == 0),
        detPbar_eq=bool(sp.simplify(Pbar.det() - (1 + r ** 2) ** (n - 1) / q ** (n + 1)) == 0),
        Pbar_diagonal=bool(all(sp.simplify(Pbar[a, b]) == 0 for a in range(N) for b in range(N) if a != b)),
        Pbar_diag=[str(sp.factor(Pbar[i, i])) for i in range(N)],
        Sigma_nn_eq_q=bool(sp.simplify(Sig[n, n] - q) == 0),
        experts_from_cov=bool(sp.simplify((sp.Matrix(1, N, lambda a, b: r ** abs(N - b)) * Pp)
                                          - sp.Matrix(1, N, lambda a, b: r if b == n else 0)) == sp.zeros(1, N)))
out["e_symbolic_A4"] = sym

# ------------------------------------------------------------------------------------------------ (e) numeric
num = []
for rv in (0.3, 0.6, 0.9):
    qv = 1 - rv ** 2
    for n in (1, 2, 3, 5, 8, 15, 30):
        N = n + 1
        idx = np.arange(N + 1)
        lag = np.abs(idx[:, None] - idx[None, :])
        covp = rv ** lag
        covm = (-rv) ** lag
        mixA = Mixture.from_joint(np.array([0.5, 0.5]), np.zeros((2, N + 1)), np.array([covp, covm]), N)
        _, _, upA, prs = seed_sandwich(mixA)
        A4 = qv + rv ** 2 * qv ** 1.5 * (1 + rv ** 2) ** (-(n - 1) / 2)
        num.append(dict(r=rv, n=n, R_oracle=mixA.R_oracle, q=qv, upper=upA, A4=A4, rel=abs(upA - A4) / A4,
                        expert_check=float(np.max(np.abs(mixA.A[0] - np.eye(N)[-1] * rv)))))
out["e_numeric_A4"] = dict(max_rel=max(d["rel"] for d in num), max_oracle_err=max(abs(d["R_oracle"] - d["q"]) for d in num),
                           max_expert_err=max(d["expert_check"] for d in num), rows=num)

print(json.dumps(out, indent=1, default=str))
with open(os.path.join(HERE, "out", "p1_closed_form_checks.json"), "w") as fh:
    json.dump(out, fh, indent=1, default=str)
