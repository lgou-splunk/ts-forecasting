"""Finiteness thresholds for D_a(Q || P_k): a P_Q - (a-1) P_k > 0  iff  a < a_k* = 1/(1 - rho_k),
rho_k = lambda_min(P_k^{-1/2} P_Q P_k^{-1/2}) = min_v v'P_Q v / v'P_k v  (a_k* = inf if rho_k >= 1).
Also the best geometric-mixture threshold over lambda (bisection on a, LP-free: maximise lambda_min over lambda by Nelder-Mead)."""
import os, sys, json
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p1_lib import prototype_mixture
mix, bank = prototype_mixture()
L, M, K = mix.L, mix.M, mix.K
t = np.arange(-L + 1, M + 1, dtype=float)
lag = t[:, None] - t[None, :]
QS = {"Q_AR05": 0.5 ** np.abs(lag) + (0.1 + 1e-10) * np.eye(L + M),
      "Q_SIN12": np.cos(2 * np.pi * lag / 12) + (0.1 + 1e-10) * np.eye(L + M), "Q_RBF": bank[5]["covariance"]}
out = {}
for name, C in QS.items():
    PQ = np.linalg.inv(C[:L, :L])
    rows = {}
    for k in range(K):
        rho = eigh(PQ, mix.P[k], eigvals_only=True).min()
        rows[mix.names[k]] = dict(rho=float(rho), a_star=float(1 / (1 - rho)) if rho < 1 else float("inf"))
    def lam_min(a, lam):
        return np.linalg.eigvalsh(a * PQ + (1 - a) * np.einsum("k,kij->ij", lam, mix.P)).min()
    def feasible(a):
        best = -np.inf
        for k0 in range(K):
            z0 = np.full(K, -8.0); z0[k0] = 0.0
            r = minimize(lambda z: -lam_min(a, np.exp(z - logsumexp(z))), z0, method="Nelder-Mead", options=dict(maxiter=3000))
            best = max(best, -r.fun)
        return best > 0
    lo, hi = 1.0, 50.0
    if feasible(hi):
        a_geo = float("inf")
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if feasible(mid) else (lo, mid)
        a_geo = lo
    out[name] = dict(single_component=rows, best_single=float(max(v["a_star"] for v in rows.values())), geometric_mixture_threshold=a_geo)
    print(name, "best single a*", out[name]["best_single"], "geometric", a_geo, flush=True)
json.dump(out, open(os.path.join(HERE, "out", "r02_thresholds.json"), "w"), indent=1)
