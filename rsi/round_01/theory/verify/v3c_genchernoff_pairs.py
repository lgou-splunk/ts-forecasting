"""Verifier: per-pair re-optimisation of the generalised Chernoff bound on the prototype (own objective, Nelder-Mead
multi-start), cross-checked by evaluating the IMPLEMENTER's genchernoff_pair_log at the verifier's optimal theta."""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
from vlib import Mix, gint, LOG2PI
import p1_lib as P1
pm, bank = P1.prototype_mixture()
K, L, M = pm.K, pm.L, pm.M
mix = Mix.from_joint(np.full(K, 1 / K), np.zeros((K, L + M)), np.stack([b["covariance"] for b in bank]), L)
logpi = np.log(mix.pi)
impl = json.load(open(os.path.join(HERE, "..", "out", "p1_prototype_tighten.json")))
names = [b["name"] for b in bank]
ipp = {d["pair"]: d for d in impl["per_pair"]}


def gc_log(k, j, theta):
    e = -theta.copy(); e[k] += 1; e[j] += 1
    P = np.einsum("l,lij->ij", e, mix.P)
    c = float(np.sum(e * (logpi - 0.5 * L * LOG2PI - 0.5 * mix.ld)))
    r = gint(P, np.zeros(L), c, mix.A[k] - mix.A[j], np.zeros(M))
    if r is None:
        return np.inf
    pos = theta > 0
    return float(np.sum(theta[pos] * np.log(theta[pos])) + r[0] + np.log(r[1]))


rng = np.random.default_rng(13579)
rows, tot_own, tot_impl = [], 0.0, 0.0
for k in range(K):
    for j in range(k + 1, K):
        best = (np.inf, None)
        starts = []
        for a in np.linspace(0.1, 0.9, 9):
            z0 = np.full(K, -10.0); z0[k] = np.log(1 - a); z0[j] = np.log(a); starts.append(z0)
        starts += [rng.normal(size=K) * 2 for _ in range(16)]
        for z0 in starts:
            f = lambda zz: min(gc_log(k, j, np.exp(zz - logsumexp(zz))), 1e6)
            if f(z0) >= 1e6:
                continue
            r = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=10000, xatol=1e-10, fatol=1e-13))
            r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=10000, xatol=1e-10, fatol=1e-13))
            if r.fun < best[0]:
                best = (r.fun, np.exp(r.x - logsumexp(r.x)))
        th = best[1]
        impl_at_mine = P1.genchernoff_pair_log(pm, k, j, th)          # implementer's code at the verifier's theta
        own = np.exp(best[0]) / M
        nm = f"{names[k]}-{names[j]}"
        rows.append(dict(pair=nm, own_term=own, impl_code_at_own_theta=float(np.exp(impl_at_mine) / M),
                         impl_reported=ipp[nm]["genchernoff"], truth_IS=ipp[nm]["truth_IS"], theta=np.round(th, 4).tolist()))
        tot_own += own; tot_impl += ipp[nm]["genchernoff"]
        print(rows[-1], flush=True)
out = dict(own_total=mix.R_oracle + tot_own, impl_total=mix.R_oracle + tot_impl, rows=rows,
           own_ID_ratio=tot_own / 0.02038, impl_ID_ratio=tot_impl / 0.02038)
json.dump(out, open(os.path.join(HERE, "out_v3c_genchernoff_pairs.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
