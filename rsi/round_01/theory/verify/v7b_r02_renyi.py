"""Verifier: closed-form geometric-mixture Renyi bound D_a(Q||P) with a feasibility phase (own code), the Hoelder-Renyi
bound for the trained student with OWN in-prior moments (4e6 fresh prior histories, seed 555777 as in v7), and the
implementer's moment values for comparison."""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
__file__v7 = os.path.join(HERE, "v7_r02.py")
src = open(__file__v7).read()
exec(src[:src.index("out = {}")].replace("HERE = os.path.dirname(os.path.abspath(__file__))", "HERE = '%s'" % HERE))
t0 = time.time()


def renyi_upper_feasible(a, PQ, ldQ, rng):
    lmin = lambda lam: np.linalg.eigvalsh(a * PQ - (a - 1) * np.einsum("k,kij->ij", lam, Pk)).min()
    starts = []
    for k0 in range(K):
        z0 = np.full(K, -6.0); z0[k0] = 0.0
        r = minimize(lambda z: -lmin(np.exp(z - logsumexp(z))), z0, method="Nelder-Mead", options=dict(maxiter=4000))
        if -r.fun > 0:
            starts.append(r.x)
    best = (np.inf, None)
    for z0 in starts + [rng.normal(size=K) for _ in range(10)]:
        f = lambda z: min(renyi_geo(a, PQ, ldQ, np.exp(z - logsumexp(z))), 1e6)
        if f(z0) >= 1e6:
            continue
        r = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-9, fatol=1e-12))
        r = minimize(f, r.x, method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-9, fatol=1e-12))
        if r.fun < best[0]:
            best = (float(r.fun), np.exp(r.x - logsumexp(r.x)))
    return best


rngP = np.random.default_rng(555777)
uP = []
for c in range(20):
    Z, _ = sample(bank, pi, 200_000, rngP)
    X = Z[:, :L]
    uP.append(np.sum((student(X) - bayes_prediction(X, bank, pi)[0]) ** 2, axis=1) / M)
uP = np.concatenate(uP)
impl = json.load(open(os.path.join(HERE, "..", "out", "r02_transfer.json")))
measured = dict(Q_AR05=0.01136836870999989, Q_SIN12=None, Q_RBF=None)
out = {}
for name, Cf in QS.items():
    CQ = Cf[:L, :L]
    PQ = np.linalg.inv(CQ); PQ = 0.5 * (PQ + PQ.T)
    ldQ = np.linalg.slogdet(CQ)[1]
    rows = []
    impl_rows = {r["a"]: r for r in impl[name]["holder_rows"]}
    for a in (1.1, 1.15, 1.2, 1.25, 1.5, 1.75, 2.0, 2.25, 4.0, 6.0):
        Dub, lam = renyi_upper_feasible(a, PQ, ldQ, np.random.default_rng(3))
        ap = a / (a - 1)
        mom = float(np.mean(uP ** ap) ** (1 / ap))
        ir = impl_rows.get(a)
        rows.append(dict(a=a, D_a_upper_own=Dub, D_a_upper_impl=None if ir is None else ir["D_a_upper"], moment_own=mom,
                         moment_impl=None if ir is None else ir["moment"],
                         bound_own=float(mom * np.exp((a - 1) / a * Dub)) if np.isfinite(Dub) else None,
                         bound_impl=None if ir is None else ir["bound_with_upper"]))
    out[name] = dict(rows=rows, E_Q_u_impl=impl[name]["E_Q_u_measured"])
    fin = [r for r in rows if r["bound_own"] is not None]
    out[name]["best_own"] = min(fin, key=lambda r: r["bound_own"]) if fin else None
    print(f"[{time.time() - t0:.0f}s] {name}: best own {out[name]['best_own']}", flush=True)
json.dump(out, open(os.path.join(HERE, "out_v7b_r02_renyi.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
