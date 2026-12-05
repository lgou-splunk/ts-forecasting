"""Adversarial check (math_part1_appA): independent Monte Carlo for Appendix A under the TRUE law.

Fresh seed (SeedSequence(31337)), one independent stream per (r, n) cell (not shared across n), 400,000 paths
per cell (task minimum 2e5).  For every cell:
  (a) direct estimator of Delta_n = R*_n - q:  r^2 X_n^2 sech^2(r Q_n / q)        (mean +- iid SE, ESS)
  (b) brute-force estimator: (X_{n+1} - m_n)^2 - q with m_n = r X_n tanh(r Q_n/q)  (unbiased, noisier)
  (c) MSE of r^2 X_{n-1} (claim 1 - r^4), of 0 (claim 1)
and z-scores against the exact deterministic values from indep_appA_exact.py (results_indep_appA_exact.json).
Extra: OLS of X_{n+1} on the FULL history (n = 8), fresh paths -> checks finding 14 (best linear predictor
from the whole history is r^2 X_{n-1}, R_lin = 1 - r^4).
Run:  python indep_appA_mc.py
"""
import json
import os
import time

import numpy as np

for k_ in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k_, "2")
HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()
SEED = 31337
R_LIST = (0.3, 0.6, 0.9)
N_LIST = (1, 2, 4, 8, 16, 32, 64)
NP = 400_000
CH = 100_000
with open(os.path.join(HERE, "results_indep_appA_exact.json")) as fh:
    EXACT = json.load(fh)

root = np.random.SeedSequence(SEED)
cell_seeds = root.spawn(len(R_LIST) * len(N_LIST) + 3)


def sech2(u):
    e = np.exp(-2 * np.abs(u))
    return 4 * e / (1 + e) ** 2


se = lambda a: a.std(ddof=1) / np.sqrt(a.size)
print(f"=== Direct MC under the true law, {NP:,} paths per (r, n) cell, SeedSequence({SEED}); exact = F1/F2 quadrature")
print(" r    n | exact Delta_n | direct r^2 X_n^2 sech^2 +- SE (ESS)   z | brute (X_{n+1}-m_n)^2 - q +- SE   z "
      "| MSE(r^2 X_{n-1}) vs 1-r^4 | MSE(0) vs 1")
res = {}
for ir, r in enumerate(R_LIST):
    q = 1 - r * r
    sq = np.sqrt(q)
    for jn, n in enumerate(N_LIST):
        rng = np.random.default_rng(cell_seeds[ir * len(N_LIST) + jn])
        dv, bv, lv, zv = [], [], [], []
        for _ in range(NP // CH):
            J = np.where(rng.random(CH) < 0.5, 1.0, -1.0)
            x = rng.standard_normal(CH)                  # X_0 ~ N(0,1)
            xprev = np.zeros(CH)
            Q = np.zeros(CH)
            for _j in range(n):
                xn = J * r * x + sq * rng.standard_normal(CH)
                Q += x * xn
                xprev, x = x, xn
            W = r * Q / q
            xnext = J * r * x + sq * rng.standard_normal(CH)
            m = r * x * np.tanh(W)
            dv.append(r * r * x * x * sech2(W))
            bv.append((xnext - m) ** 2 - q)
            lv.append((xnext - r * r * xprev) ** 2)
            zv.append(xnext ** 2)
        dv, bv, lv, zv = map(np.concatenate, (dv, bv, lv, zv))
        ex = EXACT[f"r={r},n={n}"]["Delta_F1"]
        ess = dv.sum() ** 2 / np.sum(dv * dv)
        zd = (dv.mean() - ex) / se(dv)
        zb = (bv.mean() - ex) / se(bv)
        res[f"r={r},n={n}"] = dict(exact=ex, direct=dv.mean(), direct_se=se(dv), ess=ess, z_direct=zd,
                                   brute=bv.mean(), brute_se=se(bv), z_brute=zb, mse_lag2=lv.mean(), mse_lag2_se=se(lv),
                                   mse0=zv.mean(), mse0_se=se(zv))
        flag = "  <- rare event (ESS < 1000)" if ess < 1000 else ""
        print(f"{r:.1f} {n:4d} | {ex:.6e} | {dv.mean():.6e} +- {se(dv):.1e} ({ess:9.0f}) {zd:+6.2f} | "
              f"{bv.mean():+.5f} +- {se(bv):.5f} {zb:+6.2f} | {lv.mean():.5f}+-{se(lv):.5f} ({1 - r ** 4:.5f}) | "
              f"{zv.mean():.4f}+-{se(zv):.4f}{flag}")
zd_all = np.array([v["z_direct"] for v in res.values() if v["ess"] >= 1000])
zb_all = np.array([v["z_brute"] for v in res.values()])
print(f"direct estimator, cells with ESS >= 1000: {zd_all.size}, max|z| = {np.abs(zd_all).max():.2f}, sum z^2 = {np.sum(zd_all ** 2):.1f}")
print(f"brute-force estimator, all {zb_all.size} cells: max|z| = {np.abs(zb_all).max():.2f}, sum z^2 = {np.sum(zb_all ** 2):.1f}")

# ---------------- finding 14: OLS on the full history
print("\n=== OLS of X_{n+1} on (X_0..X_n), n = 8, 1,000,000 fresh paths per r (finding 14: coefficients (0,..,0,r^2,0))")
for k, r in enumerate(R_LIST):
    q = 1 - r * r
    rng = np.random.default_rng(cell_seeds[-3 + k])
    n, N = 8, 1_000_000
    J = np.where(rng.random(N) < 0.5, 1.0, -1.0)
    X = np.empty((N, n + 2))
    X[:, 0] = rng.standard_normal(N)
    for j in range(n + 1):
        X[:, j + 1] = J * r * X[:, j] + np.sqrt(q) * rng.standard_normal(N)
    coef, *_ = np.linalg.lstsq(X[:, :n + 1], X[:, n + 1], rcond=None)
    resid = X[:, n + 1] - X[:, :n + 1] @ coef
    print(f" r={r}: coef = {np.array2string(coef, precision=4, suppress_small=True)}  (r^2 = {r * r:.4f} at lag 2); "
          f"in-sample MSE = {np.mean(resid ** 2):.5f} vs 1 - r^4 = {1 - r ** 4:.5f}")
with open(os.path.join(HERE, "results_indep_appA_mc.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(f"\nwrote results_indep_appA_mc.json   [elapsed {time.time() - T0:.1f}s]")
