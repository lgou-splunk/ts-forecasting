"""Extra checks.
(a) My GMRF code evaluated on the implementer's OWN AR test set at L=64 (same seed construction) -> separates
    implementation differences from Monte-Carlo sampling differences in the excess curves.
(b) Boundary-tail mechanism (claim scaling-boundary-tail): compare equal-width midpoint banks with
    Gauss-Legendre banks (nodes/weights of the K-point GL rule on the prior interval) at L=16 on my test set.
    If the K^-4 tail is a boundary (Euler-Maclaurin) effect of the midpoint rule, the GL bank must decay much
    faster.  Also restrict to windows whose true phi is far from the boundary at L=1024? (not needed: GL test).
(c) Sinusoid placement (claim scaling-placement, family B): uniform vs Jeffreys-quantile banks at L=16.
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v_lib as V  # noqa: E402
from v_theory import sin_fisher  # noqa: E402

out = {}
# ---------------- (a)
sys.path.insert(0, os.path.dirname(HERE))
import scaling_lib as sl  # implementer's sampler only, to regenerate THEIR test set  # noqa: E402
L = 64
r = json.load(open(os.path.join(os.path.dirname(HERE), "results", "p1_ar_L64.json")))
rng = np.random.default_rng(np.random.SeedSequence([r["seed"], 1, L]))
_, X, Y = sl.ar_sample(L, r["N"], rng)
t0 = time.time()
x, w = V.simpson_grid(V.PHI_LO, V.PHI_HI, 1001)
mref, vref, wref, zref = V.ar_mix(X, x, np.log(w / (V.PHI_HI - V.PHI_LO)))
theirs = {q["K"]: q for q in r["banks"]["uniform"]}
rows = []
for K in (4, 5, 6, 8, 12, 20, 40, 76):
    nodes, lq = V.midpoint_bank(K, V.PHI_LO, V.PHI_HI)
    mK = V.ar_mix(X, nodes, lq)[0]
    ex = np.sum((mK - mref) ** 2, 1) / V.M
    rows.append(dict(K=K, mine_on_their_testset=float(ex.mean()), theirs=theirs[K]["excess"]))
out["a_their_testset_L64"] = dict(R_mine=float(vref.mean()), R_theirs=r["reference"]["R_Bayes_from_predictive_variance"],
                                  rows=rows, elapsed_s=time.time() - t0)
print("(a)", json.dumps(out["a_their_testset_L64"], indent=0), flush=True)

# ---------------- (b)
L = 16
rng = np.random.default_rng(np.random.SeedSequence([31337, 1, L]))
_, X, Y = V.ar_sample(L, 20000, rng)
x, w = V.simpson_grid(V.PHI_LO, V.PHI_HI, 1601)
W = V.PHI_HI - V.PHI_LO
mref = V.ar_mix(X, x, np.log(w / W))[0]
rows = []
for K in (8, 12, 16, 20, 24, 32, 40, 48, 64, 76, 96):
    nodes, lq = V.midpoint_bank(K, V.PHI_LO, V.PHI_HI)
    e_mid = float((np.sum((V.ar_mix(X, nodes, lq)[0] - mref) ** 2, 1) / V.M).mean())
    g, gw = np.polynomial.legendre.leggauss(K)
    gn = V.PHI_LO + 0.5 * W * (g + 1)
    e_gl = float((np.sum((V.ar_mix(X, gn, np.log(0.5 * gw))[0] - mref) ** 2, 1) / V.M).mean())
    rows.append(dict(K=K, midpoint=e_mid, gauss_legendre=e_gl))
    print(f"(b) K={K}: midpoint {e_mid:.3e}  GL {e_gl:.3e}", flush=True)
ks = np.array([q["K"] for q in rows], float)
em = np.array([q["midpoint"] for q in rows])
sel = ks >= 40
slope = float(np.polyfit(np.log(ks[sel]), np.log(em[sel]), 1)[0])
out["b_boundary_tail_L16"] = dict(rows=rows, midpoint_loglog_slope_K_ge_40=slope)
print("(b) midpoint log-log slope K>=40:", slope, flush=True)

# ---------------- (c)
L = 16
rng = np.random.default_rng(np.random.SeedSequence([31337, 2, L]))
_, X, Y = V.sin_sample(L, 20000, rng)
mref, vref, _, _ = V.sin_reference_fft(X, 5000)
R = float(vref.mean())
fg = np.linspace(V.F_LO, V.F_HI, 121)
I = np.array([sin_fisher(f, L) for f in fg])
fine = np.linspace(V.F_LO, V.F_HI, 4001)
d = np.sqrt(np.exp(np.interp(fine, fg, np.log(I))))
cum = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(fine))])
cum /= cum[-1]
rows = []
for K in (30, 34, 36, 38, 40, 42, 46, 50):
    nu, lqu = V.midpoint_bank(K, V.F_LO, V.F_HI)
    e = np.interp(np.linspace(0, 1, K + 1), cum, fine)
    e[0], e[-1] = V.F_LO, V.F_HI
    nj, lqj = 0.5 * (e[1:] + e[:-1]), np.log(np.diff(e) / (V.F_HI - V.F_LO))
    eu = float((np.sum((V.sin_mix_nodes(X, nu, lqu)[0] - mref) ** 2, 1) / V.M).mean())
    ej = float((np.sum((V.sin_mix_nodes(X, nj, lqj)[0] - mref) ** 2, 1) / V.M).mean())
    rows.append(dict(K=K, uniform=eu, jeffreys=ej))
kU = V.crossing_int([q["K"] for q in rows], [q["uniform"] for q in rows], 0.01 * R)[1]
kJ = V.crossing_int([q["K"] for q in rows], [q["jeffreys"] for q in rows], 0.01 * R)[1]
out["c_sin_placement_L16"] = dict(rows=rows, K1_uniform=kU, K1_jeffreys=kJ, fisher_range=[float(I.min()), float(I.max())])
print("(c)", kU, kJ, I.min(), I.max(), flush=True)
json.dump(out, open(os.path.join(HERE, "v_extra.json"), "w"), indent=1, default=float)
