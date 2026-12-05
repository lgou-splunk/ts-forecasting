"""Two extra checks at the key data point AR L=1024 (my independent K_1% = 5.62 [5.11, 6.11] vs the
implementer's 6.18 [5.78, 6.56]).

(i)  Implementation equivalence at L=1024: on the first 500 windows of the implementer's OWN test set
     (same seed construction), compare their scaling_lib.bank_predict with my GMRF ar_mix for K=5 and
     K=40 banks, and their fine Gauss-Legendre reference with my Simpson G=2001 reference.
(ii) Variance-reduced K_1%: phi drawn by stratified sampling (one draw per each of N equal-width strata of
     the prior), so the phi-sampling component of the Monte-Carlo variance is removed; fresh seed.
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
W = V.PHI_HI - V.PHI_LO
L = 1024
out = {}
t0 = time.time()
# ---------------- (i)
sys.path.insert(0, os.path.dirname(HERE))
import scaling_lib as sl  # noqa: E402  (object under test)
r = json.load(open(os.path.join(os.path.dirname(HERE), "results", "p1_ar_L1024.json")))
rng = np.random.default_rng(np.random.SeedSequence([r["seed"], 1, L]))
_, X, Y = sl.ar_sample(L, r["N"], rng)
X, Y = X[:500], Y[:500]
# reference evaluated with THEIR code (Kalman filter) on a composite Gauss-Legendre rule (250 uniform panels x 8);
# rebuilding their exact Jeffreys panels needs I_L on 256 nodes (~5 min at L=1024) and is not needed: both
# references are converged to ~1e-13 and only the evaluation code is under test here.
nodes, w = sl.composite_gl(np.linspace(V.PHI_LO, V.PHI_HI, 251), 8)
m_their_ref = sl.bank_predict("ar", X, nodes, np.log(w / W))[0]
xs, ws = V.simpson_grid(V.PHI_LO, V.PHI_HI, 2001)
m_my_ref = V.ar_mix(X, xs, np.log(ws / W))[0]
eq = dict(ref_max_abs_diff=float(np.abs(m_their_ref - m_my_ref).max()))
for K in (5, 40):
    bn, lq = V.midpoint_bank(K, V.PHI_LO, V.PHI_HI)
    a = sl.bank_predict("ar", X, *sl.uniform_bank(K, V.PHI_LO, V.PHI_HI))[0]   # their code
    b = V.ar_mix(X, bn, lq)[0]
    eq[f"K{K}_bank_max_abs_diff"] = float(np.abs(a - b).max())
    eq[f"K{K}_excess_theirs_code_500"] = float((np.sum((a - m_their_ref) ** 2, 1) / V.M).mean())
    eq[f"K{K}_excess_my_code_500"] = float((np.sum((b - m_my_ref) ** 2, 1) / V.M).mean())
out["i_equivalence_L1024_first500"] = eq
print("(i)", eq, f"{time.time()-t0:.1f}s", flush=True)

# ---------------- (ii)
N = 4000
rng = np.random.default_rng(np.random.SeedSequence([31337, 11, L]))
phi = V.PHI_LO + (np.arange(N) + rng.uniform(size=N)) * W / N
rng.shuffle(phi)
T = L + V.M
eps = rng.standard_normal((N, T))
s = np.empty((N, T))
s[:, 0] = eps[:, 0]
c = np.sqrt(1 - phi ** 2)
for t in range(1, T):
    s[:, t] = phi * s[:, t - 1] + c * eps[:, t]
x = s + np.sqrt(V.R) * rng.standard_normal((N, T))
X, Y = x[:, :L], x[:, L:]
mref, vref, wref, zref = V.ar_mix(X, xs, np.log(ws / W))
R = float(vref.mean())
rows = []
for K in range(3, 11):
    bn, lq = V.midpoint_bank(K, V.PHI_LO, V.PHI_HI)
    ex = np.sum((V.ar_mix(X, bn, lq)[0] - mref) ** 2, 1) / V.M
    rows.append(dict(K=K, excess=float(ex.mean()), excess_se_iid=float(ex.std(ddof=1) / np.sqrt(N))))
Kl = [q["K"] for q in rows]
k1 = V.crossing_int(Kl, [q["excess"] for q in rows], 0.01 * R)
k1lo = V.crossing_int(Kl, [q["excess"] - 2 * q["excess_se_iid"] for q in rows], 0.01 * R)[1]
k1hi = V.crossing_int(Kl, [q["excess"] + 2 * q["excess_se_iid"] for q in rows], 0.01 * R)[1]
out["ii_stratified_L1024"] = dict(N=N, R=R, R_se=float(vref.mean(1).std(ddof=1) / np.sqrt(N)), rows=rows,
                                  K1_int=k1[0], K1_interp=k1[1], K1_band_conservative=[k1lo, k1hi],
                                  idcost=float((vref - wref).mean()))
print("(ii)", json.dumps(out["ii_stratified_L1024"], default=float), f"{time.time()-t0:.1f}s", flush=True)
json.dump(out, open(os.path.join(HERE, "v_ar1024_extra.json"), "w"), indent=1, default=float)
