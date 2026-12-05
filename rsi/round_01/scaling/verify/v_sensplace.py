"""Sensitivity-quantile (Bennett, density ~ s^(1/3)) placement for the AR family at L=16 and 64, my own code
(dense sensitivity, GMRF likelihood, Simpson reference), fresh test sets (same seeds as v_ar.py)."""
import os, sys, json
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v_lib as V
from v_ar import sensitivity
W = V.PHI_HI - V.PHI_LO
out = {}
for L, N, G in ((16, 20000, 801), (64, 12000, 1001)):
    rng = np.random.default_rng(np.random.SeedSequence([31337, 1, L]))
    _, X, Y = V.ar_sample(L, N, rng)
    x, w = V.simpson_grid(V.PHI_LO, V.PHI_HI, G)
    mref, vref, _, _ = V.ar_mix(X, x, np.log(w / W))
    R = float(vref.mean())
    gp = np.linspace(V.PHI_LO, V.PHI_HI, 381)
    s = np.array([sensitivity(p, L) for p in gp])
    fine = np.linspace(V.PHI_LO, V.PHI_HI, 4001)
    d = np.exp(np.interp(fine, gp, np.log(s))) ** (1 / 3)
    cum = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(fine))]); cum /= cum[-1]
    rows = []
    for K in range(2, 17):
        e = np.interp(np.linspace(0, 1, K + 1), cum, fine); e[0], e[-1] = V.PHI_LO, V.PHI_HI
        nodes, lq = 0.5 * (e[1:] + e[:-1]), np.log(np.diff(e) / W)
        ex = np.sum((V.ar_mix(X, nodes, lq)[0] - mref) ** 2, 1) / V.M
        rows.append(dict(K=K, excess=float(ex.mean()), se=float(ex.std(ddof=1) / np.sqrt(N))))
    k1 = V.crossing_int([r["K"] for r in rows], [r["excess"] for r in rows], 0.01 * R)
    k01 = V.crossing_int([r["K"] for r in rows], [r["excess"] for r in rows], 0.001 * R)
    out[f"L{L}"] = dict(R=R, rows=rows, K1_int=k1[0], K1_interp=k1[1], K01_int=k01[0], K01_interp=k01[1])
    print(L, "sensitivity placement K1%", k1, "K0.1%", k01, flush=True)
json.dump(out, open(os.path.join(HERE, "v_sensplace.json"), "w"), indent=1)
