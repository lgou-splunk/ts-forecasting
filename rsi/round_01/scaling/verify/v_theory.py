"""Independent check of the excess law (*) of claim scaling-excess-law.

1. Ghat(r) re-implemented (random grid offset u on 2000 midpoints, |k| <= 60/r + 10 nodes) and compared with
   the two analytic limits: r^2/12 and (8 pi^2/r^2) exp(-4 pi^2/r^2) (Poisson summation, derived by hand:
   delta(u) ~ -(4 pi/r) sin(2 pi u) exp(-2 pi^2/r^2) => E_u delta^2 = (8 pi^2/r^2) exp(-4 pi^2/r^2)).
2. Theory K_1% for uniform banks from (*) with MY OWN Fisher information and sensitivity (dense algebra,
   AR at L=16,64; sinusoid at L=16,64 averaged over the amplitude E = A^2/2 ~ Exp(1)), to compare with the
   implementer's theory values (AR 4.86, 5.85; sinusoid 37.56, 215.54).
"""
import os
import sys
import json
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v_lib as V  # noqa: E402
from v_ar import fisher_exact as ar_fisher, sensitivity as ar_sens, oracle_risk as ar_oracle  # noqa: E402
from v_sin import sensitivity as sin_sens, expert as sin_expert  # noqa: E402


def ghat(r, nu=2000):
    kmax = int(np.ceil(60.0 / r)) + 10
    u = (np.arange(nu) + 0.5) / nu
    k = np.arange(-kmax, kmax + 1)
    z = (k[None, :] - u[:, None]) * r
    lw = -0.5 * z * z
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw)
    d = (w * z).sum(1) / w.sum(1)
    return float(np.mean(d * d))


def sin_fisher(f, L):
    t = np.arange(L)
    w = 2 * np.pi * f
    lag = np.subtract.outer(t, t).astype(float)
    C = np.cos(w * lag) + V.R * np.eye(L)
    dC = -2 * np.pi * lag * np.sin(w * lag)
    Z = np.linalg.solve(C, dC)
    return 0.5 * np.sum(Z * Z.T)


def sin_oracle(f, L):
    A, Phi = sin_expert(f, L)
    t = np.arange(L + V.M)
    C = np.cos(2 * np.pi * f * np.subtract.outer(t, t)) + V.R * np.eye(L + V.M)
    return np.trace(C[L:, L:] - A @ C[L:, :L].T) / V.M


def main():
    out = {}
    rr = np.exp(np.linspace(np.log(0.3), np.log(300), 120))
    G = np.array([ghat(r) for r in rr])
    chk = []
    for r in (0.8, 1.0, 1.5, 2.0, 3.0, 6.0, 30.0, 100.0):
        g = ghat(r)
        chk.append(dict(r=r, Ghat=g, small_r=8 * np.pi ** 2 / r ** 2 * np.exp(-4 * np.pi ** 2 / r ** 2), quant=r * r / 12))
    out["ghat_check"] = chk
    print(json.dumps(chk, indent=0), flush=True)

    def Gh(x):
        x = np.asarray(x, float)
        v = np.exp(np.interp(np.log(np.clip(x, rr[0], rr[-1])), np.log(rr), np.log(np.maximum(G, 1e-300))))
        v = np.where(x > rr[-1], x * x / 12, v)
        return np.where(x < rr[0], 0.0, v)

    Eq = -np.log((np.arange(200) + 0.5) / 200)       # Exp(1) quantiles
    res = {}
    for fam, L in (("ar", 16), ("ar", 64), ("sin", 16), ("sin", 64)):
        lo, hi = (V.PHI_LO, V.PHI_HI) if fam == "ar" else (V.F_LO, V.F_HI)
        W = hi - lo
        th = np.linspace(lo, hi, 161)
        if fam == "ar":
            I = np.array([ar_fisher(p, L) for p in th])
            s = np.array([ar_sens(p, L) for p in th])
            orc = np.array([ar_oracle(p, L) for p in th])
        else:
            I = np.array([sin_fisher(f, L) for f in th])
            s = np.array([sin_sens(f, L) for f in th])
            orc = np.array([sin_oracle(f, L) for f in th])
        sig = 1 / np.sqrt(I)
        R_or = np.trapezoid(orc, th) / W
        idc = np.trapezoid(s * sig ** 2, th) / W
        R = R_or + idc
        Ks = np.unique(np.round(np.exp(np.linspace(np.log(2), np.log(4000), 800))).astype(int))
        ex = []
        for K in Ks:
            h = W / K
            if fam == "ar":
                v = s * sig ** 2 * Gh(h / sig)
            else:
                v = s * sig ** 2 * np.mean(Gh((h / sig)[:, None] * np.sqrt(Eq)[None, :]), 1)
            ex.append(np.trapezoid(v, th) / W)
        ex = np.array(ex)
        k1 = V.crossing_int(Ks, ex, 0.01 * R)[1]
        k01 = V.crossing_int(Ks, ex, 0.001 * R)[1]
        res[f"{fam}_L{L}"] = dict(R_theory=float(R), idcost_theory=float(idc), J=float(np.trapezoid(np.sqrt(I), th)),
                                  s_mean=float(np.trapezoid(s, th) / W), K1pct_theory=k1, K0p1pct_theory=k01)
        print(fam, L, res[f"{fam}_L{L}"], flush=True)
    out["theory"] = res
    json.dump(out, open(os.path.join(HERE, "v_theory.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
