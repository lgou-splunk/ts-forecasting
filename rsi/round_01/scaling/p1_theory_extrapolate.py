"""Theory-only extrapolation of the bank size K_eps(L) for uniform (equal-width midpoint) banks,
using the closed-form excess predictor validated against Monte Carlo at L <= 1024 (AR) / L <= 256
(sinusoid; see p1_run outputs):
    excess(K) ~ (1/W) int s_L(theta) sigma_L(theta)^2 Ghat(h / sigma_L(theta)) dtheta,  h = W/K,
(sinusoid: averaged over the amplitude, sigma(A) = sigma_bar/sqrt(E), E = A^2/2 ~ Exp(1)).
Thresholds use R_L ~ R_oracle(known theta) + E[s sigma^2] (leading-order identification cost).
AR at L > 1024 uses the Whittle Fisher information (exact/Whittle ratio -> 1 as L grows; checked
in test_lib.log) and s_L = s_1024 (s_L is L-independent to 4 digits for L >= 64, see p1 results)."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaling_lib as sl  # noqa: E402

rr = np.exp(np.linspace(np.log(0.3), np.log(400), 160))
Gh = np.array([sl.grid_mean_error_factor(r) for r in rr])


def Ghat(r):
    r = np.asarray(r, float)
    out = np.exp(np.interp(np.log(np.clip(r, rr[0], rr[-1])), np.log(rr), np.log(np.maximum(Gh, 1e-300))))
    out = np.where(r > rr[-1], r ** 2 / 12, out)
    return np.where(r < rr[0], 0.0, out)


Eexp = -np.log((np.arange(64) + 0.5) / 64)


def sin_oracle(f, L):
    th, tf = sl.sin_clock(L)
    w = 2 * np.pi * f
    G11, G22 = sl.sin_gram(np.array([f]), L)
    c, s = np.cos(w * tf), np.sin(w * tf)
    V = c ** 2 * sl.NOISE / (sl.NOISE + G11) + s ** 2 * sl.NOISE / (sl.NOISE + G22) + sl.NOISE
    return float(V.mean())


def curves(fam, L, s_ar_cache):
    lo, hi = (sl.PHI_LO, sl.PHI_HI) if fam == "ar" else (sl.F_LO, sl.F_HI)
    W = hi - lo
    nodes, wq = sl.composite_gl(np.linspace(lo, hi, 33), 8)
    if fam == "ar":
        if L <= 1024:
            I = np.array([sl.ar_fisher_exact(p, L) for p in nodes]) if L <= 256 else \
                np.array([sl.ar_fisher_whittle(p, L) for p in nodes]) * s_ar_cache["whittle_corr"][L]
        else:
            I = np.array([sl.ar_fisher_whittle(p, L) for p in nodes])
        s = s_ar_cache["s"]
        orc = s_ar_cache["oracle"]
    else:
        I = sl.sin_fisher(nodes, L)
        s = sl.sin_sensitivity(nodes, L)
        orc = np.array([sin_oracle(f, L) for f in nodes])
    sig = 1 / np.sqrt(I)
    R_or = float(np.sum(wq * orc) / W)
    idc = float(np.sum(wq * s * sig ** 2) / W)
    R = R_or + idc
    J = float(np.sum(wq * np.sqrt(I)))
    smean = float(np.sum(wq * s) / W)
    Ks = np.unique(np.round(np.exp(np.linspace(np.log(2), np.log(4e5), 600))).astype(int))
    ex = []
    for K in Ks:
        h = W / K
        if fam == "ar":
            v = s * sig ** 2 * Ghat(h / sig)
        else:
            v = s * sig ** 2 * np.mean(Ghat((h / sig)[:, None] * np.sqrt(Eexp)[None, :]), axis=1)
        ex.append(float(np.sum(wq * v) / W))
    ex = np.array(ex)
    out = dict(L=L, J=J, s_mean=smean, R_oracle=R_or, idcost_theory=idc, R_theory=R)
    for name, eps in (("1pct", 0.01), ("0.1pct", 0.001)):
        out[f"K_{name}"] = sl.first_crossing(Ks, ex, eps * R)[0]
        out[f"K_quant_{name}"] = float(W * np.sqrt(smean / (12 * eps * R)))
    return out


def main():
    res = {}
    # AR caches: sensitivity and oracle at L = 1024 (L-independent beyond ~64), Whittle correction
    nodes, _ = sl.composite_gl(np.linspace(sl.PHI_LO, sl.PHI_HI, 33), 8)
    s = np.array([sl.ar_sensitivity_analytic(p, 256) for p in nodes])
    orc = []
    for p in nodes:
        A, C = sl.ar_expert(p, 256)
        orc.append(np.trace(C[256:, 256:] - A @ C[256:, :256].T) / sl.M)
    cache = dict(s=s, oracle=np.array(orc), whittle_corr={1024: 1.0})
    for fam, Ls in (("ar", [16, 64, 256, 1024, 4096, 16384, 65536]),
                    ("sin", [16, 64, 256, 1024, 4096, 16384])):
        rows = []
        for L in Ls:
            r = curves(fam, L, cache)
            rows.append(r)
            print(f"{fam} L={L:6d} J={r['J']:10.1f} s={r['s_mean']:10.4g} R~{r['R_theory']:.5f} "
                  f"K1%={r['K_1pct']:9.1f} (quant {r['K_quant_1pct']:9.1f}) K0.1%={r['K_0.1pct']:9.1f} "
                  f"(quant {r['K_quant_0.1pct']:9.1f})", flush=True)
        res[fam] = rows
    with open(os.path.join(HERE, "results", "p1_theory_extrapolation.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
