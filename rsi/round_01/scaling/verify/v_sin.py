"""Independent re-computation of the sinusoid-frequency bank-size results (claims scaling-K-freq-linear,
scaling-jeffreys-for-density, scaling-idcost-1overL for family B).

Differences from the implementer's p1_run.py:
  * non-centred clock t = 0..L-1 with the full 2x2 Gram matrix (they use a centred clock, diagonal Gram);
  * reference = Simpson rule on a uniform frequency grid f_j = j/nfft evaluated by zero-padded FFT
    (they use composite Gauss-Legendre with direct cos/sin sums); convergence by halving nfft;
  * new test sets: seed SeedSequence([31337, 2, L]), different N.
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

W = V.F_HI - V.F_LO
R0 = 1.1


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def expert(f, L):
    t = np.arange(L)
    tf = np.arange(L, L + V.M)
    Phi = np.stack([np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)], 1)
    Phf = np.stack([np.cos(2 * np.pi * f * tf), np.sin(2 * np.pi * f * tf)], 1)
    D = V.R * np.eye(2) + Phi.T @ Phi
    return Phf @ np.linalg.solve(D, Phi.T), Phi


def sensitivity(f, L, d=None):
    d = d or 1e-5 / L
    Ap, _ = expert(f + d, L)
    Am, _ = expert(f - d, L)
    _, Phi = expert(f, L)
    dA = (Ap - Am) / (2 * d)
    return (np.sum((dA @ Phi) ** 2) + V.R * np.sum(dA ** 2)) / V.M


def main():
    cfg = {16: (20000, 5000, np.unique(np.round(10 * 2 ** (np.arange(0, 34) / 6))).astype(int)),
           64: (8000, 40000, np.unique(np.round(60 * 2 ** (np.arange(0, 32) / 6))).astype(int)),
           256: (3000, 327680, np.unique(np.round(320 * 2 ** (np.arange(0, 33) / 6))).astype(int)),
           1024: (600, 2621440, np.unique(np.round(1600 * 2 ** (np.arange(0, 25) / 6))).astype(int))}
    Ls = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [16, 64, 256]
    for L in Ls:
        t0 = time.time()
        N, nfft, Ks = cfg[L]
        rng = np.random.default_rng(np.random.SeedSequence([31337, 2, L]))
        (f_true, a_true, b_true), X, Y = V.sin_sample(L, N, rng)
        res = dict(L=L, N=N, seed=[31337, 2, L], nfft_fine=nfft, nfft_coarse=nfft // 2)
        ts = time.time()
        mref, vref, wref, zref = V.sin_reference_fft(X, nfft, rule="simpson")
        log(f"L={L} ref fine nfft={nfft} ({int(0.2*nfft)+1} nodes) {time.time()-ts:.1f}s")
        ts = time.time()
        mco, vco, wco, zco = V.sin_reference_fft(X, nfft // 2, rule="simpson")
        log(f"L={L} ref coarse {time.time()-ts:.1f}s")
        conv = np.sum((mref - mco) ** 2, 1) / V.M
        R = float(vref.mean())
        mse = np.mean((Y - mref) ** 2, 1)
        between = (vref - wref).mean(1)
        res.update(R_Bayes_predvar=R, R_Bayes_predvar_se=float(vref.mean(1).std(ddof=1) / np.sqrt(N)),
                   R_Bayes_mse=float(mse.mean()), R_Bayes_mse_se=float(mse.std(ddof=1) / np.sqrt(N)),
                   idcost=float(between.mean()), idcost_se=float(between.std(ddof=1) / np.sqrt(N)),
                   grid_conv_mean_sq=float(conv.mean()), grid_conv_max_abs=float(np.abs(mref - mco).max()),
                   grid_conv_logZ_max=float(np.abs(zref - zco).max()))
        log(f"L={L} R={R:.5f} mse={mse.mean():.5f}+-{res['R_Bayes_mse_se']:.5f} idcost={between.mean():.6f}+-{res['idcost_se']:.6f} "
            f"grid conv {conv.mean():.2e} max {np.abs(mref-mco).max():.2e} logZ {res['grid_conv_logZ_max']:.1e}")
        rows = []
        for K in Ks:
            nodes, lq = V.midpoint_bank(int(K), V.F_LO, V.F_HI)
            mK, vK, wK, zK = V.sin_mix_nodes(X, nodes, lq)
            ex = np.sum((mK - mref) ** 2, 1) / V.M
            dl = np.mean((Y - mK) ** 2, 1) - mse
            kl = zref - zK
            rows.append(dict(K=int(K), excess=float(ex.mean()), excess_se=float(ex.std(ddof=1) / np.sqrt(N)),
                             paired_mse_diff=float(dl.mean()), paired_mse_diff_se=float(dl.std(ddof=1) / np.sqrt(N)),
                             KL=float(kl.mean()), KL_se=float(kl.std(ddof=1) / np.sqrt(N))))
        Kl = [r["K"] for r in rows]
        e = [r["excess"] for r in rows]
        out = {}
        for nm, thr in (("1pct", 0.01 * R), ("0.1pct", 0.001 * R), ("1pct_forecastable", 0.01 * (R0 - R)),
                        ("10pct_idcost", 0.1 * res["idcost"])):
            kint, kinterp = V.crossing_int(Kl, e, thr)
            lo_ = V.crossing_int(Kl, [r["excess"] - 2 * r["excess_se"] for r in rows], thr)[1]
            hi_ = V.crossing_int(Kl, [r["excess"] + 2 * r["excess_se"] for r in rows], thr)[1]
            out[nm] = dict(K_int=kint, K_interp=kinterp, K_interp_2se=[lo_, hi_])
        out["KL0.01"] = dict(zip(("K_int", "K_interp"), V.crossing_int(Kl, [r["KL"] for r in rows], 0.01)))
        res["rows"] = rows
        res["K"] = out
        log(f"L={L} K1% {out['1pct']['K_interp']:.1f} band {np.round(out['1pct']['K_interp_2se'],1)} | "
            f"K0.1% {out['0.1pct']['K_interp']:.1f} | K1%fc {out['1pct_forecastable']['K_interp']:.1f} | "
            f"10%idc {out['10pct_idcost']['K_interp']:.1f} | KL0.01 {out['KL0.01']['K_interp']:.1f}")
        # sensitivity at a few frequencies (my own finite differences, non-centred clock)
        fs = np.linspace(V.F_LO + 0.005, V.F_HI - 0.005, 9)
        s = np.array([sensitivity(fi, L) for fi in fs])
        res["sensitivity_samples"] = dict(f=fs.tolist(), s=s.tolist(), s_over_pi2L2=(s / (np.pi ** 2 * L ** 2)).tolist())
        log(f"L={L} s/(pi^2 L^2) at 9 freqs: {np.round(s/(np.pi**2*L**2),4)}  total {time.time()-t0:.1f}s")
        res["elapsed_s"] = time.time() - t0
        json.dump(res, open(os.path.join(HERE, f"v_sin_L{L}.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
