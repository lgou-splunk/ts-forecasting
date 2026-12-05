"""Independent re-computation of the AR(1)-coefficient bank-size results (claims scaling-K-AR-saturates,
scaling-jeffreys-for-density, scaling-placement, scaling-boundary-tail, scaling-idcost-1overL).

Differences from the implementer's p1_run.py:
  * likelihood / forecasts by sparse-precision (GMRF, banded Cholesky) algebra, not a Kalman filter;
  * reference by composite Simpson on a UNIFORM phi grid (not Gauss-Legendre on Jeffreys panels);
    convergence checked by halving the grid;
  * new test sets: seed SeedSequence([31337, 1, L]), different N;
  * K_eps reported as the smallest INTEGER K meeting the tolerance (plus the log-log interpolated
    value for comparison with the implementer's convention);
  * Fisher information for Jeffreys placement from my own dense formula.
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


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dense_cov(phi, T):
    lag = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    return phi ** lag + V.R * np.eye(T)


def fisher_exact(phi, L):
    T = L
    lag = np.abs(np.subtract.outer(np.arange(T), np.arange(T))).astype(float)
    C = phi ** lag + V.R * np.eye(T)
    dC = np.where(lag > 0, lag * np.sign(phi) ** (lag - 1) * np.abs(phi) ** np.maximum(lag - 1, 0), 0.0) \
        if phi != 0 else (lag == 1).astype(float)
    Z = np.linalg.solve(C, dC)
    return 0.5 * np.sum(Z * Z.T)


def expert(phi, L):
    C = dense_cov(phi, L + V.M)
    A = np.linalg.solve(C[:L, :L], C[L:, :L].T).T
    return A, C


def sensitivity(phi, L, d=1e-5):
    Ap, _ = expert(phi + d, L)
    Am, _ = expert(phi - d, L)
    _, C = expert(phi, L)
    dA = (Ap - Am) / (2 * d)
    return np.einsum("ij,jk,ik->", dA, C[:L, :L], dA) / V.M


def oracle_risk(phi, L):
    A, C = expert(phi, L)
    return np.trace(C[L:, L:] - A @ C[L:, :L].T) / V.M


def jeffreys_bank(K, phis, I):
    """K cells of equal Jeffreys mass (sqrt(I) tabulated on phis), node at cell midpoint,
    weight = uniform-prior mass of the cell."""
    d = np.sqrt(I)
    cum = np.concatenate([[0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(phis))])
    cum /= cum[-1]
    e = np.interp(np.linspace(0, 1, K + 1), cum, phis)
    e[0], e[-1] = V.PHI_LO, V.PHI_HI
    return 0.5 * (e[1:] + e[:-1]), np.log(np.diff(e) / W)


def main():
    cfg = {16: (20000, 801, 401), 64: (12000, 1001, 501), 256: (8000, 2001, 1001), 1024: (4000, 4001, 2001)}
    Ls = [int(a) for a in sys.argv[1].split(",")] if len(sys.argv) > 1 else [16, 64, 256, 1024]
    allres = {}
    for L in Ls:
        t0 = time.time()
        N, Gf, Gc = cfg[L]
        rng = np.random.default_rng(np.random.SeedSequence([31337, 1, L]))
        phi_true, X, Y = V.ar_sample(L, N, rng)
        res = dict(L=L, N=N, seed=[31337, 1, L], grid_fine=Gf, grid_coarse=Gc)
        refs = {}
        for name, G in (("fine", Gf), ("coarse", Gc)):
            x, w = V.simpson_grid(V.PHI_LO, V.PHI_HI, G)
            ts = time.time()
            refs[name] = V.ar_mix(X, x, np.log(w / W))
            log(f"L={L} ref {name} G={G} {time.time()-ts:.1f}s")
        mref, vref, wref, zref = refs["fine"]
        mc = refs["coarse"][0]
        conv = np.sum((mref - mc) ** 2, 1) / V.M
        R = float(vref.mean())
        Rse = float(vref.mean(1).std(ddof=1) / np.sqrt(N))
        mse = np.mean((Y - mref) ** 2, 1)
        between = (vref - wref).mean(1)
        res.update(R_Bayes_predvar=R, R_Bayes_predvar_se=Rse, R_Bayes_mse=float(mse.mean()),
                   R_Bayes_mse_se=float(mse.std(ddof=1) / np.sqrt(N)),
                   idcost=float(between.mean()), idcost_se=float(between.std(ddof=1) / np.sqrt(N)),
                   grid_conv_mean_sq=float(conv.mean()), grid_conv_max_abs=float(np.abs(mref - mc).max()),
                   grid_conv_logZ_max_abs=float(np.abs(zref - refs["coarse"][3]).max()))
        log(f"L={L} R={R:.5f}+-{Rse:.5f} mse={mse.mean():.5f}  idcost={between.mean():.6f}+-{res['idcost_se']:.6f} "
            f"grid conv {conv.mean():.2e} max {np.abs(mref-mc).max():.2e}")
        # Fisher information on a grid for Jeffreys placement (dense, my own formula)
        nI = 97 if L <= 256 else 49
        phis = np.linspace(V.PHI_LO, V.PHI_HI, nI)
        ts = time.time()
        I = np.array([fisher_exact(p, L) for p in phis])
        fine_phi = np.linspace(V.PHI_LO, V.PHI_HI, 4001)
        I_f = np.exp(np.interp(fine_phi, phis, np.log(I)))
        J = float(np.trapezoid(np.sqrt(I_f), fine_phi))
        res["jeffreys_volume"] = J
        log(f"L={L} Fisher grid {time.time()-ts:.1f}s  J={J:.3f}")
        banks = {}
        Ks_u = list(range(2, 17)) + [18, 20, 24, 28, 32, 40, 48, 64, 76, 96, 128]
        Ks_j = list(range(2, 17)) + [18, 20, 24, 28, 32, 40, 48]
        for pl, Ks in (("uniform", Ks_u), ("jeffreys", Ks_j)):
            rows = []
            for K in Ks:
                if pl == "uniform":
                    nodes, lq = V.midpoint_bank(K, V.PHI_LO, V.PHI_HI)
                else:
                    nodes, lq = jeffreys_bank(K, fine_phi, I_f)
                mK, vK, wK, zK = V.ar_mix(X, nodes, lq)
                ex = np.sum((mK - mref) ** 2, 1) / V.M
                dl = np.mean((Y - mK) ** 2, 1) - mse
                kl = zref - zK
                rows.append(dict(K=K, excess=float(ex.mean()), excess_se=float(ex.std(ddof=1) / np.sqrt(N)),
                                 paired_mse_diff=float(dl.mean()), paired_mse_diff_se=float(dl.std(ddof=1) / np.sqrt(N)),
                                 KL=float(kl.mean()), KL_se=float(kl.std(ddof=1) / np.sqrt(N))))
            Kl = [r["K"] for r in rows]
            e = [r["excess"] for r in rows]
            out = {}
            for nm, thr in (("1pct", 0.01 * R), ("0.1pct", 0.001 * R)):
                kint, kinterp = V.crossing_int(Kl, e, thr)
                lo_ = V.crossing_int(Kl, [r["excess"] - 2 * r["excess_se"] for r in rows], thr)[1]
                hi_ = V.crossing_int(Kl, [r["excess"] + 2 * r["excess_se"] for r in rows], thr)[1]
                out[nm] = dict(K_int=kint, K_interp=kinterp, K_interp_2se=[lo_, hi_])
            kint, kinterp = V.crossing_int(Kl, [r["KL"] for r in rows], 0.01)
            out["KL0.01"] = dict(K_int=kint, K_interp=kinterp)
            kint, kinterp = V.crossing_int(Kl, e, 0.1 * res["idcost"])
            out["10pct_idcost"] = dict(K_int=kint, K_interp=kinterp)
            banks[pl] = dict(rows=rows, K=out)
            log(f"L={L} [{pl}] K1% int {out['1pct']['K_int']} interp {out['1pct']['K_interp']:.2f} "
                f"band {out['1pct']['K_interp_2se']} | K0.1% {out['0.1pct']['K_interp']:.2f} | "
                f"KL0.01 {out['KL0.01']['K_interp']:.2f} | 10%idc {out['10pct_idcost']['K_interp']:.2f}")
        res["banks"] = banks
        # sensitivity / quantization ceiling (dense; L<=256 only, s is L-independent beyond ~64)
        if L <= 256:
            gp = np.linspace(V.PHI_LO, V.PHI_HI, 381)
            s = np.array([sensitivity(p, L) for p in gp])
            s_mean = float(np.trapezoid(s, gp) / W)
            S3 = float(np.trapezoid(s ** (1 / 3), gp))
            orc = float(np.trapezoid([oracle_risk(p, L) for p in gp], gp) / W)
            res.update(sensitivity_mean=s_mean, R_oracle_known_phi=orc,
                       K_quant_uniform_1pct=float(W * np.sqrt(s_mean / (12 * 0.01 * R))),
                       K_quant_bennett_1pct=float(np.sqrt(S3 ** 3 / (12 * W * 0.01 * R))),
                       K_quant_uniform_0p1pct=float(W * np.sqrt(s_mean / (12 * 0.001 * R))))
            log(f"L={L} s_mean={s_mean:.4f} R_oracle={orc:.5f} K_quant(1%) uniform {res['K_quant_uniform_1pct']:.3f} "
                f"bennett {res['K_quant_bennett_1pct']:.3f} K_quant(0.1%) {res["K_quant_uniform_0p1pct"]:.2f}")
        res["elapsed_s"] = time.time() - t0
        allres[L] = res
        json.dump(res, open(os.path.join(HERE, f"v_ar_L{L}.json"), "w"), indent=1, default=float)
    return allres


if __name__ == "__main__":
    main()
