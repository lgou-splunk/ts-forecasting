"""Part 1 (R09): continuous-parameter priors vs K-node banks.

For family A (AR(1), phi ~ U(-.95,.95)) or B (sinusoid, f ~ U(1/20,1/4)), noise var 0.1, M = 8:
  1. draw a common test set (N windows) from the continuous prior;
  2. reference Bayes predictor by composite Gauss-Legendre quadrature over the parameter
     (two resolutions -> grid-convergence statistics; the finer one is the reference);
  3. K-node banks (uniform midpoints / Jeffreys-quantile / sensitivity-quantile), excess risk
     E||m_K - m_ref||^2/M (paired on the common test set), paired MSE difference, history KL;
  4. K_1% = smallest K with excess <= 1% of the reference Bayes risk;
  5. theory: exact Fisher information I_L(theta), Jeffreys volume J_L = int sqrt(I_L),
     predictive sensitivity s_L(theta) = E||d_theta m_theta(x)||^2/M, and the quadrature/
     quantization prediction  excess(K) ~ E_theta[ s sigma^2 Ghat(h/sigma) ].
No quantity is fitted on the test set.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import argparse
import json
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scaling_lib as sl

HERE = os.path.dirname(os.path.abspath(__file__))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------
def predict(family, X, nodes, logq):
    return sl.bank_predict(family, X, nodes, logq)


def mean_se(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["ar", "sin"], required=True)
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--N", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--ngl", type=int, default=8)
    ap.add_argument("--panels_per_sigma", type=float, default=1.0)
    ap.add_argument("--amp_factor", type=float, default=10.0,
                    help="sin: panel width resolves posteriors up to amp_factor x mean Fisher info")
    ap.add_argument("--kmax", type=int, default=None)
    ap.add_argument("--placements", default="uniform,jeffreys,sensitivity")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    fam, L = args.family, args.L
    lo, hi = (sl.PHI_LO, sl.PHI_HI) if fam == "ar" else (sl.F_LO, sl.F_HI)
    W = hi - lo
    t0 = time.time()
    res = dict(family=fam, L=L, N=args.N, seed=args.seed, M=sl.M, noise=sl.NOISE,
               prior=dict(lo=lo, hi=hi))

    # ---------------- test set ----------------
    fam_id = 1 if fam == "ar" else 2
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, fam_id, L]))
    if fam == "ar":
        theta, X, Y = sl.ar_sample(L, args.N, rng)
    else:
        (theta, a, b), X, Y = sl.sin_sample(L, args.N, rng)
    log(f"family={fam} L={L} N={args.N} sampled")

    # ---------------- theory grid: Fisher information, sensitivity, oracle risk ----------------
    gnodes, gw = sl.composite_gl(np.linspace(lo, hi, 33), 8)          # 256-point theory grid
    if fam == "ar":
        I = np.array([sl.ar_fisher_exact(p, L) for p in gnodes])
        s = np.array([sl.ar_sensitivity_analytic(p, L) for p in gnodes])
        orc = []
        for p in gnodes:
            A, C = sl.ar_expert(p, L)
            S = C[L:, L:] - A @ C[L:, :L].T
            orc.append(np.trace(S) / sl.M)
        orc = np.array(orc)
    else:
        I = sl.sin_fisher(gnodes, L)
        s = sl.sin_sensitivity(gnodes, L)
        orc = []
        for f in gnodes:
            A, Phi = sl.sin_expert(f, L)
            C = sl.sin_dense_cov(f, L + sl.M, L)
            S = C[L:, L:] - A @ C[L:, :L].T
            orc.append(np.trace(S) / sl.M)
        orc = np.array(orc)
    J = float(np.sum(gw * np.sqrt(I)))
    R_oracle_known_theta = float(np.sum(gw * orc) / W)
    s_mean = float(np.sum(gw * s) / W)
    res["theory"] = dict(jeffreys_volume=J, R_oracle_known_theta=R_oracle_known_theta,
                         sensitivity_mean=s_mean,
                         fisher_min=float(I.min()), fisher_max=float(I.max()),
                         sigma_post_median=float(np.median(1 / np.sqrt(I))),
                         sensitivity_min=float(s.min()), sensitivity_max=float(s.max()))
    log(f"theory: J={J:.3f} R_oracle(known theta)={R_oracle_known_theta:.5f} s_mean={s_mean:.4g} "
        f"I in [{I.min():.4g},{I.max():.4g}]  ({time.time()-t0:.1f}s)")

    # dense tabulation for placements (interpolate log I and log s on a fine grid)
    fine = np.linspace(lo, hi, 4001)
    I_f = np.exp(np.interp(fine, gnodes, np.log(I)))
    s_f = np.exp(np.interp(fine, gnodes, np.log(s)))

    # ---------------- reference quadrature (two resolutions) ----------------
    if fam == "ar":
        P = int(np.ceil(J * args.panels_per_sigma))
        dens = np.sqrt(I_f)
        edges_c = sl.equal_mass_edges(fine, dens, P, lo, hi)
        edges_f = sl.equal_mass_edges(fine, dens, 2 * P, lo, hi)
    else:
        width = 1.0 / np.sqrt(args.amp_factor * I.max()) / args.panels_per_sigma
        P = int(np.ceil(W / width))
        edges_c = np.linspace(lo, hi, P + 1)
        edges_f = np.linspace(lo, hi, 2 * P + 1)
    refs = {}
    for name, edges in (("coarse", edges_c), ("fine", edges_f)):
        nodes, w = sl.composite_gl(edges, args.ngl)
        logq = np.log(w / W)
        ts = time.time()
        refs[name] = predict(fam, X, nodes, logq)
        log(f"reference {name}: {len(nodes)} nodes, {time.time()-ts:.1f}s")
    mref, vref, zref = refs["fine"]
    mco, vco, zco = refs["coarse"]
    dm = np.sum((mref - mco) ** 2, axis=1) / sl.M
    R_ref_var, R_ref_var_se = mean_se(vref.mean(axis=1))
    R_ref_mse, R_ref_mse_se = mean_se(np.mean((Y - mref) ** 2, axis=1))
    thr = 0.01 * R_ref_var
    res["reference"] = dict(
        nodes_coarse=int(len(edges_c) - 1) * args.ngl, nodes_fine=int(len(edges_f) - 1) * args.ngl,
        ngl=args.ngl,
        grid_convergence=dict(max_abs_mean_diff=float(np.max(np.abs(mref - mco))),
                              mean_sq_diff_per_step=float(dm.mean()),
                              max_abs_logZ_diff=float(np.max(np.abs(zref - zco))),
                              max_abs_var_diff=float(np.max(np.abs(vref - vco))),
                              ratio_to_threshold=float(dm.mean() / thr)),
        R_Bayes_from_predictive_variance=R_ref_var, R_Bayes_from_predictive_variance_se=R_ref_var_se,
        R_Bayes_empirical_mse=R_ref_mse, R_Bayes_empirical_mse_se=R_ref_mse_se,
        identification_cost=R_ref_var - R_oracle_known_theta,
        threshold_1pct=thr)
    log(f"R_ref = {R_ref_var:.5f} +- {R_ref_var_se:.5f} (var) / {R_ref_mse:.5f} +- {R_ref_mse_se:.5f} (mse); "
        f"grid conv mean sq diff {dm.mean():.3e} (thr {thr:.3e}), max|dm| {np.max(np.abs(mref-mco)):.3e}")

    # ---------------- K lists ----------------
    if fam == "ar":
        kmax = args.kmax or 128
        Ks = sorted(set([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 23, 26, 30, 34, 40,
                         46, 54, 64, 76, 90, 108, 128, 160, 200, 256]))
        Ks = [k for k in Ks if k <= kmax]
    else:
        kmax = args.kmax or {16: 1024, 64: 4096, 256: 16384, 1024: 65536}.get(L, 8192)
        Ks = sorted(set(int(round(4 * 2 ** (j / 4))) for j in range(0, 200) if 4 * 2 ** (j / 4) <= kmax))

    # Ghat table for theory
    rr = np.exp(np.linspace(np.log(0.3), np.log(400), 160))
    Gh = np.array([sl.grid_mean_error_factor(r) for r in rr])

    def Ghat(r):
        r = np.asarray(r, float)
        out = np.exp(np.interp(np.log(np.clip(r, rr[0], rr[-1])), np.log(rr), np.log(np.maximum(Gh, 1e-300))))
        out = np.where(r > rr[-1], r ** 2 / 12, out)
        out = np.where(r < rr[0], 0.0, out)
        return out

    sig_f = 1 / np.sqrt(I_f)
    Eexp = -np.log((np.arange(64) + 0.5) / 64)           # Exp(1) quantiles for the sinusoid amplitude

    def theory_excess(K, density):
        """E_theta[s sigma^2 Ghat(h/sigma)] with local spacing h = 1/(K * density_normalised)."""
        dn = density / np.trapezoid(density, fine)
        h = 1.0 / (K * dn)
        if fam == "ar":
            val = s_f * sig_f ** 2 * Ghat(h / sig_f)
        else:   # amplitude-conditional posterior widths: sigma(A) = sigma_bar * sqrt(2/A^2), A^2/2 ~ Exp(1)
            val = s_f * sig_f ** 2 * np.mean(Ghat((h / sig_f)[:, None] * np.sqrt(Eexp)[None, :]), axis=1)
        return float(np.trapezoid(val, fine) / W)

    placements = args.placements.split(",")
    dens_map = dict(uniform=np.ones_like(fine), jeffreys=np.sqrt(I_f), sensitivity=s_f ** (1 / 3))
    res["banks"] = {}
    res["K1pct"] = {}
    for pl in placements:
        rows = []
        tsp = time.time()

        def eval_K(K):
            if pl == "uniform":
                nodes, logq = sl.uniform_bank(K, lo, hi)
            else:
                edges = sl.equal_mass_edges(fine, dens_map[pl], K, lo, hi)
                nodes, logq = sl.cell_bank(edges, lo, hi)
            mK, vK, zK = predict(fam, X, nodes, logq)
            ex = np.sum((mK - mref) ** 2, axis=1) / sl.M
            dmse = (np.sum((Y - mK) ** 2, axis=1) - np.sum((Y - mref) ** 2, axis=1)) / sl.M
            kl = zref - zK
            e_m, e_s = mean_se(ex)
            d_m, d_s = mean_se(dmse)
            k_m, k_s = mean_se(kl)
            return dict(K=int(K), excess=e_m, excess_se=e_s, excess_rel=e_m / R_ref_var,
                        paired_mse_diff=d_m, paired_mse_diff_se=d_s,
                        history_KL=k_m, history_KL_se=k_s,
                        excess_q99=float(np.quantile(ex, 0.99)),
                        theory_excess=theory_excess(K, dens_map[pl]))
        for K in Ks:
            rows.append(eval_K(K))
            if rows[-1]["excess"] < 1e-4 * thr and rows[-1]["K"] >= 8:
                break
        # refine around the crossing
        Kc, Kl = sl.first_crossing([r["K"] for r in rows], [r["excess"] for r in rows], thr)
        if np.isfinite(Kc):
            listed = sorted(r["K"] for r in rows)
            i = listed.index(int(Kl))
            if i > 0:
                k0, k1 = listed[i - 1], listed[i]
                extra = sorted(set(int(round(v)) for v in np.exp(np.linspace(np.log(k0), np.log(k1), 7))[1:-1]))
                extra = [k for k in extra if k not in listed]
                for K in extra:
                    rows.append(eval_K(K))
        rows.sort(key=lambda r: r["K"])
        Kc, Kl = sl.first_crossing([r["K"] for r in rows], [r["excess"] for r in rows], thr)
        Kc_lo, _ = sl.first_crossing([r["K"] for r in rows],
                                     [r["excess"] - 2 * r["excess_se"] for r in rows], thr)
        Kc_hi, _ = sl.first_crossing([r["K"] for r in rows],
                                     [r["excess"] + 2 * r["excess_se"] for r in rows], thr)
        Kt, _ = sl.first_crossing([r["K"] for r in rows], [r["theory_excess"] for r in rows], thr)
        Kkl, _ = sl.first_crossing([r["K"] for r in rows], [r["history_KL"] for r in rows], 0.01)
        res["banks"][pl] = rows
        res["K1pct"][pl] = dict(K_interp=Kc, K_listed=Kl, K_interp_2se_band=[Kc_lo, Kc_hi],
                                K_theory=Kt, K_historyKL_0p01nats=Kkl)
        log(f"[{pl}] K_1% = {Kc:.2f} (listed {Kl}) band {Kc_lo:.2f}-{Kc_hi:.2f}; theory {Kt:.2f}; "
            f"K(KL<=0.01) = {Kkl:.2f}; {len(rows)} K values, {time.time()-tsp:.1f}s")
    # quantization-regime closed form for uniform banks: excess ~ (W/K)^2/12 * s_mean
    res["theory"]["K_quantization_uniform"] = float(W * np.sqrt(s_mean / (12 * thr)))
    S3 = np.trapezoid(s_f ** (1 / 3), fine)
    res["theory"]["K_quantization_bennett"] = float(np.sqrt(S3 ** 3 / (12 * W * thr)))
    res["elapsed_s"] = time.time() - t0
    tag = f"_{args.tag}" if args.tag else ""
    path = os.path.join(HERE, "results", f"p1_{fam}_L{L}{tag}.json")
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    log(f"saved {path}  total {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
