"""Part 3 (R10): the prototype's linear-trend prior in physical time units, and an L-scan.

Prototype (closed_form_pipeline.pattern_bank): t = -L+1..M (t = 0 is the forecast origin),
ts = t/(L-1), latent kernel 0.6 + 0.4 ts ss.  Equivalently f(t) = a + b ts with a ~ N(0,0.6),
b ~ N(0,0.4); in physical steps f(t) = a + beta_L t with beta_L = b/(L-1) ~ N(0, 0.4/(L-1)^2).
So the per-step slope prior changes with the context length: the 'trend' mechanism is a different
process for every L (the windows are not marginals of one process; Kolmogorov consistency fails).

Fixed-unit version (proposed): f(t) = a + beta t, t in sampling steps measured from the forecast origin,
a ~ N(0, 0.6), beta ~ N(0, sigma_beta^2) with sigma_beta^2 = 0.4/15^2 (identical to the prototype at
L = 16); kernel 0.6 + sigma_beta^2 t s for every L.  Every other prototype kernel is already in
physical steps.  Computations (closed form unless stated):
  * per-step slope sd, window-start variance, trend-only oracle risk tr(S)/M for both versions;
  * KL between the law of the last 16+8 points under the L-window prior and the L=16 prior
    (0 for any consistent prior);
  * Bayes risk of the full 7-mechanism prior vs L for both versions (Monte Carlo over N windows,
    predictive-variance estimator) and its trend-generated component.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, bayes_prediction  # noqa: E402
import ss_lib as ss  # noqa: E402

M = 8
NOISE = 0.1
SIG_BETA2 = 0.4 / 15 ** 2


def trend_cov(L, version):
    t = np.arange(-L + 1, M + 1, dtype=float)
    if version == "prototype":
        ts = t / max(L - 1, 1)
        lat = 0.6 + 0.4 * np.outer(ts, ts)
    else:
        lat = 0.6 + SIG_BETA2 * np.outer(t, t)
    return lat + (NOISE + 1e-10) * np.eye(len(t))


def entry(name, cov, L):
    C = cov[:L, :L]
    B = cov[L:, :L]
    V = cov[L:, L:]
    f = cho_factor(C, lower=True)
    A = cho_solve(f, B.T).T
    return dict(name=name, covariance=cov, chol=np.linalg.cholesky(cov), C=C, A=A, S=V - A @ B.T,
                precision=cho_solve(f, np.eye(L)), logdet=2 * np.log(np.diag(f[0])).sum())


def make_bank(L, version):
    bank = pattern_bank(L, M)
    out = []
    for b in bank:
        if b["name"] == "linear_trend":
            out.append(entry("linear_trend", trend_cov(L, version), L))
        else:
            out.append(b)
    return out


def main():
    t0 = time.time()
    Ls = [16, 32, 64, 128, 256, 512, 1024]
    res = dict(sigma_beta_fixed=float(np.sqrt(SIG_BETA2)), rows=[])
    base16 = trend_cov(16, "prototype")
    for L in Ls:
        row = dict(L=L)
        for ver in ("prototype", "fixed_unit"):
            cov = trend_cov(L, ver)
            e = entry("trend", cov, L)
            slope_sd = np.sqrt(0.4) / (L - 1) if ver == "prototype" else np.sqrt(SIG_BETA2)
            # law of the last 16 history points + 8 future points under the L-window prior
            tail = cov[L - 16:, L - 16:]
            kl = ss.gauss_kl(tail, base16) if L >= 16 else np.nan
            row[ver] = dict(per_step_slope_sd=float(slope_sd),
                            window_start_var=float(cov[0, 0] - NOISE - 1e-10),
                            forecast_origin_var=float(cov[L - 1, L - 1] - NOISE - 1e-10),
                            slope_contribution_at_h8_sd=float(slope_sd * 8),
                            trend_oracle_risk=float(np.trace(e["S"]) / M),
                            KL_last16plus8_vs_L16_prior=float(kl))
        res["rows"].append(row)
        print(f"L={L:5d} slope sd proto {row['prototype']['per_step_slope_sd']:.5f} fixed {row['fixed_unit']['per_step_slope_sd']:.5f} | "
              f"oracle trend risk proto {row['prototype']['trend_oracle_risk']:.5f} fixed {row['fixed_unit']['trend_oracle_risk']:.5f} | "
              f"KL(tail||L16) proto {row['prototype']['KL_last16plus8_vs_L16_prior']:.4f} fixed {row['fixed_unit']['KL_last16plus8_vs_L16_prior']:.2e} | "
              f"start var proto {row['prototype']['window_start_var']:.3f} fixed {row['fixed_unit']['window_start_var']:.3f}", flush=True)

    # Monte Carlo L-scan of the 7-mechanism Bayes risk, both versions.
    # Estimator: R_Bayes = R_oracle (exact) + E[ sum_k w_k ||m_k - m||^2 ]/M  (identity, Sec. 5 of the doc),
    # stratified by mechanism (N_s windows per mechanism, weights pi_k = 1/7), with common random numbers:
    # the same standard-normal draws xi are used for both versions, so non-trend windows are identical
    # and the version difference is a paired estimate.
    mc = []
    for L in Ls:
        Ns = 6000 if L <= 128 else (3000 if L <= 512 else 1500)
        banks = {ver: make_bank(L, ver) for ver in ("prototype", "fixed_unit")}
        names = [b["name"] for b in banks["prototype"]]
        pi = np.full(7, 1 / 7)
        between = {ver: [] for ver in banks}
        sqerr = {ver: [] for ver in banks}
        post_true = {ver: [] for ver in banks}
        ts = time.time()
        for k in range(7):
            rng = np.random.default_rng(np.random.SeedSequence([20261205, 10, L, k]))
            xi = rng.standard_normal((Ns, L + M))
            for ver, bank in banks.items():
                traj = xi @ bank[k]["chol"].T
                X, Y = traj[:, :L], traj[:, L:]
                mean, var, w, ex = bayes_prediction(X, bank, pi)
                b = np.einsum("nk,nkh->n", w, (ex - mean[:, None, :]) ** 2) / M
                between[ver].append(b)
                sqerr[ver].append(np.mean((Y - mean) ** 2, axis=1))
                post_true[ver].append(float(w[:, k].mean()))
        rows = {}
        for ver, bank in banks.items():
            R_or = float(np.mean([np.trace(b_["S"]) / M for b_ in bank]))
            Bk = np.array([v.mean() for v in between[ver]])
            Bse = np.array([v.std(ddof=1) / np.sqrt(Ns) for v in between[ver]])
            idc = float(np.sum(pi * Bk))
            idc_se = float(np.sqrt(np.sum((pi * Bse) ** 2)))
            mse = float(np.sum(pi * np.array([v.mean() for v in sqerr[ver]])))
            mse_se = float(np.sqrt(np.sum((pi * np.array([v.std(ddof=1) / np.sqrt(Ns) for v in sqerr[ver]])) ** 2)))
            rows[ver] = dict(R_oracle=R_or, identification_cost=idc, identification_cost_se=idc_se,
                             R_Bayes=R_or + idc, R_Bayes_se=idc_se, R_Bayes_empirical_mse=mse,
                             R_Bayes_empirical_mse_se=mse_se,
                             id_cost_by_mechanism={names[k]: float(Bk[k]) for k in range(7)},
                             mean_posterior_on_true={names[k]: post_true[ver][k] for k in range(7)},
                             trend_oracle=float(np.trace(bank[names.index("linear_trend")]["S"]) / M))
        d = np.concatenate([between["prototype"][k] - between["fixed_unit"][k] for k in range(7)])
        dk = np.array([np.mean(between["prototype"][k] - between["fixed_unit"][k]) for k in range(7)])
        dk_se = np.array([np.std(between["prototype"][k] - between["fixed_unit"][k], ddof=1) / np.sqrt(Ns) for k in range(7)])
        diff_id = float(np.sum(pi * dk))
        diff_id_se = float(np.sqrt(np.sum((pi * dk_se) ** 2)))
        diff_R = rows["prototype"]["R_oracle"] - rows["fixed_unit"]["R_oracle"] + diff_id
        mc.append(dict(L=L, N_per_mechanism=Ns, versions=rows, paired_diff_R_Bayes_proto_minus_fixed=diff_R,
                       paired_diff_se=diff_id_se,
                       paired_diff_id_cost_by_mechanism={names[k]: float(dk[k]) for k in range(7)}))
        print(f"MC L={L:5d} Ns={Ns}: proto R={rows['prototype']['R_Bayes']:.5f}+-{rows['prototype']['R_Bayes_se']:.5f} "
              f"(id {rows['prototype']['identification_cost']:.5f}) | fixed R={rows['fixed_unit']['R_Bayes']:.5f}+-{rows['fixed_unit']['R_Bayes_se']:.5f} "
              f"(id {rows['fixed_unit']['identification_cost']:.5f}) | paired diff {diff_R:+.5f}+-{diff_id_se:.5f} | "
              f"post on trend proto {rows['prototype']['mean_posterior_on_true']['linear_trend']:.3f} fixed {rows['fixed_unit']['mean_posterior_on_true']['linear_trend']:.3f} "
              f"| {time.time()-ts:.1f}s", flush=True)
    res["mc"] = mc
    res["elapsed_s"] = time.time() - t0
    with open(os.path.join(HERE, "results", "p3_trend_units.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
