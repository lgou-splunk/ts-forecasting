"""Independent check of claims scaling-trend-physical-units, scaling-trend-effect-small and
scaling-proto-idcost-collapse (R10).

Closed form: per-step slope sd, KL between the law of the last 16+8 points of the L-window prior and the
L=16 prior (my own KL via generalized eigenvalues), forecast-origin / window-start variances, trend
oracle risk.  Monte Carlo: 7-mechanism Bayes risk for both versions with common random numbers, own
dense code, fresh seeds SeedSequence([5151, L, k]); two estimators: (a) R_oracle + stratified
between-mechanism spread (exact identity), (b) direct squared error.
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.linalg import eigh
from scipy.special import logsumexp
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
M = 8
RN = 0.1 + 1e-10


def trend_cov(L, version):
    t = np.arange(-L + 1, M + 1, dtype=float)       # t = 0 is the forecast origin (as in the prototype)
    if version == "prototype":
        sb2 = 0.4 / (L - 1) ** 2
    else:
        sb2 = 0.4 / 15 ** 2
    return 0.6 + sb2 * np.outer(t, t) + RN * np.eye(len(t))


def kl_eig(C0, C1):
    lam = eigh(C0, C1, eigvals_only=True)
    return 0.5 * np.sum(lam - 1 - np.log(lam))


def ent(cov, L):
    C, B = cov[:L, :L], cov[L:, :L]
    Lc = np.linalg.cholesky(C)
    A = np.linalg.solve(C, B.T).T
    S = cov[L:, L:] - A @ B.T
    return dict(cov=cov, Lc=Lc, A=A, S=S, logdet=2 * np.log(np.diag(Lc)).sum(), chol=np.linalg.cholesky(cov))


def main():
    out = dict(closed_form=[], mc=[])
    base = trend_cov(16, "prototype")
    for L in (16, 32, 64, 128, 256, 512, 1024):
        row = dict(L=L)
        for v in ("prototype", "fixed"):
            C = trend_cov(L, v)
            e = ent(C, L)
            row[v] = dict(slope_sd=float(np.sqrt(0.4) / (L - 1) if v == "prototype" else np.sqrt(0.4) / 15),
                          KL_tail_vs_L16=float(kl_eig(C[L - 16:, L - 16:], base)),
                          KL_L16_vs_tail=float(kl_eig(base, C[L - 16:, L - 16:])),
                          var_window_start=float(C[0, 0] - RN), var_forecast_origin=float(C[L - 1, L - 1] - RN),
                          trend_oracle_risk=float(np.trace(e["S"]) / M),
                          slope_contrib_sd_h8=float(8 * (np.sqrt(0.4) / (L - 1) if v == "prototype" else np.sqrt(0.4) / 15)))
        out["closed_form"].append(row)
        print(f"L={L}: KL(tail||L16) proto {row['prototype']['KL_tail_vs_L16']:.4f} fixed {row['fixed']['KL_tail_vs_L16']:.1e} | "
              f"slope sd {row['prototype']['slope_sd']:.5f}/{row['fixed']['slope_sd']:.5f} | start var "
              f"{row['prototype']['var_window_start']:.3f}/{row['fixed']['var_window_start']:.3f} | origin var "
              f"{row['prototype']['var_forecast_origin']:.3f}/{row['fixed']['var_forecast_origin']:.3f} | oracle "
              f"{row['prototype']['trend_oracle_risk']:.5f}/{row['fixed']['trend_oracle_risk']:.5f}", flush=True)
    for L, n in ((16, 8000), (32, 8000), (64, 6000), (128, 4000), (256, 2000)):
        t0 = time.time()
        bank = pattern_bank(L, M)
        names = [b["name"] for b in bank]
        it = names.index("linear_trend")
        ents = {}
        for v in ("prototype", "fixed"):
            es = [ent(b["covariance"], L) for b in bank]
            es[it] = ent(trend_cov(L, v), L)
            ents[v] = es
        Ror = {v: float(np.mean([np.trace(e["S"]) / M for e in ents[v]])) for v in ents}
        betw = {v: np.zeros(7) for v in ents}
        betw_var = {v: np.zeros(7) for v in ents}
        sq = {v: np.zeros(7) for v in ents}
        sq_var = {v: np.zeros(7) for v in ents}
        dd = np.zeros(7)
        dd_var = np.zeros(7)
        dsq = np.zeros(7)
        dsq_var = np.zeros(7)
        for k in range(7):
            rng = np.random.default_rng(np.random.SeedSequence([5151, L, k]))
            xi = rng.standard_normal((n, L + M))
            per = {}
            for v in ents:
                traj = xi @ ents[v][k]["chol"].T
                X, Y = traj[:, :L], traj[:, L:]
                lg = np.stack([-0.5 * (e["logdet"] + np.sum(np.linalg.solve(e["Lc"], X.T) ** 2, 0)) for e in ents[v]], 1)
                w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
                ex = np.stack([X @ e["A"].T for e in ents[v]], 1)
                m = np.einsum("nk,nkh->nh", w, ex)
                b = np.einsum("nk,nkh->n", w, (ex - m[:, None]) ** 2) / M
                s = np.mean((Y - m) ** 2, 1)
                per[v] = (b, s)
                betw[v][k], betw_var[v][k] = b.mean(), b.var(ddof=1) / n
                sq[v][k], sq_var[v][k] = s.mean(), s.var(ddof=1) / n
            d = per["prototype"][0] - per["fixed"][0]
            dd[k], dd_var[k] = d.mean(), d.var(ddof=1) / n
            d2 = per["prototype"][1] - per["fixed"][1]
            dsq[k], dsq_var[k] = d2.mean(), d2.var(ddof=1) / n
        pi = 1 / 7
        row = dict(L=L, n_per_mech=n)
        for v in ents:
            idc = float(pi * betw[v].sum())
            row[v] = dict(R_oracle=Ror[v], idcost=idc, idcost_se=float(pi * np.sqrt(betw_var[v].sum())),
                          R_Bayes=Ror[v] + idc, R_Bayes_direct_mse=float(pi * sq[v].sum()),
                          R_Bayes_direct_mse_se=float(pi * np.sqrt(sq_var[v].sum())))
        row["paired_diff_identity"] = float(Ror["prototype"] - Ror["fixed"] + pi * dd.sum())
        row["paired_diff_identity_se"] = float(pi * np.sqrt(dd_var.sum()))
        row["paired_diff_direct_mse"] = float(pi * dsq.sum())
        row["paired_diff_direct_mse_se"] = float(pi * np.sqrt(dsq_var.sum()))
        out["mc"].append(row)
        print(f"MC L={L}: proto R={row['prototype']['R_Bayes']:.5f} (idc {row['prototype']['idcost']:.2e}+-{row['prototype']['idcost_se']:.1e}; "
              f"direct {row['prototype']['R_Bayes_direct_mse']:.4f}+-{row['prototype']['R_Bayes_direct_mse_se']:.4f}) | fixed R={row['fixed']['R_Bayes']:.5f} "
              f"(idc {row['fixed']['idcost']:.2e}) | diff(identity) {row['paired_diff_identity']:+.2e}+-{row['paired_diff_identity_se']:.1e} "
              f"| diff(direct) {row['paired_diff_direct_mse']:+.2e}+-{row['paired_diff_direct_mse_se']:.1e} | {time.time()-t0:.1f}s", flush=True)
    json.dump(out, open(os.path.join(HERE, "v_trend.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
