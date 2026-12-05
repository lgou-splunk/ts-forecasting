"""Exp 4: targeted checks for B3 caveats and R02 transfer conditions.

(1) B3.7 / R10  trend prior depends on L: SAME physical trend process
    (slope sd per step = sqrt(0.4)/15, i.e. the L=16 calibration) observed with
    contexts L' in {16, 24, 32, 48, 64}; bank rebuilt with pattern_bank(L', 8).
(2) SNR mismatch: in-bank AR+ / periodic latents with measurement-noise variance
    nu != 0.1; bank-Bayes vs the exact oracle for the true nu.
(3) Prior-weight mismatch: windows from the 7 bank mechanisms with weights pi' != 1/7;
    bank-Bayes (uniform pi) vs Bayes with the true pi'; check of the bound
       excess <= E[chi2(w || w') * sum_k w'_k ||h_k - m'||^2] / M
              <= (e^Delta - 1)^2 (R'_Bayes - R'_oracle),  Delta = log(max rho / min rho), rho = pi/pi'.
(4) R02: closeness of HISTORY laws is neither necessary nor sufficient for transfer:
    exact TV between N(0, Sigma) and N(0, c^2 Sigma) (scale twins, zero excess for the
    single-mechanism predictor) vs TV = 0 for the break-at-origin twin (excess = E||Ax||^2/M).
(5) Dependence: iid vs block standard errors for rolling ETTh1 windows (OT, test split).
Seeds: SeedSequence(20261209). Usage: python -I exp4_b3_checks.py --data <ETTh1.csv>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import chi2  # noqa: E402

from common import (get_bank, pattern_bank, component, gaussian_windows, sample, bayes_prediction,  # noqa: E402
                    k_ar, k_cos, pred_zero, pred_last, pred_drift, mse_se, paired, row_mse,
                    L, M, SHORT, HERE)

SEED = 20261209
seqs = iter(np.random.SeedSequence(SEED).spawn(64))
bank, pi = get_bank()


def rng_next():
    return np.random.default_rng(next(seqs))


def part1_trend_L():
    print("(1) Same physical trend process (a~N(0,.6), slope/step sd = sqrt(.4)/15, noise .1), context L':")
    print(f"  {'Lp':>3s} | {'oracle':>7s} {'bankBayes':>15s} {'trendExpert':>11s} {'drift':>7s} | "
          f"bank slope sd/step | P(trend) mean | bankBayes-oracle")
    rows = []
    n = 20000
    for Lp in (16, 24, 32, 48, 64):
        t = np.arange(-Lp + 1, M + 1, dtype=float)
        cov = 0.6 + (0.4 / 15 ** 2) * np.outer(t, t) + 0.1 * np.eye(len(t))
        bk = pattern_bank(Lp, M, 0.1)
        pk = np.full(len(bk), 1 / len(bk))
        rng = rng_next()
        Xf = rng.normal(size=(n, len(t))) @ np.linalg.cholesky(cov).T
        X, Y = Xf[:, :Lp], Xf[:, Lp:]
        Aor = np.linalg.solve(cov[:Lp, :Lp], cov[Lp:, :Lp].T).T
        mean, _, W, E = bayes_prediction(X, bk, pk)
        s_or = mse_se(Y, X @ Aor.T)
        s_bb = mse_se(Y, mean)
        s_tr = mse_se(Y, E[:, 6])
        s_dr = mse_se(Y, pred_drift(X))
        d = paired(Y, mean, X @ Aor.T)
        rows.append(dict(Lp=Lp, oracle=s_or, bankBayes=s_bb, trend_expert=s_tr, drift=s_dr,
                         bank_slope_sd_per_step=float(np.sqrt(0.4) / (Lp - 1)),
                         p_trend=float(W[:, 6].mean()), excess=d))
        print(f"  {Lp:3d} | {s_or[0]:7.4f} {s_bb[0]:8.4f}±{s_bb[1]:.4f} {s_tr[0]:11.4f} {s_dr[0]:7.4f} |"
              f" {np.sqrt(0.4) / (Lp - 1):18.4f} | {W[:, 6].mean():13.3f} | {d[0]:+.4f}±{d[1]:.4f}")
    return rows


def part2_snr():
    print("\n(2) Measurement-noise (SNR) mismatch: true noise variance nu, bank assumes 0.1")
    print(f"  {'mech':>6s} {'nu':>5s} | {'oracle':>7s} {'bankBayes':>15s} {'zero':>7s} {'last':>7s} |"
          f" excess over oracle | P(true mech)")
    rows = []
    n = 20000
    lat = {"AR+": (k_ar(0.85), 1), "per8": (k_cos(8), 3), "RBF3": (bank[5]["covariance"] - 0.1 * np.eye(L + M) - 1e-10 * np.eye(L + M), 5)}
    for name, (K, kidx) in lat.items():
        for nu in (0.01, 0.1, 0.3, 1.0):
            comp = component(K + (nu + 1e-6) * np.eye(L + M))
            rng = rng_next()
            Xf = gaussian_windows(comp["covariance"], n, rng)
            X, Y = Xf[:, :L], Xf[:, L:]
            mean, _, W, _ = bayes_prediction(X, bank, pi)
            so, sb = mse_se(Y, X @ comp["A"].T), mse_se(Y, mean)
            sz, sl = mse_se(Y, pred_zero(X)), mse_se(Y, pred_last(X))
            d = paired(Y, mean, X @ comp["A"].T)
            rows.append(dict(mech=name, nu=nu, oracle=so, bankBayes=sb, zero=sz, last=sl, excess=d,
                             p_true=float(W[:, kidx].mean())))
            print(f"  {name:>6s} {nu:5.2f} | {so[0]:7.4f} {sb[0]:8.4f}±{sb[1]:.4f} {sz[0]:7.4f} {sl[0]:7.4f} |"
                  f" {d[0]:+.4f}±{d[1]:.4f}    | {W[:, kidx].mean():.3f}")
    return rows


def part3_weights():
    print("\n(3) Prior-weight mismatch (mechanism set correct, weights wrong)")
    rows = []
    n = 70000
    for label, pt in (("white-heavy", [0.70] + [0.05] * 6),
                      ("smooth-heavy", [0.01, 0.30, 0.01, 0.01, 0.01, 0.33, 0.33]),
                      ("periodic-heavy", [0.02, 0.02, 0.02, 0.47, 0.43, 0.02, 0.02])):
        pt = np.array(pt) / np.sum(pt)
        rng = rng_next()
        Xf, ids = sample(bank, pt, n, rng)
        X, Y = Xf[:, :L], Xf[:, L:]
        m_u, _, Wu, E = bayes_prediction(X, bank, pi)
        m_t, _, Wt, _ = bayes_prediction(X, bank, pt)
        oracle = E[np.arange(n), ids]
        su, st, so = mse_se(Y, m_u), mse_se(Y, m_t), mse_se(Y, oracle)
        ex = paired(Y, m_u, m_t)
        gap = np.mean((m_u - m_t) ** 2)
        chi2w = np.sum((Wu - Wt) ** 2 / np.maximum(Wt, 1e-300), axis=1)
        ic_int = np.sum(Wt[:, :, None] * (E - m_t[:, None, :]) ** 2, axis=(1, 2)) / M
        bound_local = float(np.mean(chi2w * ic_int))
        rho = pi / pt
        Delta = np.log(rho.max() / rho.min())
        bound_global = float((np.exp(Delta) - 1) ** 2 * ic_int.mean())
        rows.append(dict(label=label, pi_true=pt.tolist(), mse_uniform=su, mse_true_pi=st, mse_id_oracle=so,
                         excess_paired=ex, excess_exact_gap=float(gap), bound_chi2=bound_local,
                         bound_global=bound_global, Delta=float(Delta), IC_true=float(ic_int.mean())))
        print(f"  {label:14s} MSE bank(uniform pi)={su[0]:.4f}  Bayes(true pi)={st[0]:.4f}  ID-oracle={so[0]:.4f}"
              f" | excess (paired) {ex[0]:+.4f}±{ex[1]:.4f}, E||m_u-m_t||^2/M={gap:.4f}"
              f" <= chi2 bound {bound_local:.4f} <= global bound {bound_global:.3f} (Delta={Delta:.2f})")
    return rows


def part4_tv():
    print("\n(4) History-law distance vs transfer (single-mechanism AR+ predictor x -> A x)")
    base = bank[1]
    A = base["A"]
    sig = float(np.trace(A @ base["C"] @ A.T) / M)
    rows = []
    for c in (1.25, 1.5, 2.0, 3.0):
        thr = 2 * L * np.log(c) / (1 - 1 / c ** 2)
        tv = chi2.cdf(thr, L) - chi2.cdf(thr / c ** 2, L)
        rows.append(dict(case=f"scale twin c={c}", TV_history=float(tv), excess_single_mech=0.0))
        print(f"  scale twin c={c:4.2f}: TV(P_x, Q_x) = {tv:.4f} (exact, chi-square)   excess risk of A x = 0 (exact)")
    rows.append(dict(case="break at origin", TV_history=0.0, excess_single_mech=sig))
    print(f"  break at origin   : TV(P_x, Q_x) = 0 (identical laws)           excess risk of A x = E||Ax||^2/M = {sig:.4f}")
    rng = rng_next()
    Xf = gaussian_windows(base["covariance"], 200000, rng)
    X = Xf[:, :L]
    Yb = gaussian_windows(base["covariance"][L:, L:] if False else np.eye(1), 1, rng) if False else None
    # MC check of the break-at-origin excess: future independent of history with the same marginal
    brk = component(np.block([[base["C"], np.zeros((L, M))], [np.zeros((M, L)), base["covariance"][L:, L:]]]))
    Xb = gaussian_windows(brk["covariance"], 200000, rng)
    ex = mse_se(Xb[:, L:], Xb[:, :L] @ A.T)[0] - mse_se(Xb[:, L:], np.zeros((len(Xb), M)))[0]
    print(f"  MC check (200000 windows): MSE(Ax) - MSE(oracle=0) under the break law = {ex:.4f}")
    rows.append(dict(case="break at origin MC", excess_mc=float(ex)))
    return rows


def part5_se(data_path):
    print("\n(5) iid vs block SE for rolling windows (ETTh1 OT, test split, RevIN+bankBayes and last value)")
    from exp3_etth1 import windows, revin, SPLITS
    df = pd.read_csv(data_path)
    raw = df["OT"].to_numpy(dtype=float)
    lo, hi = SPLITS["train"]
    z = (raw - raw[lo:hi].mean()) / raw[lo:hi].std()
    _, X, Y = windows(z, *SPLITS["test"])
    Xn, mu, sd = revin(X)
    m = mu + sd * bayes_prediction(Xn, bank, pi)[0]
    out = {}
    for name, P in (("RevIN+bankBayes", m), ("last value", pred_last(X)),
                    ("difference", None)):
        v = row_mse(Y, P) if P is not None else row_mse(Y, m) - row_mse(Y, pred_last(X))
        iid = v.std(ddof=1) / np.sqrt(len(v))
        blk = {}
        for b in (24, 168, 336):
            nb = len(v) // b
            bm = v[:nb * b].reshape(nb, b).mean(1)
            blk[b] = float(bm.std(ddof=1) / np.sqrt(nb))
        out[name] = dict(mean=float(v.mean()), iid_se=float(iid), block_se=blk)
        print(f"  {name:16s} mean {v.mean():+.5f}  iid SE {iid:.5f}  block SE: "
              + ", ".join(f"{b}h {s:.5f} (x{s / iid:.1f})" for b, s in blk.items()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    res = dict(trend_L=part1_trend_L(), snr=part2_snr(), weights=part3_weights(), tv=part4_tv(),
               se=part5_se(args.data))
    path = HERE / "results" / "exp4_b3_checks.json"
    path.write_text(json.dumps(res, indent=1, default=float))
    print("\nwrote", path)


if __name__ == "__main__":
    main()
