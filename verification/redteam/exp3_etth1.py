"""Exp 3 (R01/R02, section 7): the linear certificate on real data (ETTh1).

Claim tested: a best-linear risk certificate on real data needs only the real
data's first two moments; the prior-based certificate (R_0, R_lin, "26.18%")
is a statement about the synthetic prior only.

Data: ETTh1 (hourly, 17420 rows), columns OT, HUFL, LULL. Standard ETT split:
train rows [0, 8640), val [8640, 11520), test [11520, 14400) (12/4/4 months).
Windows: L=16, M=8, stride 1, fully inside a split; additionally the window
must start >= 8 rows after the split start so that every method (including the
lag-24 seasonal naive, which reads values BEFORE the 16-point history) is
evaluated on exactly the same windows. Values are globally standardised with
the TRAIN mean / sd of the column; MSE is reported in those units.

Predictors
  bankBayes / bankLin        prototype bank applied to globally standardised windows
  RevIN+bankBayes / +bankLin history-only per-window standardisation, bank in
                             normalised space, then de-normalised
  bankLS                     location-scale equivariant bank (steelman)
  OLS raw / OLS RevIN        136-parameter affine map fitted on TRAIN windows only
  last, hist mean, drift, local AR(1)/AR(2), global mean (=0)
  SN24*                      seasonal naive, period 24: NOT admissible with L=16
                             (reads lags 17..24); reported as a reference only
Standard errors: per-window losses averaged in contiguous blocks of 168 windows
(one week); SE = sd(block means)/sqrt(#blocks); paired differences likewise.
Usage: python -I exp3_etth1.py --data <path to ETTh1.csv>
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # needed under python -I

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view  # noqa: E402

from common import (get_bank, bank_linear, bayes_prediction, ls_equivariant, pred_last,  # noqa: E402
                    pred_mean, pred_drift, pred_local_ar, L, M, SHORT, HERE)

SPLITS = dict(train=(0, 8640), val=(8640, 11520), test=(11520, 14400))
COLUMNS = ["OT", "HUFL", "LULL"]
BLOCK = 168
PRE = 8                                    # rows before the history needed by SN24
SD_FLOOR = 1e-3                            # in globally standardised units
bank, pi = get_bank()
A_LIN, PRIOR_COV = bank_linear(bank, pi)


def windows(series, lo, hi):
    """Rows: [8 pre-history values | 16 history | 8 future] fully inside [lo, hi)."""
    W = sliding_window_view(series[lo:hi], PRE + L + M)
    return W[:, :PRE], W[:, PRE:PRE + L], W[:, PRE + L:]


def revin(X):
    mu = X.mean(1, keepdims=True)
    sd = np.maximum(X.std(1, keepdims=True), SD_FLOOR)
    return (X - mu) / sd, mu, sd


def block_se(v, block=BLOCK):
    nb = len(v) // block
    means = v[:nb * block].reshape(nb, block).mean(1)
    return float(means.std(ddof=1) / np.sqrt(nb)), nb


def moments(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    n = len(X)
    return mx, my, Xc.T @ Xc / n, Yc.T @ Xc / n, Yc.T @ Yc / n


def affine_risk_from_moments(A, b, mom):
    """Exact risk of y_hat = A x + b from first two moments only (any distribution)."""
    mx, my, Cxx, Cyx, Cyy = mom
    bias = my - A @ mx - b
    return float((bias @ bias + np.trace(Cyy - A @ Cyx.T - Cyx @ A.T + A @ Cxx @ A.T)) / M)


def best_linear_from_moments(mom):
    mx, my, Cxx, Cyx, Cyy = mom
    Astar = Cyx @ np.linalg.pinv(Cxx)
    bstar = my - Astar @ mx
    Rlin = float(np.trace(Cyy - Astar @ Cyx.T) / M)
    return Astar, bstar, Rlin


def certificate_decomposition(A, b, mom):
    """Section 7.1 identity: R = R_lin + (||d||^2 + tr[(A-A*)C(A-A*)'])/M."""
    mx, my, Cxx, Cyx, Cyy = mom
    Astar, bstar, Rlin = best_linear_from_moments(mom)
    d = b + A @ mx - my
    dA = A - Astar
    return Rlin, float((d @ d + np.trace(dA @ Cxx @ dA.T)) / M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    args = ap.parse_args()
    df = pd.read_csv(args.data)
    assert len(df) == 17420 and all(c in df.columns for c in COLUMNS)
    prior_R0 = float(np.trace(PRIOR_COV[L:, L:]) / M)
    prior_Rlin = float(np.trace(PRIOR_COV[L:, L:] - A_LIN @ PRIOR_COV[L:, :L].T) / M)
    print(f"PRIOR certificate (doc sec. 7/10): R_0={prior_R0:.6f} R_lin={prior_Rlin:.6f} "
          f"relative gain={1 - prior_Rlin / prior_R0:.4%}")
    pc = PRIOR_COV[:L, :L]
    prior_lag1 = float(np.mean([pc[i, i + 1] / np.sqrt(pc[i, i] * pc[i + 1, i + 1]) for i in range(L - 1)]))
    results = {}
    for col in COLUMNS:
        raw = df[col].to_numpy(dtype=float)
        lo, hi = SPLITS["train"]
        mu_g, sd_g = raw[lo:hi].mean(), raw[lo:hi].std()
        z = (raw - mu_g) / sd_g
        data = {name: windows(z, *rng) for name, rng in SPLITS.items()}
        _, Xtr, Ytr = data["train"]
        _, Xva, Yva = data["val"]
        PREte, Xte, Yte = data["test"]
        n_const = {k: int((v[1].std(1) < 1e-9).sum()) for k, v in data.items()}
        # real-data OLS fits on TRAIN only
        coef_raw = np.linalg.lstsq(np.column_stack((np.ones(len(Xtr)), Xtr)), Ytr, rcond=None)[0]
        Xtr_n, mtr, str_ = revin(Xtr)
        keep = Xtr.std(1) > 0.01
        Ytr_n = (Ytr - mtr) / str_
        coef_rv = np.linalg.lstsq(np.column_stack((np.ones(keep.sum()), Xtr_n[keep])), Ytr_n[keep],
                                  rcond=None)[0]
        # predictions on TEST
        Xte_n, mte, ste = revin(Xte)
        bb_mean, bb_var, W_raw, _ = bayes_prediction(Xte, bank, pi)
        rb_mean, rb_var, W_rv, _ = bayes_prediction(Xte_n, bank, pi)
        preds = {
            "bankBayes (raw)": bb_mean,
            "bankLin (raw)": Xte @ A_LIN.T,
            "RevIN+bankBayes": mte + ste * rb_mean,
            "RevIN+bankLin": mte + ste * (Xte_n @ A_LIN.T),
            "bankLS (equivariant)": ls_equivariant(Xte, bank, pi)[0],
            "OLS raw (train fit)": np.column_stack((np.ones(len(Xte)), Xte)) @ coef_raw,
            "OLS RevIN (train fit)": mte + ste * (np.column_stack((np.ones(len(Xte)), Xte_n)) @ coef_rv),
            "last value": pred_last(Xte),
            "history mean": pred_mean(Xte),
            "drift": pred_drift(Xte),
            "local AR(1)": pred_local_ar(Xte, 1),
            "local AR(2)": pred_local_ar(Xte, 2),
            "global mean (0)": np.zeros_like(Yte),
            "SN24* (uses lags >16)": np.concatenate([PREte, Xte], axis=1)[:, :M],
        }
        loss = {k: np.mean((Yte - v) ** 2, axis=1) for k, v in preds.items()}
        table = {}
        for k, v in loss.items():
            se, nb = block_se(v)
            table[k] = dict(mse=float(v.mean()), block_se=se, median=float(np.median(v)))
        ref = "RevIN+bankBayes"
        paired_tab = {}
        for k in loss:
            if k == ref:
                continue
            d = loss[ref] - loss[k]
            paired_tab[k] = dict(mean=float(d.mean()), block_se=block_se(d)[0])
        # --- certificates -----------------------------------------------------
        # Every predictor below is a FIXED affine map of the RAW (globally standardised)
        # history. RevIN followed by a linear map A is exactly linear in the raw window:
        #   mu + sd * A (x - mu)/sd = [A + (1_M - A 1_L) 1_L'/L] x.
        A_rv = A_LIN + np.outer(np.ones(M) - A_LIN @ np.ones(L), np.ones(L)) / L
        assert np.abs(Xte @ A_rv.T - preds["RevIN+bankLin"]).max() < 1e-10
        mom = {name: moments(*data[name][1:]) for name in ("train", "val", "test")}
        lin_raw = {"bankLin (raw)": (A_LIN, np.zeros(M)),
                   "RevIN+bankLin": (A_rv, np.zeros(M)),
                   "OLS raw (train fit)": (coef_raw[1:].T, coef_raw[0]),
                   "last value": (np.tile(np.eye(L)[-1], (M, 1)), np.zeros(M)),
                   "history mean": (np.full((M, L), 1.0 / L), np.zeros(M)),
                   "global mean (0)": (np.zeros((M, L)), np.zeros(M))}
        cert = {}
        for k, (A, b) in lin_raw.items():
            direct = float(loss[k].mean())
            Rlin_te, pen_te = certificate_decomposition(A, b, mom["test"])
            cert[k] = dict(test_mse_direct=direct,
                           test_moment_formula=affine_risk_from_moments(A, b, mom["test"]),
                           identity_Rlin_plus_penalty=Rlin_te + pen_te,
                           abs_identity_error=abs(direct - (Rlin_te + pen_te)),
                           val_moment_certificate=affine_risk_from_moments(A, b, mom["val"]),
                           train_moment_certificate=affine_risk_from_moments(A, b, mom["train"]))
        Rlin_real = {name: best_linear_from_moments(mom[name])[2] for name in mom}
        rel = lambda a, b: 1.0 - cert[a]["test_mse_direct"] / cert[b]["test_mse_direct"]
        transfer = dict(prior_rel_gain_bankLin_vs_zero=1 - prior_Rlin / prior_R0,
                        real_rel_gain_bankLin_vs_global_mean=rel("bankLin (raw)", "global mean (0)"),
                        real_rel_gain_RevINbankLin_vs_history_mean=rel("RevIN+bankLin", "history mean"),
                        real_rel_gain_OLS_vs_global_mean=rel("OLS raw (train fit)", "global mean (0)"),
                        real_rel_gain_OLS_vs_history_mean=rel("OLS raw (train fit)", "history mean"))
        # heavy tails of the per-window-normalised loss (why normalised-space moments are unusable)
        Yte_n = (Yte - mte) / ste
        nl = np.mean((Yte_n - Xte_n @ A_LIN.T) ** 2, axis=1)
        order = np.argsort(ste[:, 0])
        k1 = max(1, len(order) // 100)
        heavy = dict(normalised_space_mse_RevINbankLin=float(nl.mean()),
                     share_from_1pct_smallest_sd=float(nl[order[:k1]].sum() / nl.sum()),
                     median_normalised_loss=float(np.median(nl)))
        real_lag1 = float(np.mean([np.corrcoef(Xte[:, i], Xte[:, i + 1])[0, 1] for i in range(L - 1)]))
        res = dict(
            n_windows={k: len(v[1]) for k, v in data.items()}, n_constant_history=n_const,
            train_mean=float(mu_g), train_sd=float(sd_g), table=table,
            paired_RevINbankBayes_minus=paired_tab,
            posterior_raw=dict(mean=W_raw.mean(0).round(4).tolist(),
                               map_freq=(np.bincount(W_raw.argmax(1), minlength=7) / len(W_raw)).round(4).tolist(),
                               mean_max=float(W_raw.max(1).mean()),
                               frac_gt_0p99=float((W_raw.max(1) > 0.99).mean()),
                               calibration=float(loss["bankBayes (raw)"].mean() / bb_var.mean())),
            posterior_revin=dict(mean=W_rv.mean(0).round(4).tolist(),
                                 map_freq=(np.bincount(W_rv.argmax(1), minlength=7) / len(W_rv)).round(4).tolist(),
                                 mean_max=float(W_rv.max(1).mean()),
                                 frac_gt_0p99=float((W_rv.max(1) > 0.99).mean()),
                                 calibration=float(loss["RevIN+bankBayes"].mean()
                                                   / np.mean(ste[:, 0] ** 2 * rb_var.mean(1)))),
            certificates_raw=cert, Rlin_real_moments=Rlin_real, transfer=transfer,
            normalised_loss_heavy_tail=heavy,
            lag1_corr=dict(prior_mixture=prior_lag1, real_test=real_lag1))
        results[col] = res
        # ---- print -------------------------------------------------------------
        print(f"\n=== {col}  (train mean {mu_g:.3f}, sd {sd_g:.3f}; windows "
              + ", ".join(f"{k}={v}" for k, v in res["n_windows"].items())
              + f"; constant-history windows {n_const}) ===")
        print(f"{'predictor':26s} {'test MSE':>9s} {'blockSE':>8s} {'median':>8s} | RevIN+bankBayes minus this")
        for k in sorted(table, key=lambda k: table[k]["mse"]):
            t = table[k]
            pdiff = paired_tab.get(k)
            ps = f"{pdiff['mean']:+.4f}±{pdiff['block_se']:.4f}" if pdiff else "  (reference)"
            print(f"{k:26s} {t['mse']:9.4f} {t['block_se']:8.4f} {t['median']:8.4f} | {ps}")
        print(f"  #blocks for SE = {block_se(loss[ref])[1]} (168-window weeks)")
        print("  Linear certificates (raw standardised space; risk of a FIXED affine map of the raw window):")
        print(f"    {'predictor':22s} {'test MSE':>9s} {'test-moment':>11s} {'Rlin+pen':>9s} {'|err|':>8s}"
              f" {'VAL-moment cert':>15s} {'TRAIN-moment cert':>17s}")
        for k, c in cert.items():
            print(f"    {k:22s} {c['test_mse_direct']:9.5f} {c['test_moment_formula']:11.5f}"
                  f" {c['identity_Rlin_plus_penalty']:9.5f} {c['abs_identity_error']:8.1e}"
                  f" {c['val_moment_certificate']:15.4f} {c['train_moment_certificate']:17.4f}")
        print("    real best-linear R_lin from moments: " + ", ".join(f"{k} {v:.4f}" for k, v in Rlin_real.items()))
        tr_ = transfer
        print(f"  Transfer of the PRIOR certificate: prior says bankLin gains {tr_['prior_rel_gain_bankLin_vs_zero']:.2%}"
              f" over its zero-mean baseline; on TEST: bankLin vs global mean {tr_['real_rel_gain_bankLin_vs_global_mean']:+.2%},"
              f" RevIN+bankLin vs history mean {tr_['real_rel_gain_RevINbankLin_vs_history_mean']:+.2%};"
              f" real OLS vs global mean {tr_['real_rel_gain_OLS_vs_global_mean']:+.2%},"
              f" vs history mean {tr_['real_rel_gain_OLS_vs_history_mean']:+.2%}")
        hv = heavy
        print(f"  normalised-space loss of RevIN+bankLin: mean {hv['normalised_space_mse_RevINbankLin']:.3g},"
              f" median {hv['median_normalised_loss']:.3g}, share from the 1% smallest-sd windows"
              f" {hv['share_from_1pct_smallest_sd']:.1%}")
        print(f"  mean lag-1 correlation of histories: prior mixture {prior_lag1:.3f} vs real test {real_lag1:.3f}")
        for tag in ("posterior_raw", "posterior_revin"):
            p = res[tag]
            print(f"  {tag:16s} mean w: " + " ".join(f"{s}:{w:.3f}" for s, w in zip(SHORT, p["mean"]))
                  + f" | mean max {p['mean_max']:.3f}, P(max>.99) {p['frac_gt_0p99']:.3f},"
                  f" realised/predicted var {p['calibration']:.2f}")
    path = HERE / "results" / "exp3_etth1.json"
    path.write_text(json.dumps(results, indent=1))
    print("\nwrote", path)


if __name__ == "__main__":
    main()
