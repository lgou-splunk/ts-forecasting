"""C07: independent re-computation of the ETTh1 claims (redteam-05/-07/-13/-19, summary Exp 3).

Own copy of ETTh1 (check/data/ETTh1.csv, sha256 must be f18de3ad...e066), own windowing code.
Split: train rows [0,8640), val [8640,11520), test [11520,14400). Windows: 24 consecutive values,
fully inside a split, starting >= 8 rows after the split start (the verifier's window set, so
that numbers are comparable). Global standardisation with TRAIN mean/sd (ddof=0).
Checks:
  1 prior-certificate transfer: bankLin vs global mean (claimed +74.52 / -9.51 / +47.46 %);
  2 OLS(136 params, train fit) vs best bank variant (claimed -7.4 / -33.0 / -10.3 %), with
    weekly-block SE of the paired difference and the t(15) caveat;
  3 RevIN heavy tail (claimed mean 81-279 vs median 1.1-1.7; 94-99% from the 1% smallest-sd
    windows): sensitivity to the SD floor and to exactly-constant histories;
  4 B3.3 evidence: local AR(1) vs AR(2), paired, weekly-block SE;
  5 iid vs weekly-block SE ratio for a paired difference;
  6 plug-in certificate (VAL moments) / test MSE for OLS and global mean.
Usage: python -I c07_etth1_indep.py --data data/ETTh1.csv
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402

from ck_common import (CHECK, L, M, bank_and_pi, bayes_prediction, f_last, f_mean, f_local_ar,  # noqa: E402
                       block_se)
from c05_mre_check import ls_rule  # noqa: E402  (own location-scale rules; extra=0 posterior mean, 1 tilted)

SPLITS = dict(train=(0, 8640), val=(8640, 11520), test=(11520, 14400))
PRE, BLOCK = 8, 168
bank, pi = bank_and_pi()
mix = sum(p * b["covariance"] for p, b in zip(pi, bank))
A_LIN = np.linalg.solve(mix[:L, :L], mix[L:, :L].T).T


def load_column(path, col):
    import csv
    with open(path) as fh:
        rd = csv.reader(fh)
        head = next(rd)
        j = head.index(col)
        return np.array([float(r[j]) for r in rd])


def wins(z, lo, hi):
    seg = z[lo:hi]
    n = len(seg) - (PRE + L + M) + 1
    idx = np.arange(n)[:, None] + np.arange(PRE + L + M)[None, :]
    W = seg[idx]
    return W[:, PRE:PRE + L], W[:, PRE + L:]


def sn24(z, lo, hi):
    """Seasonal naive with period 24: the 8 values 24 steps before each target (= the PRE block)."""
    seg = z[lo:hi]
    n = len(seg) - (PRE + L + M) + 1
    idx = np.arange(n)[:, None] + np.arange(PRE)[None, :]
    return seg[idx]


def loss(Y, P):
    return ((Y - P) ** 2).mean(1)


def moments(X, Y):
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    return mx, my, Xc.T @ Xc / len(X), Yc.T @ Xc / len(X), Yc.T @ Yc / len(X)


def affine_risk(A, b, mom):
    mx, my, Cxx, Cyx, Cyy = mom
    bias = my - A @ mx - b
    return float((bias @ bias + np.trace(Cyy - A @ Cyx.T - Cyx @ A.T + A @ Cxx @ A.T)) / M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    h = hashlib.sha256(Path(a.data).read_bytes()).hexdigest()
    print(f"ETTh1 sha256 {h}  (expected f18de3ad...e066: {h.startswith('f18de3ad') and h.endswith('e066')})")
    res = {}
    for col in ("OT", "HUFL", "LULL"):
        raw = load_column(a.data, col)
        lo, hi = SPLITS["train"]
        z = (raw - raw[lo:hi].mean()) / raw[lo:hi].std()
        Xtr, Ytr = wins(z, *SPLITS["train"])
        Xva, Yva = wins(z, *SPLITS["val"])
        X, Y = wins(z, *SPLITS["test"])
        coef = np.linalg.lstsq(np.column_stack([np.ones(len(Xtr)), Xtr]), Ytr, rcond=None)[0]
        mu = X.mean(1, keepdims=True)
        sd = np.maximum(X.std(1, keepdims=True), 1e-3)
        Xn = (X - mu) / sd
        P = {"global mean": np.zeros_like(Y), "bankLin": X @ A_LIN.T,
             "bankBayes": bayes_prediction(X, bank, pi)[0],
             "RevIN+bankBayes": mu + sd * bayes_prediction(Xn, bank, pi)[0],
             "RevIN+bankLin": mu + sd * (Xn @ A_LIN.T),
             "LS postmean": ls_rule(X, 0.0), "LS tilted": ls_rule(X, 1.0),
             "OLS": np.column_stack([np.ones(len(X)), X]) @ coef,
             "last": f_last(X), "hist mean": f_mean(X), "AR1": f_local_ar(X, 1), "AR2": f_local_ar(X, 2),
             "SN24 (reads lags 17-24)": sn24(z, *SPLITS["test"])}
        Ls = {k: loss(Y, v) for k, v in P.items()}
        mse = {k: float(v.mean()) for k, v in Ls.items()}
        bank_variants = ["bankLin", "bankBayes", "RevIN+bankBayes", "RevIN+bankLin", "LS postmean", "LS tilted"]
        bestb = min(bank_variants, key=lambda k: mse[k])
        d = Ls["OLS"] - Ls[bestb]
        dse, nb = block_se(d, BLOCK)
        r = dict(n_test=len(X), mse=mse, best_bank=bestb,
                 gain_bankLin_vs_global=1 - mse["bankLin"] / mse["global mean"],
                 ols_vs_best_bank=(float(d.mean()), dse, 1 - mse["OLS"] / mse[bestb]))
        print(f"\n=== {col}: {len(X)} test windows, {nb} weekly blocks ===")
        print("  test MSE: " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(mse.items(), key=lambda kv: kv[1])))
        print(f"  [1] bankLin vs global mean: {r['gain_bankLin_vs_global']:+.2%}")
        print(f"  [2] OLS - best bank variant [{bestb}] = {d.mean():+.4f} ± {dse:.4f} (block SE, {nb} blocks;"
              f" t = {d.mean() / dse:.2f}, df = {nb - 1}) -> relative {r['ols_vs_best_bank'][2]:+.1%}")
        # [3] heavy tail of the normalised loss of RevIN+bankLin
        const = X.std(1) < 1e-9
        for floor in (1e-3, 1e-2):
            sdf = np.maximum(X.std(1, keepdims=True), floor)
            Yn = (Y - mu) / sdf
            nl = ((Yn - ((X - mu) / sdf) @ A_LIN.T) ** 2).mean(1)
            order = np.argsort(sdf[:, 0], kind="stable")
            k1 = max(1, len(order) // 100)
            print(f"  [3] SD floor {floor:g}: normalised loss mean {nl.mean():8.2f}, median {np.median(nl):.2f},"
                  f" share from 1% smallest-sd windows {nl[order[:k1]].sum() / nl.sum():.1%};"
                  f" excluding the {const.sum()} exactly-constant histories: mean {nl[~const].mean():.2f}")
        # [4] local AR(1) vs AR(2)
        dar = Ls["AR2"] - Ls["AR1"]
        se_ar, _ = block_se(dar, BLOCK)
        print(f"  [4] B3.3: AR1 {mse['AR1']:.4f}, AR2 {mse['AR2']:.4f}; paired AR2 - AR1 = {dar.mean():+.4f} ±"
              f" {se_ar:.4f} (block SE); medians {np.median(Ls['AR1']):.4f} / {np.median(Ls['AR2']):.4f}")
        # [5] iid vs block SE for the paired difference RevIN+bankBayes - last
        dd = Ls["RevIN+bankBayes"] - Ls["last"]
        iid = dd.std(ddof=1) / np.sqrt(len(dd))
        print(f"  [5] RevIN+bankBayes - last: {dd.mean():+.5f}; iid SE {iid:.5f}; block SE {block_se(dd, BLOCK)[0]:.5f}"
              f" (ratio {block_se(dd, BLOCK)[0] / iid:.1f}); level SE ratio for 'last':"
              f" {block_se(Ls['last'], BLOCK)[0] / (Ls['last'].std(ddof=1) / np.sqrt(len(dd))):.1f}")
        # [6] plug-in certificates from VAL moments
        mva = moments(Xva, Yva)
        cert_ols = affine_risk(coef[1:].T, coef[0], mva)
        cert_gm = affine_risk(np.zeros((M, L)), np.zeros(M), mva)
        print(f"  [6] VAL-moment certificate / test MSE: OLS {cert_ols / mse['OLS']:.2f}, global mean"
              f" {cert_gm / mse['global mean']:.2f}")
        res[col] = r
    (CHECK / "results" / "c07_etth1_indep.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
