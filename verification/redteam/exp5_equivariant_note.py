"""Exp 5 (side note): which location-scale equivariant bank predictor is minimum-risk?

Under the right-Haar prior da ds/s, Gamma algebra gives E[1/s^2 | x, k] = (L-1)/Q_k(x),
so the generalized Bayes rule for the INVARIANT loss ||y - yhat||^2 / s^2 is
   yhat = sum_k w_k (L-1)/Q_k m_k / sum_k w_k (L-1)/Q_k   (gate exponent (L+1)/2),
whereas the posterior mean E[y|x] (used by my bankLS steelman and by rsi/seed P3) has
gate exponent (L-1)/2. Both are exactly equivariant, so their invariant risk equals
their MSE on unit-scale, zero-level windows; we compare them there (paired).
Usage: python -I exp5_equivariant_note.py [ETTh1.csv]
Also checks E[1/s^2 | x, k] = (L-1)/Q_k (posterior of s^-2 is Gamma((L-1)/2, Q/2)) by
numerical quadrature on one window. Seed 20261210, N = 200000. With the ETTh1 path it also
evaluates the tilted rule on the ETTh1 test windows (same protocol as exp3_etth1.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # needed under python -I

import numpy as np  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

from common import get_bank, sample, L, M, mse_se, paired


def ls_predict(X, bank, pi, extra_exponent=0.0):
    one_x, one_y = np.ones(L), np.ones(M)
    logits, experts = [], []
    for k, it in enumerate(bank):
        P, A = it["precision"], it["A"]
        P1 = P @ one_x
        s = one_x @ P1
        u = X @ P1
        Q = np.maximum(np.einsum("ni,ij,nj->n", X, P, X) - u ** 2 / s, 1e-300)
        logits.append(np.log(pi[k]) - 0.5 * it["logdet"] - 0.5 * np.log(s)
                      - (0.5 * (L - 1) + extra_exponent) * np.log(Q))
        experts.append(X @ A.T + (u / s)[:, None] * (one_y - A @ one_x)[None, :])
    lg = np.stack(logits, 1)
    W = np.exp(lg - logsumexp(lg, 1, keepdims=True))
    return np.einsum("nk,nkh->nh", W, np.stack(experts, 1))


def main():
    bank, pi = get_bank()
    rng = np.random.default_rng(20261210)
    Xf, _ = sample(bank, pi, 200000, rng)
    X, Y = Xf[:, :L], Xf[:, L:]
    m_mean = ls_predict(X, bank, pi, 0.0)       # posterior mean (exponent (L-1)/2)
    m_mre = ls_predict(X, bank, pi, 1.0)        # tilted by 1/Q_k (exponent (L+1)/2)
    a, b = mse_se(Y, m_mean), mse_se(Y, m_mre)
    d = paired(Y, m_mre, m_mean)
    print(f"unit-scale in-prior MSE: posterior-mean LS rule {a[0]:.5f}±{a[1]:.5f};"
          f" 1/Q-tilted (generalized Bayes for invariant loss) {b[0]:.5f}±{b[1]:.5f}")
    print(f"paired difference tilted - posterior-mean = {d[0]:+.5f} ± {d[1]:.5f}  (z = {d[0] / d[1]:.1f})")
    # equivariance of the tilted rule
    alpha, beta = 2.7, -4.0
    e = np.abs(ls_predict(alpha * X[:1000] + beta, bank, pi, 1.0) - (alpha * m_mre[:1000] + beta)).max()
    print(f"tilted rule equivariance max error = {e:.1e}")
    # MC check of E[1/s^2 | x, k] = (L-1)/Q_k on one window, mechanism AR+
    it = bank[1]
    x = X[0]
    P = it["precision"]
    one = np.ones(L)
    Q = x @ P @ x - (one @ P @ x) ** 2 / (one @ P @ one)
    s_grid = np.exp(np.linspace(np.log(1e-3), np.log(1e3), 400001))
    logpost = -L * np.log(s_grid) - Q / (2 * s_grid ** 2) + np.log(s_grid)   # density in log s: s * p(s)
    wts = np.exp(logpost - logpost.max())
    est = np.sum(wts / s_grid ** 2) / np.sum(wts)
    print(f"E[1/s^2 | x, AR+]: quadrature {est:.6f} vs (L-1)/Q = {(L - 1) / Q:.6f}")


def etth1_check(path):
    """Does the stronger (tilted) equivariant steelman change the ETTh1 conclusion?"""
    import pandas as pd
    from exp3_etth1 import windows, SPLITS, block_se
    from common import ls_equivariant
    bank, pi = get_bank()
    df = pd.read_csv(path)
    for col in ("OT", "HUFL", "LULL"):
        raw = df[col].to_numpy(dtype=float)
        lo, hi = SPLITS["train"]
        z = (raw - raw[lo:hi].mean()) / raw[lo:hi].std()
        _, Xtr, Ytr = windows(z, *SPLITS["train"])
        _, X, Y = windows(z, *SPLITS["test"])
        coef = np.linalg.lstsq(np.column_stack((np.ones(len(Xtr)), Xtr)), Ytr, rcond=None)[0]
        ols = np.column_stack((np.ones(len(X)), X)) @ coef
        tilt = ls_predict(X, bank, pi, 1.0)
        post = ls_equivariant(X, bank, pi)[0]
        lt, lp, lo_ = (np.mean((Y - p) ** 2, 1) for p in (tilt, post, ols))
        print(f"  ETTh1 {col:4s}: tilted LS {lt.mean():.4f} | posterior-mean LS {lp.mean():.4f} | OLS raw {lo_.mean():.4f}"
              f" | tilted - OLS {np.mean(lt - lo_):+.4f} ± {block_se(lt - lo_)[0]:.4f} (weekly blocks)")
        from common import pred_last, pred_mean
        naive = {"last value": np.mean((Y - pred_last(X)) ** 2, 1),
                 "history mean": np.mean((Y - pred_mean(X)) ** 2, 1),
                 "global mean": np.mean(Y ** 2, 1)}
        best = min(naive, key=lambda k: naive[k].mean())
        for lab, lv in (("posterior-mean LS", lp), ("tilted LS", lt)):
            d = lv - naive[best]
            print(f"      {lab:17s} - best admissible naive [{best}] = {d.mean():+.4f} ± {block_se(d)[0]:.4f}")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
    main()
    if len(sys.argv) > 1:
        etth1_check(sys.argv[1])
