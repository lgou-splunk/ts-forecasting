"""C02: independent re-implementation of the Exp 1 misspecification panel (new seed).

Checks redteam-02/-15 and the summary claim "bank-Bayes worse than the best naive
baseline in 14/21 cases (z>5)". Differences from the verifier's protocol:
  * generators and baselines are re-implemented (ck_common.py), seed 97531;
  * the "best naive" baseline is chosen on an INDEPENDENT selection sample
    (N_SEL windows) and then evaluated on the main sample (no winner's curse);
  * seasonal naive at the TRUE period ("SNtrue") is reported separately and is NOT
    in the non-oracle naive set {zero, last, hist-mean, drift, SN8, AR1, AR2, AR3},
    because it uses knowledge of the period that the bank does not have.
Also reports the saved 2023-parameter student (original/artifacts/trained_model.npz,
read-only) and, for B3.3, local AR(1) vs AR(2) vs AR(3) paired differences.
Usage: python c02_misspec_indep.py
"""
import json

import numpy as np

from ck_common import (CHECK, REPO, L, M, TT, bank_and_pi, bayes_prediction, gauss_component, draw,
                       ker_ar, ker_cos, ker_rbf, ker_trend, ker_rw, nz, f_zero, f_last, f_mean,
                       f_drift, f_seasonal, f_local_ar, rowloss, mean_se, paired)
from closed_form_pipeline import predict_from_saved

SEED = 97531
N, N_SEL = 20000, 5000
bank, pi = bank_and_pi()
mix = sum(p * b["covariance"] for p, b in zip(pi, bank))
A_LIN = np.linalg.solve(mix[:L, :L], mix[L:, :L].T).T
MODEL = REPO / "original" / "artifacts" / "trained_model.npz"
SD = np.sqrt(0.1)


def g_gauss(cov):
    return lambda n, rng: draw(cov, n, rng)


def g_level_shift(n, rng):
    a = rng.standard_normal(n)[:, None]
    d = 2.0 * rng.standard_normal(n)[:, None]
    tau = rng.integers(-14, 9, size=n)[:, None]              # uniform on -14..8
    return a + d * (TT[None, :] >= tau) + SD * rng.standard_normal((n, len(TT)))


def g_logistic(n, rng):
    x = np.sin(np.pi * rng.random(n) / 2) ** 2                # invariant arcsine law of r=4 map
    cols = []
    for _ in range(len(TT)):
        cols.append(x)
        x = 4 * x * (1 - x)
    z = (np.column_stack(cols) - 0.5) * np.sqrt(8.0)
    return z + SD * rng.standard_normal(z.shape)


def chirp_cov():
    f = np.linspace(1 / 8, 1 / 7, len(TT))
    th = 2 * np.pi * np.concatenate([[0.0], np.cumsum(f[1:])])
    return np.cos(th[:, None] - th[None, :])


def growing_cov():
    g = 0.5 + (TT + 15) / 15.0
    return np.outer(g, g) * ker_cos(8)


CASES = [  # (name, in_bank_flag, generator, true period or None)
    ("in-bank white", "in-bank", g_gauss(bank[0]["covariance"]), None),
    ("AR(0.5)", "out", g_gauss(ker_ar(0.5) + nz()), None),
    ("AR(0.95)", "out", g_gauss(ker_ar(0.95) + nz()), None),
    ("RW q=0.1", "out", g_gauss(ker_rw(0.1) + nz()), None),
    ("RW q=1", "out", g_gauss(ker_rw(1.0) + nz()), None),
    ("periodic P=7", "out", g_gauss(ker_cos(7) + nz()), 7),
    ("periodic P=12", "out", g_gauss(ker_cos(12) + nz()), 12),
    ("chirp 8->7", "out", g_gauss(chirp_cov() + nz()), 7),
    ("trend slope x10", "out", g_gauss(ker_trend(0.6, 4.0) + nz()), None),
    ("trend+season", "out", g_gauss(0.5 * ker_trend() + 0.5 * ker_cos(8) + nz()), None),
    ("random level + AR+", "out", g_gauss(9.0 + ker_ar(0.85) + nz()), None),
    ("mult. seasonal", "out", g_gauss(growing_cov() + nz()), None),
    ("level shift", "out", g_level_shift, None),
    ("logistic map", "out", g_logistic, None),
    ("AR+ x5", "rescaled in-bank", g_gauss(25.0 * bank[1]["covariance"]), None),
    ("periodic x5", "rescaled in-bank", g_gauss(25.0 * bank[3]["covariance"]), None),
    ("RBF x5", "rescaled in-bank", g_gauss(25.0 * bank[5]["covariance"]), None),
]
NAIVE = ["zero", "last", "mean", "drift", "SN8", "AR1", "AR2", "AR3"]


def predictors(X, period):
    P = {"bank": bayes_prediction(X, bank, pi)[0], "bankLin": X @ A_LIN.T,
         "zero": f_zero(X), "last": f_last(X), "mean": f_mean(X), "drift": f_drift(X),
         "SN8": f_seasonal(X, 8), "AR1": f_local_ar(X, 1), "AR2": f_local_ar(X, 2),
         "AR3": f_local_ar(X, 3)}
    if period is not None:
        P["SNtrue"] = f_seasonal(X, period)
    return P


def main():
    ss = np.random.SeedSequence(SEED).spawn(2 * len(CASES))
    res = {}
    print(f"{'case':20s} {'class':16s} {'bank':>8s} {'bestNaive(sel)':>16s} {'bank - bestNaive':>18s} {'z':>6s}"
          f" | {'bank - SNtrue':>16s} {'z':>6s} | {'student - bestN':>16s} {'z':>6s}")
    for i, (name, cls, gen, period) in enumerate(CASES):
        rs, rt = np.random.default_rng(ss[2 * i]), np.random.default_rng(ss[2 * i + 1])
        Wsel = gen(N_SEL, rs)
        Psel = predictors(Wsel[:, :L], None)
        best = min(NAIVE, key=lambda k: rowloss(Wsel[:, L:], Psel[k]).mean())
        W = gen(N, rt)
        X, Y = W[:, :L], W[:, L:]
        P = predictors(X, period)
        P["student"] = predict_from_saved(MODEL, X, model="gated")
        d = paired(Y, P["bank"], P[best])
        ds = paired(Y, P["student"], P[best])
        dsn = paired(Y, P["bank"], P["SNtrue"]) if "SNtrue" in P else None
        mse = {k: mean_se(rowloss(Y, v)) for k, v in P.items()}
        ar12 = paired(Y, P["AR2"], P["AR1"])
        ar23 = paired(Y, P["AR3"], P["AR2"])
        res[name] = dict(cls=cls, best_naive_selected=best, mse=mse, bank_minus_best=d,
                         student_minus_best=ds, bank_minus_SNtrue=dsn,
                         bank_minus_bankLin=paired(Y, P["bank"], P["bankLin"]),
                         AR2_minus_AR1=ar12, AR3_minus_AR2=ar23)
        sn = f"{dsn[0]:+9.4f}±{dsn[1]:.4f} {dsn[0] / dsn[1]:6.1f}" if dsn else f"{'-':>16s} {'':>6s}"
        print(f"{name:20s} {cls:16s} {mse['bank'][0]:8.4f} {best:>8s} {mse[best][0]:7.4f}"
              f" {d[0]:+10.4f}±{d[1]:.4f} {d[0] / d[1]:6.1f} | {sn} | {ds[0]:+9.4f}±{ds[1]:.4f} {ds[0] / ds[1]:6.1f}",
              flush=True)
    lose_nonoracle = [n for n, r in res.items() if r["bank_minus_best"][0] / r["bank_minus_best"][1] > 5]
    lose_any = sorted(set(lose_nonoracle) | {n for n, r in res.items() if r["bank_minus_SNtrue"]
                                             and r["bank_minus_SNtrue"][0] / r["bank_minus_SNtrue"][1] > 5})
    win = [n for n, r in res.items() if r["bank_minus_best"][0] / r["bank_minus_best"][1] < -5]
    st_lose = [n for n, r in res.items() if r["student_minus_best"][0] / r["student_minus_best"][1] > 5]
    print(f"\nbank worse than best NON-ORACLE naive (z>5): {len(lose_nonoracle)}/{len(res)} -> {lose_nonoracle}")
    print(f"bank worse than best naive incl. SNtrue (z>5): {len(lose_any)}/{len(res)}")
    print(f"bank better than best non-oracle naive (z<-5): {len(win)} -> {win}")
    print(f"student worse than best non-oracle naive (z>5): {len(st_lose)}/{len(res)} -> {st_lose}")
    print("relative size of the loss, (bank - bestNaive)/bestNaive:")
    for n in lose_nonoracle:
        r = res[n]
        print(f"   {n:20s} {r['bank_minus_best'][0] / r['mse'][r['best_naive_selected']][0]:+7.1%}"
              f"  [{r['best_naive_selected']}]  class={r['cls']}")
    print("bank minus its own best-linear predictor (z>5 => 'reversal' under Q):")
    for n, r in res.items():
        d = r["bank_minus_bankLin"]
        if d[0] / d[1] > 5:
            print(f"   {n:20s} {d[0]:+.4f}±{d[1]:.4f}")
    print("\nB3.3 check: more lags in a per-window (finite-sample) AR fit, paired over the same windows")
    for n in ("in-bank white", "AR(0.5)", "AR+ x5", "trend+season"):
        r = res[n]
        print(f"   {n:20s} AR2-AR1 {r['AR2_minus_AR1'][0]:+.4f}±{r['AR2_minus_AR1'][1]:.4f}"
              f"   AR3-AR2 {r['AR3_minus_AR2'][0]:+.4f}±{r['AR3_minus_AR2'][1]:.4f}")
    (CHECK / "results" / "c02_misspec_indep.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
