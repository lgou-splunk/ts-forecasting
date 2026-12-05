"""C03: spot-check of redteam-03 (R09 parameter sweep), new seed 24680.

For selected single-Gaussian test mechanisms (latent var 1, noise var 0.1) we compute
  R_zero = tr(D)/M and R_oracle = tr(S)/M EXACTLY, and R_bank by Monte Carlo (N=20000),
  capture = (R_zero - R_bank)/(R_zero - R_oracle) with a delta-method SE,
  bank minus best NON-ORACLE naive (chosen on an independent selection sample of 5000),
  bank minus seasonal naive at the TRUE period (oracle-informed; integer P <= 16 only).
Claims checked: "skill capture is 0.98-0.99 at the bank's own values"; "every integer period
3-16 other than 8 loses to seasonal naive"; losses at phi=+-0.5, RBF ell=8,12.
Usage: python c03_sweep_spotcheck.py
"""
import json

import numpy as np

from ck_common import (CHECK, L, M, bank_and_pi, bayes_prediction, gauss_component, draw, ker_ar,
                       ker_cos, ker_rbf, nz, f_zero, f_last, f_mean, f_drift, f_seasonal,
                       f_local_ar, rowloss, mean_se, paired)

SEED = 24680
N, N_SEL = 20000, 5000
bank, pi = bank_and_pi()
GRID = [("AR", 0.85), ("AR", -0.85), ("period", 8), ("RBF", 3),            # the bank's own values
        ("AR", 0.5), ("AR", -0.5), ("period", 7), ("period", 9), ("period", 12), ("period", 16),
        ("RBF", 8), ("RBF", 12), ("period", 3), ("period", 4), ("period", 5), ("period", 6), ("period", 10),
        ("period", 14)]
NAIVE = ["zero", "last", "mean", "drift", "SN8", "AR1", "AR2", "AR3"]


def cov_of(fam, v):
    k = {"AR": ker_ar, "period": ker_cos, "RBF": ker_rbf}[fam](v)
    return k + nz()


def naive_preds(X):
    return {"zero": f_zero(X), "last": f_last(X), "mean": f_mean(X), "drift": f_drift(X),
            "SN8": f_seasonal(X, 8), "AR1": f_local_ar(X, 1), "AR2": f_local_ar(X, 2),
            "AR3": f_local_ar(X, 3)}


def main():
    ss = np.random.SeedSequence(SEED).spawn(2 * len(GRID))
    out = []
    print(f"{'fam':>6s} {'val':>5s} | {'R_oracle':>8s} {'R_zero':>7s} {'R_bank':>15s} | {'capture':>15s} |"
          f" {'bank - best non-oracle naive':>30s} | {'bank - SNtrue':>18s}")
    for i, (fam, v) in enumerate(GRID):
        comp = gauss_component(cov_of(fam, v))
        r_or, r_zero = np.trace(comp["S"]) / M, np.trace(comp["D"]) / M
        Wsel = draw(comp["cov"], N_SEL, np.random.default_rng(ss[2 * i]))
        ps = naive_preds(Wsel[:, :L])
        best = min(NAIVE, key=lambda k: rowloss(Wsel[:, L:], ps[k]).mean())
        W = draw(comp["cov"], N, np.random.default_rng(ss[2 * i + 1]))
        X, Y = W[:, :L], W[:, L:]
        bank_pred = bayes_prediction(X, bank, pi)[0]
        lb = rowloss(Y, bank_pred)
        lz = rowloss(Y, np.zeros_like(Y))
        # capture with zero-risk taken from the SAME windows (paired) to reduce noise:
        # capture = E[lz - lb]/(R_zero - R_oracle)
        dz = mean_se(lz - lb)
        cap, cap_se = dz[0] / (r_zero - r_or), dz[1] / (r_zero - r_or)
        P = naive_preds(X)
        d = paired(Y, bank_pred, P[best])
        rec = dict(family=fam, value=v, R_oracle=r_or, R_zero=r_zero, R_bank=mean_se(lb),
                   capture=(cap, cap_se), best_nonoracle=best, bank_minus_best=d)
        sn = ""
        if fam == "period" and float(v).is_integer() and v <= L:
            dsn = paired(Y, bank_pred, f_seasonal(X, int(v)))
            rec["bank_minus_SNtrue"] = dsn
            sn = f"{dsn[0]:+8.4f}±{dsn[1]:.4f} z={dsn[0] / dsn[1]:5.1f}"
        out.append(rec)
        print(f"{fam:>6s} {v:5.2f} | {r_or:8.4f} {r_zero:7.4f} {rec['R_bank'][0]:8.4f}±{rec['R_bank'][1]:.4f} |"
              f" {cap:7.3f}±{cap_se:.3f} | {d[0]:+8.4f}±{d[1]:.4f} z={d[0] / d[1]:6.1f} [{best:5s}] | {sn}",
              flush=True)
    (CHECK / "results" / "c03_sweep_spotcheck.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
