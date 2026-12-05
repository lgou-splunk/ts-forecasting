"""Exp 1c (R09): discrete bank vs continuous mechanism parameters.

Test processes are single Gaussian mechanisms with a parameter swept off the
bank grid (latent variance 1, measurement-noise variance 0.1, zero mean):
  AR(1) coefficient phi, cos-kernel period P, RBF lengthscale ell.
For each value: N = 10000 windows; the oracle is the exact Gaussian conditional
mean. We report MSE of oracle / bank-Bayes / bank-linear / bankLS / zero /
last / local AR(2), AR(3) / seasonal naive at the true period (integer P <= 16),
the skill-capture ratio (R_zero - R_bank)/(R_zero - R_oracle), and the
paired SE of bank-Bayes minus the best naive baseline.
Seed: SeedSequence(20261207), one child per grid point (fixed order).
"""
import json

import numpy as np

from common import (get_bank, bank_linear, component, gaussian_windows, bayes_prediction,
                    ls_equivariant, k_ar, k_cos, noise, LAG, L, M, SHORT, pred_zero, pred_last,
                    pred_local_ar, pred_seasonal, mse_se, paired, HERE)

N = 10000
SEED = 20261207
bank, pi = get_bank()
A_LIN, _ = bank_linear(bank, pi)

GRID = ([("AR", phi) for phi in (-0.95, -0.9, -0.85, -0.7, -0.5, -0.3, 0.0, 0.3, 0.5, 0.7, 0.8,
                                  0.85, 0.9, 0.95, 0.99)]
        + [("period", P) for P in (3, 4, 5, 6, 7, 7.5, 8, 8.5, 9, 10, 12, 14, 16, 20, 24)]
        + [("RBF", ell) for ell in (1, 2, 3, 4, 6, 8, 12)])


def cov_of(fam, v):
    if fam == "AR":
        return k_ar(v) + noise()
    if fam == "period":
        return k_cos(v) + noise()
    return np.exp(-LAG ** 2 / (2.0 * v ** 2)) + noise()


def main():
    seqs = np.random.SeedSequence(SEED).spawn(len(GRID))
    out = []
    print(f"{'family':>7s} {'value':>6s} | {'oracle':>7s} {'bankBayes':>15s} {'bankLin':>7s} {'bankLS':>7s}"
          f" {'zero':>7s} {'last':>7s} {'AR2':>7s} {'AR3':>9s} {'SNtrue':>7s} | {'capture':>7s}"
          f" | bankBayes - bestNaive          | top posterior")
    for gi, (fam, v) in enumerate(GRID):
        rng = np.random.default_rng(seqs[gi])
        comp = component(cov_of(fam, v))
        Xf = gaussian_windows(comp["covariance"], N, rng)
        X, Y = Xf[:, :L], Xf[:, L:]
        mean, var, W, _ = bayes_prediction(X, bank, pi)
        preds = dict(oracle=X @ comp["A"].T, bankBayes=mean, bankLin=X @ A_LIN.T,
                     bankLS=ls_equivariant(X, bank, pi)[0], zero=pred_zero(X), last=pred_last(X),
                     AR2=pred_local_ar(X, 2), AR3=pred_local_ar(X, 3))
        if fam == "period" and float(v).is_integer() and v <= L:
            preds["SNtrue"] = pred_seasonal(X, int(v))
        s = {k: mse_se(Y, p) for k, p in preds.items()}
        naive = [k for k in ("zero", "last", "AR2", "AR3", "SNtrue") if k in s]
        best = min(naive, key=lambda k: s[k][0])
        d = paired(Y, mean, preds[best])
        gain = s["zero"][0] - s["oracle"][0]
        capture = (s["zero"][0] - s["bankBayes"][0]) / gain if abs(gain) > 1e-9 else float("nan")
        top = np.argsort(-W.mean(0))[:2]
        rec = dict(family=fam, value=v, mse={k: dict(mse=a, se=b) for k, (a, b) in s.items()},
                   capture_ratio=capture, best_naive=best, bankBayes_minus_best_naive=d,
                   mean_posterior=W.mean(0).round(4).tolist(),
                   calibration_ratio=float(s["bankBayes"][0] / var.mean()))
        out.append(rec)
        g = lambda k: f"{s[k][0]:7.4f}" if k in s else f"{'-':>7s}"
        ar3 = f"{s['AR3'][0]:9.4f}" if s["AR3"][0] < 1e4 else f"{s['AR3'][0]:9.2e}"
        print(f"{fam:>7s} {v:6.2f} | {g('oracle')} {s['bankBayes'][0]:8.4f}±{s['bankBayes'][1]:.4f}"
              f" {g('bankLin')} {g('bankLS')} {g('zero')} {g('last')} {g('AR2')} {ar3} {g('SNtrue')} |"
              f" {capture:7.3f} | {d[0]:+.4f}±{d[1]:.4f} [{best:6s}] | "
              + " ".join(f"{SHORT[j]}:{W.mean(0)[j]:.2f}" for j in top), flush=True)
    path = HERE / "results" / "exp1c_param_sweep.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
