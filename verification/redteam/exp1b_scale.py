"""Exp 1b (R02): amplitude mismatch on IN-BANK mechanisms -> overconfident gating.

Windows from each bank mechanism k are multiplied by c (signal AND noise, so the
true conditional mean is still A_k x: the experts are exactly right and only
the gate can fail). For c in C_GRID we report, per mechanism and pooled:
  nMSE = MSE / c^2 for bank-Bayes, the ID oracle A_k x, bank-linear, RevIN+bank
  (history-only per-window standardisation, then bank-Bayes, then de-normalise),
  the location-scale-equivariant bank (bankLS), last value and zero;
  MAP accuracy, mean max posterior weight, P(max w > 0.99), the fraction of
  windows that are confidently wrong (max w > 0.99 and MAP != k), and the
  calibration ratio realised MSE / mean predictive variance tr V(x)/M.
Seed: SeedSequence(20261206), one child per (c, k). N = 10000 per cell.
"""
import json

import numpy as np

from common import (get_bank, bank_linear, bayes_prediction, ls_equivariant, revin,
                    pred_last, pred_zero, mse_se, paired, row_mse, SHORT, L, M, HERE)

N = 10000
C_GRID = [0.2, 0.5, 1.0, 2.0, 5.0]
SEED = 20261206
bank, pi = get_bank()
A_LIN, _ = bank_linear(bank, pi)
K = len(bank)


def revin_bank(X):
    Xn, mu, sd = revin(X)
    m = bayes_prediction(Xn, bank, pi)[0]
    return mu + sd * m


def main():
    seqs = np.random.SeedSequence(SEED).spawn(len(C_GRID) * K)
    out = {}
    print(f"{'c':>4s} {'mech':>6s} | {'nMSE bankBayes':>15s} {'oracle':>7s} {'bankLin':>7s} {'RevIN':>7s}"
          f" {'bankLS':>7s} {'last':>7s} {'zero':>7s} | {'MAPacc':>6s} {'meanMaxW':>8s} {'P(w>.99)':>8s}"
          f" {'confWrong':>9s} {'calib':>6s} | top posterior")
    for ci, c in enumerate(C_GRID):
        pooled = {key: [] for key in ("Y", "bb", "or", "bl", "rv", "ls", "last", "zero", "var", "W", "k")}
        for k, it in enumerate(bank):
            rng = np.random.default_rng(seqs[ci * K + k])
            Xf = c * (rng.normal(size=(N, L + M)) @ it["chol"].T)
            X, Y = Xf[:, :L], Xf[:, L:]
            mean, var, W, _ = bayes_prediction(X, bank, pi)
            preds = dict(bb=mean, oracle=X @ it["A"].T, bl=X @ A_LIN.T, rv=revin_bank(X),
                         ls=ls_equivariant(X, bank, pi)[0], last=pred_last(X), zero=pred_zero(X))
            s = {key: mse_se(Y, v) for key, v in preds.items()}
            mapk = W.argmax(1)
            maxw = W.max(1)
            rec = dict(nmse={key: dict(mse=v[0] / c ** 2, se=v[1] / c ** 2) for key, v in s.items()},
                       map_accuracy=float((mapk == k).mean()),
                       mean_max_weight=float(maxw.mean()),
                       frac_maxw_gt_0p99=float((maxw > 0.99).mean()),
                       frac_confidently_wrong=float(((maxw > 0.99) & (mapk != k)).mean()),
                       calibration_ratio=float(s["bb"][0] / var.mean()),
                       mean_posterior=W.mean(0).round(4).tolist(),
                       paired_bb_minus_last=[v / c ** 2 for v in paired(Y, mean, preds["last"])],
                       paired_bb_minus_bl=[v / c ** 2 for v in paired(Y, mean, preds["bl"])],
                       paired_bb_minus_oracle=[v / c ** 2 for v in paired(Y, mean, preds["oracle"])])
            out[f"c={c}|{SHORT[k]}"] = rec
            top = np.argsort(-W.mean(0))[:2]
            print(f"{c:4.1f} {SHORT[k]:>6s} | {s['bb'][0] / c**2:8.4f}±{s['bb'][1] / c**2:.4f}"
                  f" {s['oracle'][0] / c**2:7.4f} {s['bl'][0] / c**2:7.4f} {s['rv'][0] / c**2:7.4f}"
                  f" {s['ls'][0] / c**2:7.4f} {s['last'][0] / c**2:7.4f} {s['zero'][0] / c**2:7.4f} |"
                  f" {rec['map_accuracy']:6.3f} {rec['mean_max_weight']:8.3f} {rec['frac_maxw_gt_0p99']:8.3f}"
                  f" {rec['frac_confidently_wrong']:9.3f} {rec['calibration_ratio']:6.2f} |"
                  + " ".join(f"{SHORT[j]}:{W.mean(0)[j]:.2f}" for j in top), flush=True)
            for key, v in (("Y", Y), ("bb", mean), ("or", preds["oracle"]), ("bl", preds["bl"]),
                           ("rv", preds["rv"]), ("ls", preds["ls"]), ("last", preds["last"]),
                           ("zero", preds["zero"]), ("var", var), ("W", W), ("k", np.full(N, k))):
                pooled[key].append(v)
        P = {key: np.concatenate(v) for key, v in pooled.items()}
        s = {key: mse_se(P["Y"], P[key]) for key in ("bb", "or", "bl", "rv", "ls", "last", "zero")}
        mapk = P["W"].argmax(1)
        maxw = P["W"].max(1)
        rec = dict(nmse={key: dict(mse=v[0] / c ** 2, se=v[1] / c ** 2) for key, v in s.items()},
                   map_accuracy=float((mapk == P["k"]).mean()),
                   mean_max_weight=float(maxw.mean()),
                   frac_maxw_gt_0p99=float((maxw > 0.99).mean()),
                   frac_confidently_wrong=float(((maxw > 0.99) & (mapk != P["k"])).mean()),
                   calibration_ratio=float(s["bb"][0] / P["var"].mean()),
                   paired_bb_minus_bl=[v / c ** 2 for v in paired(P["Y"], P["bb"], P["bl"])],
                   paired_bb_minus_rv=[v / c ** 2 for v in paired(P["Y"], P["bb"], P["rv"])],
                   paired_bb_minus_ls=[v / c ** 2 for v in paired(P["Y"], P["bb"], P["ls"])],
                   paired_bb_minus_oracle=[v / c ** 2 for v in paired(P["Y"], P["bb"], P["or"])])
        out[f"c={c}|POOLED"] = rec
        print(f"{c:4.1f} {'POOL':>6s} | {s['bb'][0] / c**2:8.4f}±{s['bb'][1] / c**2:.4f}"
              f" {s['or'][0] / c**2:7.4f} {s['bl'][0] / c**2:7.4f} {s['rv'][0] / c**2:7.4f}"
              f" {s['ls'][0] / c**2:7.4f} {s['last'][0] / c**2:7.4f} {s['zero'][0] / c**2:7.4f} |"
              f" {rec['map_accuracy']:6.3f} {rec['mean_max_weight']:8.3f} {rec['frac_maxw_gt_0p99']:8.3f}"
              f" {rec['frac_confidently_wrong']:9.3f} {rec['calibration_ratio']:6.2f} |"
              f" bb-bl {rec['paired_bb_minus_bl'][0]:+.4f}±{rec['paired_bb_minus_bl'][1]:.4f}"
              f" bb-RevIN {rec['paired_bb_minus_rv'][0]:+.4f}±{rec['paired_bb_minus_rv'][1]:.4f}")
        print("-" * 150)
    path = HERE / "results" / "exp1b_scale.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
