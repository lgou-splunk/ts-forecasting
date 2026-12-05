"""C04: spot-check of redteam-04 / -14 (amplitude mismatch -> overconfident gate), new seed 13579.

(a) Exact (no Monte Carlo): Occam terms -1/2 log|C_j| relative to white, and the exact mean
    and SD of the log-likelihood difference l_white - l_AR+ on AR+ windows scaled by c:
      E = -1/2 (logdet_w - logdet_a) - c^2/2 tr((P_w - P_a) C_a),
      SD = c^2/2 * sqrt(2 tr(((P_w - P_a) C_a)^2))   (Gaussian quadratic form).
(b) Monte Carlo (N=10000 per mechanism and scale, scale applied to signal AND noise):
    pooled MAP accuracy, mean max weight, share of windows with max weight > 0.99 on a
    wrong mechanism, calibration ratio realised MSE / mean tr V(x)/M, and on white windows
    the relative excess of bank-Bayes over the zero predictor (= oracle for white).
Usage: python c04_scale_spotcheck.py
"""
import json

import numpy as np

from ck_common import CHECK, L, M, NAMES, bank_and_pi, bayes_prediction, rowloss, mean_se, paired

SEED = 13579
N = 10000
C_GRID = [0.2, 0.5, 1.0, 5.0]
bank, pi = bank_and_pi()


def exact_part():
    ld = np.array([b["logdet"] for b in bank])
    print("(a) exact quantities")
    print("  Occam term -1/2 log|C_j| minus white's: "
          + ", ".join(f"{n} {(-0.5 * (l - ld[0])):+.2f}" for n, l in zip(NAMES, ld)))
    Pw, Pa, Ca = bank[0]["precision"], bank[1]["precision"], bank[1]["C"]
    Mq = (Pw - Pa) @ Ca
    out = {}
    for c in (1.0, 5.0):
        mean = -0.5 * (bank[0]["logdet"] - bank[1]["logdet"]) - 0.5 * c ** 2 * np.trace(Mq)
        sd = 0.5 * c ** 2 * np.sqrt(2 * np.trace(Mq @ Mq))
        out[c] = (mean, sd)
        print(f"  AR+ windows x{c}: E[l_white - l_AR+] = {mean:+.3f}, SD = {sd:.2f}")
    return out


def main():
    ex = exact_part()
    ss = np.random.SeedSequence(SEED).spawn(len(C_GRID) * len(bank))
    res = {}
    print("\n(b) Monte Carlo, pooled over the 7 mechanisms (N=10000 each)")
    for ci, c in enumerate(C_GRID):
        acc, maxw, confw, Ls, Vs, white = [], [], [], [], [], None
        for k, b in enumerate(bank):
            rng = np.random.default_rng(ss[ci * len(bank) + k])
            W = c * (rng.standard_normal((N, L + M)) @ b["chol"].T)
            X, Y = W[:, :L], W[:, L:]
            mean, var, Wt, _ = bayes_prediction(X, bank, pi)
            mapk = Wt.argmax(1)
            acc.append(mapk == k)
            maxw.append(Wt.max(1))
            confw.append((Wt.max(1) > 0.99) & (mapk != k))
            Ls.append(rowloss(Y, mean))
            Vs.append(var.mean(1))
            if k == 0:
                d = paired(Y, mean, np.zeros_like(Y))
                white = dict(rel_excess=d[0] / rowloss(Y, np.zeros_like(Y)).mean(), diff=d,
                             trend_weight=float(Wt[:, 6].mean()), per8_weight=float(Wt[:, 3].mean()))
        acc, maxw, confw = (np.concatenate(a) for a in (acc, maxw, confw))
        Ls, Vs = np.concatenate(Ls), np.concatenate(Vs)
        rec = dict(map_acc=float(acc.mean()), mean_maxw=float(maxw.mean()), conf_wrong=float(confw.mean()),
                   calib=float(Ls.mean() / Vs.mean()), white=white)
        res[c] = rec
        print(f"  c={c:3.1f}: MAP acc {rec['map_acc']:.3f} | mean max w {rec['mean_maxw']:.3f} |"
              f" confidently wrong {rec['conf_wrong']:.3f} | realised/predicted var {rec['calib']:.2f} |"
              f" white: bank vs zero {white['diff'][0] / c**2:+.4f}±{white['diff'][1] / c**2:.4f} (normalised)"
              f" = {white['rel_excess']:+.1%}, w_trend {white['trend_weight']:.2f}, w_per8 {white['per8_weight']:.2f}",
              flush=True)
    (CHECK / "results" / "c04_scale_spotcheck.json").write_text(
        json.dumps(dict(exact={str(k): v for k, v in ex.items()}, mc={str(k): v for k, v in res.items()}),
                   indent=1))


if __name__ == "__main__":
    main()
