"""C08: measurement-noise (SNR) mismatch, a B3 omission that the verifier computed (exp4 part 2)
but did not report as a finding. Independent re-computation, seed 112358, N = 20000 per row.

Test windows: in-bank latent kernel (AR+ 0.85 or period-8 cos kernel) + measurement noise of
variance nu (the bank assumes 0.1). Oracle = exact Gaussian conditional mean for the true nu.
Reports MSE of oracle / bank-Bayes / zero / last, the paired excess bank - oracle, and the mean
posterior weight on the true mechanism.
Usage: python c08_snr_mismatch.py
"""
import json

import numpy as np

from ck_common import (CHECK, L, M, bank_and_pi, bayes_prediction, gauss_component, draw, ker_ar,
                       ker_cos, f_last, rowloss, mean_se, paired)

SEED = 112358
N = 20000
bank, pi = bank_and_pi()
ROWS = [("AR+", 1, ker_ar(0.85), 0.1), ("AR+", 1, ker_ar(0.85), 1.0),
        ("per8", 3, ker_cos(8), 0.1), ("per8", 3, ker_cos(8), 0.3), ("per8", 3, ker_cos(8), 1.0)]


def main():
    ss = np.random.SeedSequence(SEED).spawn(len(ROWS))
    out = []
    for i, (name, k, ker, nu) in enumerate(ROWS):
        comp = gauss_component(ker + nu * np.eye(len(ker)))
        W = draw(comp["cov"], N, np.random.default_rng(ss[i]))
        X, Y = W[:, :L], W[:, L:]
        m, _, w, _ = bayes_prediction(X, bank, pi)
        orc = X @ comp["A"].T
        r = dict(mech=name, nu=nu, oracle=mean_se(rowloss(Y, orc)), bank=mean_se(rowloss(Y, m)),
                 zero=mean_se(rowloss(Y, 0 * m)), last=mean_se(rowloss(Y, f_last(X))),
                 excess=paired(Y, m, orc), w_true=float(w[:, k].mean()))
        out.append(r)
        print(f"{name:5s} nu={nu:4.2f} | oracle {r['oracle'][0]:.4f} bank {r['bank'][0]:.4f}±{r['bank'][1]:.4f}"
              f" zero {r['zero'][0]:.4f} last {r['last'][0]:.4f} | bank - oracle {r['excess'][0]:+.4f}±"
              f"{r['excess'][1]:.4f} ({r['excess'][0] / r['oracle'][0]:+.0%}) | mean w(true) {r['w_true']:.3f}")
    (CHECK / "results" / "c08_snr_mismatch.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
