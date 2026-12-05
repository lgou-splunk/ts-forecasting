"""Method (a'): ID-supervised GENERATIVE reference (complete-data maximum likelihood, plug-in Bayes).

With the true IDs, the maximum-likelihood estimate of the joint Gaussian mixture is closed form:
pi_k = n_k/n, mu_k = sample mean, Sigma_k = sample covariance (MLE, divisor n_k) of the windows z=[x;y]
of mechanism k.  Plugging it into the GMR formula gives a predictor in the same QMoE architecture.
  plugin_free : free means  -> 2023-parameter architecture (same class as the prototype)
  plugin_zero : means fixed at 0 (Sigma_k = Z_k'Z_k/n_k) -> 1718-parameter reduced architecture
This separates "having IDs" from "how efficiently the IDs are used" (prototype = discriminative CE + OLS).

usage: python run_a2_plugin.py N_TRAIN SEED [SEED ...]
"""
import sys
from common import *  # noqa: F401,F403


def run(n, seed, T):
    X, Y, ids = train_set(seed, n)
    Z = np.column_stack((X, Y))
    out = {}
    for variant in ("plugin_free", "plugin_zero"):
        w = np.array([np.mean(ids == k) for k in range(KT)])
        if variant == "plugin_free":
            mu = np.stack([Z[ids == k].mean(0) for k in range(KT)])
            cov = np.stack([np.cov(Z[ids == k].T, bias=True) for k in range(KT)])
            Wr, E = gmr_params(w, mu, cov, linear=True, intercept=True)
            g = moe_predict(T.X, Wr, E, True, True)
            npar = n_params_moe(KT, True, True, gauge_fixed=False)
        else:
            cov = np.stack([Z[ids == k].T @ Z[ids == k] / np.sum(ids == k) for k in range(KT)])
            Wr, E = gmr_params(w, np.zeros((KT, L + M)), cov, linear=False, intercept=False)
            g = moe_predict(T.X, Wr, E, False, False)
            npar = n_params_moe(KT, False, False, gauge_fixed=True)
        ev = evaluate(g, T)
        out[variant] = dict(test=ev, n_params_architecture=npar)
        np.savez_compressed(os.path.join(PAR, f"a2_{variant}_n{n}_s{seed}.npz"), W=Wr, E=E)
        log(f"(a') {variant} n={n} s={seed}: excess={ev['excess']:.5f}+-{ev['excess_se']:.5f} approx={ev['approx']:.5f}")
    return out


if __name__ == "__main__":
    n = int(sys.argv[1])
    T = test_set()
    for s in [int(x) for x in sys.argv[2:]]:
        save_json(dict(method="a2_plugin", n_train=n, seed=s, results=run(n, s, T)),
                  os.path.join(RES, f"a2_plugin_n{n}_s{s}.json"))
