"""Part 2 (R07) check 4: error of the full 7-mechanism Kalman bank (Taylor state-space realisations of
RBF(3) and local-periodic of order N) relative to the exact dense Bayes forecaster, at long context.
Data from the exact prototype prior (pi = 1/7); paired on a common test set per L.
Excess = E||m_kalman - m_exact||^2 / M (= paired risk difference in expectation)."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ss_lib as ss  # noqa: E402
from p2_benchmark import NAMES, proto_cov  # noqa: E402

M = 8


def dense_exact(X, L):
    n = X.shape[0]
    logits = np.empty((n, 7))
    ex = np.empty((n, 7, M))
    V = np.empty((7, M))
    for k, nm in enumerate(NAMES):
        C = proto_cov(nm, L)
        cf = cho_factor(C[:L, :L], lower=True)
        A = cho_solve(cf, C[L:, :L].T).T
        V[k] = np.diag(C[L:, L:] - A @ C[L:, :L].T)
        z = cho_solve(cf, X.T).T
        logits[:, k] = -np.log(7) - np.log(np.diag(cf[0])).sum() - 0.5 * np.einsum("ij,ij->i", X, z)
        ex[:, k] = X @ A.T
    w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    m = np.einsum("nk,nkh->nh", w, ex)
    var = w @ V + np.einsum("nk,nkh->nh", w, (ex - m[:, None, :]) ** 2)
    return m, var


def main():
    out = []
    for L in (16, 64, 256, 1024):
        t0 = time.time()
        n = 4000 if L <= 256 else 2000
        rng = np.random.default_rng(np.random.SeedSequence([20261205, 77, L]))
        ids = rng.choice(7, size=n)
        traj = np.empty((n, L + M))
        for k, nm in enumerate(NAMES):
            rows = np.flatnonzero(ids == k)
            ch = np.linalg.cholesky(proto_cov(nm, L))
            traj[rows] = rng.standard_normal((len(rows), L + M)) @ ch.T
        X, Y = traj[:, :L], traj[:, L:]
        m_ex, v_ex = dense_exact(X, L)
        R = float(v_ex.mean())
        base = ss.prototype_ssms(L)
        bym = {m.name: m for m in base}
        row = dict(L=L, n=n, R_Bayes_exact=R, R_Bayes_exact_se=float(v_ex.mean(1).std(ddof=1) / np.sqrt(n)))
        for N in (4, 6, 8, 10):
            rbf, _ = ss.taylor_rbf_ssm(N, 3.0)
            rbf.name = "RBF"
            env, _ = ss.taylor_rbf_ssm(N, 12.0)
            lp = ss.quasi_periodic_ssm(env, name="local_periodic")
            d = dict(bym)
            d["RBF"] = rbf
            d["local_periodic"] = lp
            kb = ss.KalmanBank([d[nm] for nm in NAMES], L, M)
            m_k, v_k, *_ = kb.predict(X)
            ex = np.sum((m_k - m_ex) ** 2, axis=1) / M
            dl = np.mean((Y - m_k) ** 2, axis=1) - np.mean((Y - m_ex) ** 2, axis=1)
            row[f"taylor{N}"] = dict(excess=float(ex.mean()), excess_se=float(ex.std(ddof=1) / np.sqrt(n)),
                                     excess_rel=float(ex.mean() / R), paired_mse_diff=float(dl.mean()),
                                     paired_mse_diff_se=float(dl.std(ddof=1) / np.sqrt(n)),
                                     max_abs_mean_diff=float(np.max(np.abs(m_k - m_ex))),
                                     q999_excess=float(np.quantile(ex, 0.999)))
        out.append(row)
        print(f"L={L:5d} n={n} R={R:.5f} | " + " | ".join(
            f"N={N}: excess {row[f'taylor{N}']['excess']:.2e}+-{row[f'taylor{N}']['excess_se']:.1e} "
            f"({100*row[f'taylor{N}']['excess_rel']:.4f}% R)" for N in (4, 6, 8, 10)) + f" | {time.time()-t0:.1f}s",
            flush=True)
    with open(os.path.join(HERE, "results", "p2_longctx_approx.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
