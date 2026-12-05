"""Part 2 (R07) check 3: state-space approximations of the non-Markov prototype kernels at L = 16.

Targets: RBF(ell=3): k = exp(-tau^2/18);  local_periodic: cos(2 pi tau/8) exp(-tau^2/288).
Approximations (all unit variance, discretised exactly at unit step):
  * Matern-nu substitutes, nu in {1/2,3/2,5/2,7/2} (state dim nu+1/2), length-scale either equal to the
    target's ("naive") or chosen to minimise KL(N(0,C_true) || N(0,C_approx)) on the 24-point joint
    window with noise (a property of the prior only; no test data involved);
  * Taylor-series (Hartikainen & Sarkka 2010) spectral approximations of the RBF of order N
    (state dim N); for local_periodic the envelope RBF(12) is approximated and combined with the
    exact rotation by a Kronecker product (state dim 2N).
Metrics: max |k_approx - k| over lags 0..23; KL on the 24-window and on the 16-point history;
expert excess tr(dA C dA')/M when the mechanism is known; and the excess Bayes risk of the full
7-mechanism forecaster in which BOTH non-Markov mechanisms are replaced (data from the exact prior;
paired on a common test set of N windows), plus the 'drop both' alternative.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, bayes_prediction  # noqa: E402
import ss_lib as ss  # noqa: E402

L, M = 16, 8
T = L + M
R = ss.NOISE + ss.JITTER
tau = np.arange(T)
lagm = np.abs(tau[:, None] - tau[None, :])
N_TEST = int(os.environ.get("NM_N", "200000"))


def kernel_true(name):
    if name == "RBF":
        return np.exp(-tau ** 2 / 18.0)
    return np.cos(2 * np.pi * tau / 8) * np.exp(-tau ** 2 / 288.0)


def toeplitz_cov(k):
    return k[lagm] + R * np.eye(T)


def entry(name, cov):
    """Bank entry in the prototype's dict format."""
    C = cov[:L, :L]
    B = cov[L:, :L]
    V = cov[L:, L:]
    f = cho_factor(C, lower=True)
    A = cho_solve(f, B.T).T
    return dict(name=name, covariance=cov, chol=np.linalg.cholesky(cov), C=C, A=A, S=V - A @ B.T,
                precision=cho_solve(f, np.eye(L)), logdet=2 * np.log(np.diag(f[0])).sum())


def approx_model(target, method, order, ell=None):
    """Return the SSM approximation of `target` ('RBF' or 'local_periodic')."""
    base_ell = 3.0 if target == "RBF" else 12.0
    if method == "taylor":
        env, _ = ss.taylor_rbf_ssm(order, base_ell)
    else:
        env = ss.matern_ssm(order, ell if ell is not None else base_ell)
    if target == "RBF":
        return env
    return ss.quasi_periodic_ssm(env, name="local_periodic")


def metrics(target, model):
    kt = kernel_true(target)
    ka = ss.ssm_kernel(model, T)
    Ct = toeplitz_cov(kt)
    Ca = toeplitz_cov(ka)
    et, ea = entry(target, Ct), entry(target, Ca)
    dA = ea["A"] - et["A"]
    return dict(state_dim=model.d, kernel_max_abs_err=float(np.max(np.abs(ka - kt))),
                KL_window24=float(ss.gauss_kl(Ct, Ca)), KL_history16=float(ss.gauss_kl(Ct[:L, :L], Ca[:L, :L])),
                expert_excess_known_mechanism=float(np.einsum("ij,jk,ik->", dA, et["C"], dA) / M)), Ca


def fit_matern_ell(target, p):
    Ct = toeplitz_cov(kernel_true(target))

    def obj(logell):
        m = approx_model(target, "matern", p, ell=float(np.exp(logell)))
        return ss.gauss_kl(Ct, toeplitz_cov(ss.ssm_kernel(m, T)))
    base = np.log(3.0 if target == "RBF" else 12.0)
    r = minimize_scalar(obj, bounds=(base - 3, base + 3), method="bounded", options=dict(xatol=1e-6))
    return float(np.exp(r.x)), float(r.fun)


def main():
    t0 = time.time()
    bank = pattern_bank(L, M)
    names = [b["name"] for b in bank]
    pi7 = np.full(7, 1 / 7)
    # sanity: our Toeplitz reconstruction equals the prototype covariance for RBF / LP
    recon = {t: float(np.max(np.abs(toeplitz_cov(kernel_true(t)) - bank[names.index(t)]["covariance"])))
             for t in ("RBF", "local_periodic")}
    rng = np.random.default_rng(np.random.SeedSequence([20261205, 16, 7]))
    traj, lab = sample(bank, pi7, N_TEST, rng)
    X, Y = traj[:, :L], traj[:, L:]
    m_true, v_true, _, _ = bayes_prediction(X, bank, pi7)
    R_bayes = float(v_true.mean())
    R_bayes_se = float(v_true.mean(1).std(ddof=1) / np.sqrt(N_TEST))
    loss_true = np.mean((Y - m_true) ** 2, axis=1)

    methods = []
    for p in (0, 1, 2, 3):
        methods.append(("matern_naive", p, None))
        methods.append(("matern_klfit", p, "fit"))
    for N in (2, 3, 4, 5, 6, 8, 10, 12):
        methods.append(("taylor", N, None))
    rows = []
    for meth, order, ellopt in methods:
        per_target = {}
        cov_by_target = {}
        for target in ("RBF", "local_periodic"):
            ell = None
            if meth.startswith("matern"):
                if ellopt == "fit":
                    ell, _ = fit_matern_ell(target, order)
                else:
                    ell = 3.0 if target == "RBF" else 12.0
            model = approx_model(target, "taylor" if meth == "taylor" else "matern", order, ell=ell)
            met, Ca = metrics(target, model)
            met["ell"] = ell
            per_target[target] = met
            cov_by_target[target] = Ca
        # full-bank excess with both non-Markov mechanisms replaced
        bank_a = [entry(b["name"], cov_by_target[b["name"]]) if b["name"] in cov_by_target else b for b in bank]
        m_a, _, _, _ = bayes_prediction(X, bank_a, pi7)
        ex = np.sum((m_a - m_true) ** 2, axis=1) / M
        dl = np.mean((Y - m_a) ** 2, axis=1) - loss_true
        label = f"{meth}_{'nu' + str(2*order+1) + '/2' if meth.startswith('matern') else 'N' + str(order)}"
        row = dict(method=label, per_target=per_target,
                   bank_excess=float(ex.mean()), bank_excess_se=float(ex.std(ddof=1) / np.sqrt(N_TEST)),
                   bank_excess_rel=float(ex.mean() / R_bayes),
                   paired_mse_diff=float(dl.mean()), paired_mse_diff_se=float(dl.std(ddof=1) / np.sqrt(N_TEST)))
        rows.append(row)
        print(f"{label:22s} d=({per_target['RBF']['state_dim']},{per_target['local_periodic']['state_dim']}) "
              f"kerr=({per_target['RBF']['kernel_max_abs_err']:.1e},{per_target['local_periodic']['kernel_max_abs_err']:.1e}) "
              f"KL24=({per_target['RBF']['KL_window24']:.2e},{per_target['local_periodic']['KL_window24']:.2e}) "
              f"expert=({per_target['RBF']['expert_excess_known_mechanism']:.1e},{per_target['local_periodic']['expert_excess_known_mechanism']:.1e}) "
              f"bank excess {row['bank_excess']:.2e}+-{row['bank_excess_se']:.1e} ({100*row['bank_excess_rel']:.3f}% of R)",
              flush=True)
    # drop both non-Markov mechanisms
    keep = [i for i, b in enumerate(bank) if b["name"] not in ("RBF", "local_periodic")]
    m_d, _, _, _ = bayes_prediction(X, [bank[i] for i in keep], np.full(len(keep), 1 / len(keep)))
    ex = np.sum((m_d - m_true) ** 2, axis=1) / M
    drop = dict(bank_excess=float(ex.mean()), bank_excess_se=float(ex.std(ddof=1) / np.sqrt(N_TEST)),
                bank_excess_rel=float(ex.mean() / R_bayes))
    print(f"drop RBF+LP: bank excess {drop['bank_excess']:.3e} ({100*drop['bank_excess_rel']:.2f}% of R)")
    out = dict(L=L, M=M, N_test=N_TEST, seed=[20261205, 16, 7], R_Bayes_exact_bank=R_bayes, R_Bayes_se=R_bayes_se,
               reconstruction_check=recon, rows=rows, drop_both=drop, elapsed_s=time.time() - t0)
    with open(os.path.join(HERE, "results", "p2_nonmarkov.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
