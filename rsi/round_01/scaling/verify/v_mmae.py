"""Independent check of claim scaling-mmae-exact (and scaling-r14-state-recursion).

My own Kalman bank, written from scratch, with DIFFERENT state-space realisations where possible:
  white      : F=0, Q=1, P0=1
  AR +-0.85  : F=+-0.85, Q=1-0.85^2, P0=1
  periodic   : rotation by omega=2pi/8 on (u,v), P0=I, Q=0
  trend      : CONSTANT state (a,b), F=I, Q=0, P0=diag(0.6,0.4) and TIME-VARYING observation row
               H_t = [1, t/(L-1)], t = -L+1..M   (the implementer used an integrated (level,slope) state)
Filter in information-free standard form, one mechanism at a time, vectorised over histories.
Compared against the prototype's own dense functions (pattern_bank / posterior / bayes_prediction)
on fresh histories (seed SeedSequence([4242, L])) drawn from the full 7-mechanism prior.
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, posterior, bayes_prediction  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
M = 8
RN = 0.1 + 1e-10      # observation noise incl. the prototype's jitter
OM = 2 * np.pi / 8


def mechanisms(L):
    c, s = np.cos(OM), np.sin(OM)
    tt = np.arange(-L + 1, M + 1, dtype=float)
    Ht_trend = np.stack([np.ones_like(tt), tt / max(L - 1, 1)], 1)       # (L+M, 2)
    return {
        "white": dict(F=np.zeros((1, 1)), Q=np.ones((1, 1)), P0=np.ones((1, 1)), H=lambda i: np.array([1.0])),
        "AR_positive_OU": dict(F=np.array([[0.85]]), Q=np.array([[1 - 0.85 ** 2]]), P0=np.ones((1, 1)),
                               H=lambda i: np.array([1.0])),
        "AR_negative": dict(F=np.array([[-0.85]]), Q=np.array([[1 - 0.85 ** 2]]), P0=np.ones((1, 1)),
                            H=lambda i: np.array([1.0])),
        "periodic": dict(F=np.array([[c, s], [-s, c]]), Q=np.zeros((2, 2)), P0=np.eye(2),
                         H=lambda i: np.array([1.0, 0.0])),
        "linear_trend": dict(F=np.eye(2), Q=np.zeros((2, 2)), P0=np.diag([0.6, 0.4]),
                             H=lambda i, Ht=Ht_trend: Ht[i]),
    }


def kalman(X, mech):
    """Return loglik (n,), forecast means (n,M), forecast variances (M,) for one mechanism."""
    n, L = X.shape
    F, Q, P = mech["F"], mech["Q"], mech["P0"].copy()
    d = F.shape[0]
    m = np.zeros((n, d))
    ll = np.zeros(n)
    for i in range(L):
        H = mech["H"](i)
        S = H @ P @ H + RN
        Kg = P @ H / S
        e = X[:, i] - m @ H
        ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S)
        m = m + e[:, None] * Kg[None, :]
        P = P - np.outer(Kg, Kg) * S
        P = 0.5 * (P + P.T)
        # predict
        m = m @ F.T
        P = F @ P @ F.T + Q
    means = np.empty((n, M))
    var = np.empty(M)
    for h in range(M):
        H = mech["H"](L + h)
        means[:, h] = m @ H
        var[h] = H @ P @ H + RN
        m = m @ F.T
        P = F @ P @ F.T + Q
    return ll, means, var


def implied_cov(mech, T):
    """Covariance of x_1..x_T implied by the SSM (state recursion), for the R14 check."""
    F, Q = mech["F"], mech["Q"]
    Ps = [mech["P0"].copy()]
    for t in range(T - 1):
        Ps.append(F @ Ps[-1] @ F.T + Q)
    C = np.empty((T, T))
    for s in range(T):
        v = Ps[s]            # Cov(z_t, z_s) for t >= s is F^{t-s} P_s
        for t in range(s, T):
            C[t, s] = C[s, t] = mech["H"](t) @ v @ mech["H"](s)
            v = F @ v
    return C + RN * np.eye(T)


def main():
    out = {}
    for L in (16, 64, 256):
        t0 = time.time()
        bank = pattern_bank(L, M)
        names = [b["name"] for b in bank]
        mech = mechanisms(L)
        rng = np.random.default_rng(np.random.SeedSequence([4242, L]))
        n = 3000 if L <= 64 else 1000
        traj, lab = sample(bank, np.full(7, 1 / 7), n, rng)
        X = traj[:, :L]
        cov_err = {nm: float(np.abs(implied_cov(mech[nm], L + M) - bank[names.index(nm)]["covariance"]).max())
                   for nm in mech}
        ss_names = list(mech)
        sub = [bank[names.index(nm)] for nm in ss_names]
        pi5 = np.full(5, 0.2)
        mean_d, var_d, w_d, ex_d = bayes_prediction(X, sub, pi5)
        ll_d = np.stack([-0.5 * (L * np.log(2 * np.pi) + b["logdet"] + np.einsum("ni,ij,nj->n", X, b["precision"], X))
                         for b in sub], 1)
        lls, mus, vs = [], [], []
        for nm in ss_names:
            a, b_, c_ = kalman(X, mech[nm])
            lls.append(a)
            mus.append(b_)
            vs.append(c_)
        ll_k = np.stack(lls, 1)
        mu_k = np.stack(mus, 1)
        V_k = np.stack(vs)
        lg = ll_k + np.log(pi5)
        w_k = np.exp(lg - logsumexp(lg, 1, keepdims=True))
        mean_k = np.einsum("nk,nkh->nh", w_k, mu_k)
        var_k = w_k @ V_k + np.einsum("nk,nkh->nh", w_k, (mu_k - mean_k[:, None]) ** 2)
        # also compare the posterior() function directly
        w_post = posterior(X, sub, pi5)
        res = dict(n=n, covariance_identity_max_abs=cov_err,
                   loglik_max_abs=float(np.abs(ll_k - ll_d).max()),
                   loglik_max_rel=float((np.abs(ll_k - ll_d) / np.abs(ll_d)).max()),
                   weights_max_abs=float(np.abs(w_k - w_d).max()),
                   weights_vs_posterior_fn=float(np.abs(w_k - w_post).max()),
                   expert_means_max_abs=float(np.abs(mu_k - ex_d).max()),
                   expert_var_max_abs=float(max(np.abs(V_k[j] - np.diag(sub[j]["S"])).max() for j in range(5))),
                   mixture_mean_max_abs=float(np.abs(mean_k - mean_d).max()),
                   mixture_var_max_abs=float(np.abs(var_k - var_d).max()),
                   elapsed_s=time.time() - t0)
        out[f"L{L}"] = res
        print(f"L={L}: cov {max(cov_err.values()):.1e} ll {res['loglik_max_abs']:.1e} (rel {res['loglik_max_rel']:.1e}) "
              f"w {res['weights_max_abs']:.1e} experts {res['expert_means_max_abs']:.1e} var {res['expert_var_max_abs']:.1e} "
              f"mix mean {res['mixture_mean_max_abs']:.1e} mix var {res['mixture_var_max_abs']:.1e} ({res['elapsed_s']:.1f}s)",
              flush=True)
    json.dump(out, open(os.path.join(HERE, "v_mmae.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
