"""State-space (Kalman) realisation of the prototype mechanisms and the Kalman-bank (MMAE) form of
the closed-form Bayes forecaster.

Mechanism k = (F, Q, H, R, P0): z_1 ~ N(0, P0), z_{t+1} = F z_t + q_t, q_t ~ N(0, Q),
x_t = H z_t + e_t, e_t ~ N(0, R).  For a finite window this is exactly a zero-mean Gaussian with
covariance C_k[t,s] = H F^{t-s} P_s H' (+R on the diagonal), so the dense formulas and the Kalman
recursion compute the same log-likelihood (prediction-error decomposition)
      log p(x | k) = -1/2 sum_t [log 2 pi S_t + e_t^2 / S_t]
and the same conditional mean E[x_{L+h} | x, k] = H F^h z_{L|L}.  Hence
      m(x) = sum_k softmax_k(log pi_k + loglik_k) * H_k F_k^h z_{L|L,k}
is a bank of K linear filters (input-independent gains, i.e. a linear RNN with K heads) with a
softmax over accumulated innovation log-likelihoods: the multiple-model adaptive estimator (MMAE),
the no-switching special case of the IMM filter.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from math import factorial
from scipy.linalg import expm, solve_continuous_lyapunov, solve_discrete_lyapunov
from scipy.special import logsumexp

NOISE = 0.1
JITTER = 1e-10
LOG2PI = np.log(2 * np.pi)
OMEGA = 2 * np.pi / 8


class SSM:
    def __init__(self, name, F, Q, H, P0, R=NOISE + JITTER):
        self.name = name
        self.F = np.atleast_2d(np.asarray(F, float))
        self.Q = np.atleast_2d(np.asarray(Q, float))
        self.H = np.atleast_2d(np.asarray(H, float)).reshape(1, -1)
        self.P0 = np.atleast_2d(np.asarray(P0, float))
        self.R = float(R)
        self.d = self.F.shape[0]

    def covariance(self, T):
        """Dense covariance of x_1..x_T implied by the state-space model."""
        P = self.P0.copy()
        Ps = []
        for t in range(T):
            Ps.append(P)
            P = self.F @ P @ self.F.T + self.Q
        C = np.empty((T, T))
        for s in range(T):
            v = Ps[s] @ self.H.T            # Cov(z_s, x_s) without noise
            for t in range(s, T):
                C[t, s] = (self.H @ v).item()
                v = self.F @ v
            # symmetric fill
        C = np.tril(C) + np.tril(C, -1).T
        return C + self.R * np.eye(T)


def prototype_ssms(L):
    """Exact state-space realisations of the five Markov prototype mechanisms (window length L+M)."""
    c, s = np.cos(OMEGA), np.sin(OMEGA)
    return [
        SSM("white", [[0.0]], [[1.0]], [[1.0]], [[1.0]]),
        SSM("AR_positive_OU", [[0.85]], [[1 - 0.85 ** 2]], [[1.0]], [[1.0]]),
        SSM("AR_negative", [[-0.85]], [[1 - 0.85 ** 2]], [[1.0]], [[1.0]]),
        SSM("periodic", [[c, s], [-s, c]], np.zeros((2, 2)), [[1.0, 0.0]], np.eye(2)),
        # state (level f(t), total-window slope b); f(t) = a + b t/(L-1), t = -L+1..M
        SSM("linear_trend", [[1.0, 1.0 / max(L - 1, 1)], [0.0, 1.0]], np.zeros((2, 2)), [[1.0, 0.0]],
            [[1.0, -0.4], [-0.4, 0.4]]),
    ]


# ------------------------------------------------------------------------------------------------
# Kalman bank
# ------------------------------------------------------------------------------------------------
class KalmanBank:
    """Precomputes the input-independent Kalman quantities of each mechanism for a history length L
    and horizon M; forecasting is then a linear recursion per mechanism plus a softmax."""

    def __init__(self, ssms, L, M=8, log_pi=None):
        self.ssms = ssms
        self.L, self.M = L, M
        K = len(ssms)
        self.log_pi = np.full(K, -np.log(K)) if log_pi is None else np.asarray(log_pi, float)
        self.pre = []
        for m in ssms:
            d = m.d
            P = m.P0.copy()
            gains = np.empty((L, d))
            invS = np.empty(L)
            sumlogS = 0.0
            Pf = None
            for t in range(L):
                S = (m.H @ P @ m.H.T).item() + m.R
                k = (P @ m.H.T).ravel() / S
                gains[t] = k
                invS[t] = 1.0 / S
                sumlogS += np.log(S)
                IKH = np.eye(d) - np.outer(k, m.H.ravel())
                Pf = IKH @ P @ IKH.T + m.R * np.outer(k, k)      # Joseph form
                P = m.F @ Pf @ m.F.T + m.Q
            # forecast maps
            Gh = np.empty((M, d))
            V = np.empty(M)
            Fh = np.eye(d)
            Qh = np.zeros((d, d))
            for h in range(M):
                Qh = m.F @ Qh @ m.F.T + m.Q
                Fh = m.F @ Fh
                Gh[h] = (m.H @ Fh).ravel()
                V[h] = (m.H @ (Fh @ Pf @ Fh.T + Qh) @ m.H.T).item() + m.R
            self.pre.append(dict(gains=gains, invS=invS, sumlogS=sumlogS, Gh=Gh, V=V, PfL=Pf))
        # group mechanisms with equal state dimension for vectorised recursion
        self.groups = {}
        for i, m in enumerate(ssms):
            self.groups.setdefault(m.d, []).append(i)
        self.gpack = {}
        for d, idx in self.groups.items():
            self.gpack[d] = dict(
                idx=np.array(idx),
                F=np.stack([ssms[i].F for i in idx]),                     # (Kg,d,d)
                H=np.stack([ssms[i].H.ravel() for i in idx]),             # (Kg,d)
                gains=np.stack([self.pre[i]["gains"] for i in idx], 1),   # (L,Kg,d)
                invS=np.stack([self.pre[i]["invS"] for i in idx], 1),     # (L,Kg)
                sumlogS=np.array([self.pre[i]["sumlogS"] for i in idx]),
                Gh=np.stack([self.pre[i]["Gh"] for i in idx]),            # (Kg,M,d)
                V=np.stack([self.pre[i]["V"] for i in idx]),              # (Kg,M)
            )

    def filter(self, X):
        """Returns per-mechanism log-likelihood (n,K), forecast means (n,K,M), variances (K,M)."""
        n, L = X.shape
        assert L == self.L
        K = len(self.ssms)
        ll = np.empty((n, K))
        means = np.empty((n, K, self.M))
        for d, g in self.gpack.items():
            Kg = len(g["idx"])
            m = np.zeros((n, Kg, d))
            quad = np.zeros((n, Kg))
            F, H, gains, invS = g["F"], g["H"], g["gains"], g["invS"]
            if d == 1:
                f1 = F[:, 0, 0]
                for t in range(L):
                    e = X[:, t:t + 1] - m[:, :, 0]
                    quad += e * e * invS[t]
                    m[:, :, 0] = f1 * (m[:, :, 0] + gains[t, :, 0] * e)
                mf = m[:, :, 0] / np.where(f1 == 0, 1.0, f1)          # z_{L|L} (if F != 0)
                # forecast directly from the one-step prediction to avoid dividing by F
                fm = np.empty((n, Kg, self.M))
                for j in range(Kg):
                    fm[:, j, :] = m[:, j, 0][:, None] * (f1[j] ** np.arange(self.M))[None, :]
                means[:, g["idx"], :] = fm
            else:
                Ft = np.transpose(F, (0, 2, 1))
                for t in range(L):
                    e = X[:, t:t + 1] - np.einsum("nkd,kd->nk", m, H)
                    quad += e * e * invS[t]
                    m = m + e[:, :, None] * gains[t][None, :, :]
                    m = np.einsum("nkd,kde->nke", m, Ft)
                # m is z_{L+1|L}; forecast h: H F^(h-1) z_{L+1|L}
                Fpow = np.empty((Kg, self.M, d, d))
                for j in range(Kg):
                    P_ = np.eye(d)
                    for h in range(self.M):
                        Fpow[j, h] = P_
                        P_ = F[j] @ P_
                HF = np.einsum("kd,khde->khe", H, Fpow)                   # (Kg,M,d)
                means[:, g["idx"], :] = np.einsum("nkd,khd->nkh", m, HF)
            ll[:, g["idx"]] = -0.5 * (quad + g["sumlogS"][None, :] + L * LOG2PI)
        Vs = np.stack([p["V"] for p in self.pre])
        return ll, means, Vs

    def predict(self, X):
        ll, means, Vs = self.filter(X)
        logits = ll + self.log_pi[None, :]
        w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        mean = np.einsum("nk,nkh->nh", w, means)
        var = w @ Vs + np.einsum("nk,nkh->nh", w, (means - mean[:, None, :]) ** 2)
        return mean, var, w, ll, means


# ------------------------------------------------------------------------------------------------
# Continuous-time state-space approximations for non-Markov kernels
# ------------------------------------------------------------------------------------------------
def _ct_to_ssm(name, Fc, Lc, qc, Hc, normalise=True):
    """Discretise a stationary continuous-time LTI SDE at unit step: A = expm(F),
    Pinf from F P + P F' + L q L' = 0, Q = Pinf - A Pinf A'."""
    Pinf = solve_continuous_lyapunov(Fc, -qc * np.outer(Lc, Lc))
    Pinf = 0.5 * (Pinf + Pinf.T)
    var = (Hc @ Pinf @ Hc.T).item()
    if normalise:
        Pinf = Pinf / var
    A = expm(Fc)
    Q = Pinf - A @ Pinf @ A.T
    Q = 0.5 * (Q + Q.T)
    ev, U = np.linalg.eigh(Q)                     # clip round-off negative eigenvalues (|ev| ~ 1e-16)
    Q = (U * np.maximum(ev, 0.0)) @ U.T
    return SSM(name, A, Q, Hc, Pinf), var


def matern_ssm(nu_half_int, ell):
    """Matern nu = p + 1/2 (p = nu_half_int) with unit variance and length-scale ell."""
    p = nu_half_int
    nu = p + 0.5
    lam = np.sqrt(2 * nu) / ell
    d = p + 1
    # (s + lam)^d = sum binom(d,j) lam^(d-j) s^j
    from math import comb
    coeffs = np.array([comb(d, j) * lam ** (d - j) for j in range(d)])
    Fc = np.zeros((d, d))
    Fc[:-1, 1:] = np.eye(d - 1)
    Fc[-1, :] = -coeffs
    Lc = np.zeros(d)
    Lc[-1] = 1.0
    Hc = np.zeros((1, d))
    Hc[0, 0] = 1.0
    ssm, _ = _ct_to_ssm(f"matern{2*p+1}/2", Fc, Lc, 1.0, Hc, normalise=True)
    return ssm


def taylor_rbf_ssm(N, ell, normalise=True):
    """Hartikainen & Sarkka (2010) style: 1/S(w) ~ Taylor polynomial of exp(ell^2 w^2/2) of order N,
    spectral factorisation into a stable all-pole model of order N (companion form)."""
    # P_N(w^2) = sum_n (ell^2/2)^n w^(2n) / n!  ; with s = i w, w^2 = -s^2.
    cN = (ell ** 2 / 2) ** N / factorial(N)
    poly_s = np.zeros(2 * N + 1)          # coefficients in s, highest degree first
    for n in range(N + 1):
        c = (ell ** 2 / 2) ** n / factorial(n) * (-1) ** n
        poly_s[2 * N - 2 * n] = c
    roots = np.roots(poly_s / cN)
    stable = roots[roots.real < 0]
    assert len(stable) == N, (N, roots)
    a = np.real(np.poly(stable))          # monic a(s) = s^N + a_{N-1} s^{N-1} + ... + a_0
    Fc = np.zeros((N, N))
    Fc[:-1, 1:] = np.eye(N - 1)
    Fc[-1, :] = -a[::-1][:N]
    Lc = np.zeros(N)
    Lc[-1] = 1.0
    Hc = np.zeros((1, N))
    Hc[0, 0] = 1.0
    qc = np.sqrt(2 * np.pi) * ell / cN    # S_N(w) = sqrt(2 pi) ell / P_N(w^2) = qc / |a(i w)|^2
    ssm, var = _ct_to_ssm(f"taylorRBF{N}", Fc, Lc, qc, Hc, normalise=normalise)
    return ssm, var


def quasi_periodic_ssm(env: SSM, omega=OMEGA, name="qp"):
    """Kernel cos(omega tau) * k_env(tau): Kronecker product of a rotation with the envelope model."""
    c, s = np.cos(omega), np.sin(omega)
    Rm = np.array([[c, s], [-s, c]])
    A = np.kron(Rm, env.F)
    Pinf = np.kron(np.eye(2), env.P0)
    Q = np.kron(np.eye(2), env.Q)
    H = np.kron(np.array([[1.0, 0.0]]), env.H)
    return SSM(name, A, Q, H, Pinf)


def ssm_kernel(ssm: SSM, T):
    """Stationary latent covariance k(tau), tau = 0..T-1 (requires P0 = stationary covariance)."""
    out = np.empty(T)
    v = ssm.P0 @ ssm.H.T
    for t in range(T):
        out[t] = (ssm.H @ v).item()
        v = ssm.F @ v
    return out


def gauss_kl(C0, C1):
    """KL(N(0,C0) || N(0,C1))."""
    n = C0.shape[0]
    L1 = np.linalg.cholesky(C1)
    Z = np.linalg.solve(L1, np.linalg.cholesky(C0))
    tr = np.sum(Z ** 2)
    ld1 = 2 * np.log(np.diag(L1)).sum()
    ld0 = 2 * np.log(np.diag(np.linalg.cholesky(C0))).sum()
    return 0.5 * (tr - n + ld1 - ld0)
