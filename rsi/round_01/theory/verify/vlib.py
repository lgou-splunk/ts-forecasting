"""Independent verification library (written from scratch by the verifier; does NOT import p1_lib).

Finite Gaussian-mechanism mixture: Z ~ Cat(pi); X | Z=k ~ N(mu_k, C_k); E[Y | X, Z=k] = A_k X + b_k; Cov = S_k.
a_k(x) = pi_k p_k(x), p = sum a_k, w = a/p, g_kj(x) = ||(A_k - A_j) x + (b_k - b_j)||^2.
T_kj = E[w_k w_j g_kj]; ID = (1/M) sum_{k<j} T_kj; R_Bayes = R_oracle + ID.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import solve_triangular

LOG2PI = np.log(2 * np.pi)


class Mix:
    def __init__(self, pi, mu, C, A, b, S):
        self.pi = np.asarray(pi, float)
        self.mu = np.asarray(mu, float)
        self.C = np.asarray(C, float)
        self.A = np.asarray(A, float)
        self.b = np.asarray(b, float)
        self.S = np.asarray(S, float)
        self.K, self.L = self.mu.shape
        self.M = self.A.shape[1]
        self.Lc = np.array([np.linalg.cholesky(c) for c in self.C])
        self.ld = np.array([2 * np.sum(np.log(np.diag(l))) for l in self.Lc])
        self.P = np.array([np.linalg.inv(c) for c in self.C])
        self.P = 0.5 * (self.P + np.transpose(self.P, (0, 2, 1)))
        self.R_oracle = float(np.sum(self.pi * np.trace(self.S, axis1=1, axis2=2)) / self.M)

    @classmethod
    def from_joint(cls, pi, mean, cov, L):
        mu, C, A, b, S = [], [], [], [], []
        for m_, c_ in zip(mean, cov):
            Cx, Bx, Vy = c_[:L, :L], c_[L:, :L], c_[L:, L:]
            Ak = np.linalg.solve(Cx, Bx.T).T
            Sk = Vy - Ak @ Bx.T
            mu.append(m_[:L]); C.append(Cx); A.append(Ak); b.append(m_[L:] - Ak @ m_[:L]); S.append(0.5 * (Sk + Sk.T))
        return cls(pi, np.array(mu), np.array(C), np.array(A), np.array(b), np.array(S))

    def log_a(self, X):
        out = np.empty((len(X), self.K))
        for k in range(self.K):
            z = solve_triangular(self.Lc[k], (X - self.mu[k]).T, lower=True)
            out[:, k] = np.log(self.pi[k]) - 0.5 * self.L * LOG2PI - 0.5 * self.ld[k] - 0.5 * np.sum(z * z, axis=0)
        return out

    def h(self, X):
        return np.einsum("kml,nl->nkm", self.A, X) + self.b[None]

    def sample_comp(self, k, n, rng):
        return self.mu[k] + rng.standard_normal((n, self.L)) @ self.Lc[k].T


# ------------------------------------------------------------------ Gaussian integrals (own derivation)
def gint(P, eta, c, dA=None, db=None):
    """int exp(-x'Px/2 + eta'x + c) [ ||dA x + db||^2 ] dx  -> (log mass, moment) ; None if P not PD."""
    P = 0.5 * (P + P.T)
    try:
        Lp = np.linalg.cholesky(P)
    except np.linalg.LinAlgError:
        return None
    L = len(eta)
    mean = np.linalg.solve(P, eta)
    logdet = 2 * np.sum(np.log(np.diag(Lp)))
    logm = c + 0.5 * eta @ mean + 0.5 * L * LOG2PI - 0.5 * logdet
    if dA is None:
        return logm, 1.0
    Sig = np.linalg.inv(P)
    r = dA @ mean + db
    mom = float(np.trace(dA @ Sig @ dA.T) + r @ r)
    return logm, mom


def comp_exponent(mix, k):
    """log p_k(x) = -x'P_k x/2 + eta_k'x + c_k."""
    eta = mix.P[k] @ mix.mu[k]
    c = -0.5 * mix.L * LOG2PI - 0.5 * mix.ld[k] - 0.5 * mix.mu[k] @ eta
    return mix.P[k], eta, c


def bhattacharyya_textbook(mix, k, j):
    Cb = 0.5 * (mix.C[k] + mix.C[j])
    d = mix.mu[k] - mix.mu[j]
    DB = d @ np.linalg.solve(Cb, d) / 8 + 0.5 * (np.linalg.slogdet(Cb)[1] - 0.5 * (mix.ld[k] + mix.ld[j]))
    return np.exp(-DB)


def pair_terms(mix, k, j):
    """Own closed forms: BC (textbook), I = int sqrt(p_k p_j) g, G = E_p g."""
    Pk, ek, ck = comp_exponent(mix, k)
    Pj, ej, cj = comp_exponent(mix, j)
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    lm, mom = gint(0.5 * (Pk + Pj), 0.5 * (ek + ej), 0.5 * (ck + cj), dA, db)
    BC_alg = np.exp(lm)
    BC_tb = bhattacharyya_textbook(mix, k, j)
    I = BC_tb * mom
    G = 0.0
    for l in range(mix.K):
        r = dA @ mix.mu[l] + db
        G += mix.pi[l] * (np.trace(dA @ mix.C[l] @ dA.T) + r @ r)
    return dict(BC=BC_tb, BC_alg=BC_alg, I=I, G=G)


def seed_bounds(mix):
    up = lo = 0.0
    per = {}
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            t = pair_terms(mix, k, j)
            u = 0.5 * np.sqrt(mix.pi[k] * mix.pi[j]) * t["I"]
            l_ = mix.pi[k] * mix.pi[j] * t["I"] ** 2 / t["G"] if t["G"] > 0 else 0.0
            up += u; lo += l_
            per[(k, j)] = (l_, u, t)
    return lo / mix.M, up / mix.M, per          # on the ID scale


def chernoff_pair(mix, k, j, alpha):
    """c_alpha pi_k^alpha pi_j^(1-alpha) int p_k^alpha p_j^(1-alpha) g  (own implementation)."""
    Pk, ek, ck = comp_exponent(mix, k)
    Pj, ej, cj = comp_exponent(mix, j)
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    r = gint(alpha * Pk + (1 - alpha) * Pj, alpha * ek + (1 - alpha) * ej, alpha * ck + (1 - alpha) * cj, dA, db)
    if r is None:
        return np.inf
    lm, mom = r
    calpha = alpha ** alpha * (1 - alpha) ** (1 - alpha)
    return calpha * mix.pi[k] ** alpha * mix.pi[j] ** (1 - alpha) * np.exp(lm) * mom


def chernoff_bound(mix, grid=np.linspace(0.005, 0.995, 199)):
    tot = 0.0
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            tot += min(chernoff_pair(mix, k, j, a) for a in grid)
    return tot / mix.M


def defensive_is_pair(mix, k, j, n, rng, alphas=(0.25, 0.5, 0.75), chunk=50_000):
    """Own estimator of T_kj = int a_k a_j g / p: proposal r = equal mixture of the normalised Chernoff geometric
    means N(mu_alpha, Sig_alpha), alpha in `alphas` (each with bounded IS weight).  Returns (T, SE)."""
    Pk, ek, ck = comp_exponent(mix, k)
    Pj, ej, cj = comp_exponent(mix, j)
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    props = []
    for a in alphas:
        P = a * Pk + (1 - a) * Pj
        Sig = np.linalg.inv(0.5 * (P + P.T))
        Sig = 0.5 * (Sig + Sig.T)
        mean = Sig @ (a * ek + (1 - a) * ej)
        Ls = np.linalg.cholesky(Sig)
        props.append((mean, Ls, np.linalg.inv(Ls), 2 * np.sum(np.log(np.diag(Ls)))))
    na = len(alphas)
    s1 = s2 = 0.0
    done = 0
    while done < n:
        m_ = min(chunk, n - done)
        comp = rng.integers(0, na, size=m_)
        X = np.empty((m_, mix.L))
        for i, (mean, Ls, _, _) in enumerate(props):
            r_ = np.flatnonzero(comp == i)
            X[r_] = mean + rng.standard_normal((len(r_), mix.L)) @ Ls.T
        logr = np.empty((m_, na))
        for i, (mean, Ls, Li, ld) in enumerate(props):
            z = (X - mean) @ Li.T
            logr[:, i] = -np.log(na) - 0.5 * mix.L * LOG2PI - 0.5 * ld - 0.5 * np.sum(z * z, axis=1)
        lr = logsumexp(logr, axis=1)
        la = mix.log_a(X)
        lp = logsumexp(la, axis=1)
        g = np.sum((X @ dA.T + db) ** 2, axis=1)
        v = np.exp(la[:, k] + la[:, j] - lp - lr) * g
        s1 += v.sum(); s2 += (v * v).sum()
        done += m_
    mean_ = s1 / n
    var = max(s2 / n - mean_ ** 2, 0.0)
    return mean_, np.sqrt(var / (n - 1))


def stratified_mc(mix, n_per, rng, chunk=200_000):
    """Stratified (by mechanism) MC of ID and per-pair T_kj (both E_p[w_k w_j g] and RB form pi_k E_{p_k}[w_j g]).
    Returns dict with ID, ID_se, T (K,K), T_se, TRB (K,K) (average of the two RB forms), TRB_se."""
    K, M = mix.K, mix.M
    V_mean = np.zeros(K); V_var = np.zeros(K)
    T_sum = np.zeros((K, K, K)); T_sq = np.zeros((K, K, K))           # [l, k, j] stratum l
    RB_sum = np.zeros((K, K)); RB_sq = np.zeros((K, K))               # [k, j] from stratum k: w_j g
    for l in range(K):
        s1 = s2 = 0.0
        done = 0
        while done < n_per:
            m_ = min(chunk, n_per - done)
            X = mix.sample_comp(l, m_, rng)
            la = mix.log_a(X)
            w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
            H = mix.h(X)
            m = np.einsum("nk,nkm->nm", w, H)
            V = np.einsum("nk,nk->n", w, np.sum((H - m[:, None, :]) ** 2, axis=2)) / M
            s1 += V.sum(); s2 += (V * V).sum()
            for k in range(K):
                for j in range(k + 1, K):
                    g = np.sum((H[:, k] - H[:, j]) ** 2, axis=1)
                    t = w[:, k] * w[:, j] * g
                    T_sum[l, k, j] += t.sum(); T_sq[l, k, j] += (t * t).sum()
                    if l == k:
                        u = w[:, j] * g
                        RB_sum[k, j] += u.sum(); RB_sq[k, j] += (u * u).sum()
                    if l == j:
                        u = w[:, k] * g
                        RB_sum[j, k] += u.sum(); RB_sq[j, k] += (u * u).sum()
            done += m_
        V_mean[l] = s1 / n_per
        V_var[l] = (s2 / n_per - V_mean[l] ** 2) / (n_per - 1)
    ID = float(np.sum(mix.pi * V_mean))
    ID_se = float(np.sqrt(np.sum(mix.pi ** 2 * V_var)))
    Tm = T_sum / n_per
    Tv = (T_sq / n_per - Tm ** 2) / (n_per - 1)
    T = np.einsum("l,lkj->kj", mix.pi, Tm) / M
    T_se = np.sqrt(np.einsum("l,lkj->kj", mix.pi ** 2, Tv)) / M
    RBm = RB_sum / n_per
    RBv = (RB_sq / n_per - RBm ** 2) / (n_per - 1)
    TRB = np.zeros((K, K)); TRB_se = np.zeros((K, K))
    for k in range(K):
        for j in range(k + 1, K):
            e1, v1 = mix.pi[k] * RBm[k, j], mix.pi[k] ** 2 * RBv[k, j]
            e2, v2 = mix.pi[j] * RBm[j, k], mix.pi[j] ** 2 * RBv[j, k]
            TRB[k, j] = 0.5 * (e1 + e2) / M
            TRB_se[k, j] = 0.5 * np.sqrt(v1 + v2) / M      # conservative-ish (ignores the covariance sign)
    return dict(ID=ID, ID_se=ID_se, T=T, T_se=T_se, TRB=TRB, TRB_se=TRB_se, V_mean=V_mean, V_se=np.sqrt(V_var))
