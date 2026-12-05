"""Library for Proposition P1 (closed-form Bayes-risk sandwich) and its tightenings.

Model: Z ~ Cat(pi); given Z=k, (X, Y) in R^L x R^M is jointly Gaussian; X | Z=k ~ N(mu_k, C_k), C_k SPD;
h_k(x) = E[Y | X=x, Z=k] = A_k x + b_k, S_k = Cov(Y | X, Z=k).  w_k(x) = P(Z=k | X=x), m = sum_k w_k h_k.
All risks are per forecast step (divided by M).

Everything closed form is computed with a small "Gaussian-exponent algebra": a function
    f(x) = exp(-0.5 x'Px + eta'x + c)
is stored as (P, eta, c).  Products of powers of Gaussian densities are sums of such triples, and
    int f(x) ||dA x + db||^2 dx
is closed form whenever P is positive definite (see gexp_integral).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

LOG2PI = np.log(2 * np.pi)


# ----------------------------------------------------------------------------------------------
# Mixture container
# ----------------------------------------------------------------------------------------------
class Mixture:
    """Finite Gaussian-mechanism mixture.  Arrays: pi (K,), mu (K,L), C (K,L,L), A (K,M,L), b (K,M), S (K,M,M)."""

    def __init__(self, pi, mu, C, A, b, S, names=None):
        self.pi = np.asarray(pi, float)
        self.mu = np.asarray(mu, float)
        self.C = np.asarray(C, float)
        self.A = np.asarray(A, float)
        self.b = np.asarray(b, float)
        self.S = np.asarray(S, float)
        self.K, self.L = self.mu.shape
        self.M = self.A.shape[1]
        self.names = names if names is not None else [f"c{k}" for k in range(self.K)]
        assert np.all(self.pi > 0) and abs(self.pi.sum() - 1) < 1e-12
        self.P = np.empty_like(self.C)
        self.logdetC = np.empty(self.K)
        self.chol = np.empty_like(self.C)
        for k in range(self.K):
            cf = cho_factor(self.C[k], lower=True)
            self.P[k] = cho_solve(cf, np.eye(self.L))
            self.P[k] = 0.5 * (self.P[k] + self.P[k].T)
            self.logdetC[k] = 2 * np.log(np.diag(cf[0])).sum()
            self.chol[k] = np.linalg.cholesky(self.C[k])
        # Gaussian-exponent representation of log p_k(x)
        self.eta = np.einsum("kij,kj->ki", self.P, self.mu)
        self.c = (-0.5 * self.L * LOG2PI - 0.5 * self.logdetC
                  - 0.5 * np.einsum("ki,ki->k", self.mu, self.eta))
        self.R_oracle = float(np.sum(self.pi * np.trace(self.S, axis1=1, axis2=2)) / self.M)

    # -- construction from joint (history, future) Gaussians ----------------------------------
    @classmethod
    def from_joint(cls, pi, mean_joint, cov_joint, L, names=None):
        mean_joint = np.asarray(mean_joint, float)
        cov_joint = np.asarray(cov_joint, float)
        K, D = mean_joint.shape
        M = D - L
        mu, C, A, b, S = [], [], [], [], []
        for k in range(K):
            Ck = cov_joint[k][:L, :L]
            Bk = cov_joint[k][L:, :L]
            Vk = cov_joint[k][L:, L:]
            cf = cho_factor(Ck, lower=True)
            Ak = cho_solve(cf, Bk.T).T
            Sk = Vk - Ak @ Bk.T
            Sk = 0.5 * (Sk + Sk.T)
            mu.append(mean_joint[k][:L])
            C.append(Ck)
            A.append(Ak)
            b.append(mean_joint[k][L:] - Ak @ mean_joint[k][:L])
            S.append(Sk)
        out = cls(pi, np.array(mu), np.array(C), np.array(A), np.array(b), np.array(S), names)
        out.mean_joint, out.cov_joint = mean_joint, cov_joint
        return out

    # -- pointwise quantities --------------------------------------------------------------
    def log_a(self, X):
        """log(pi_k p_k(x)), shape (n,K)."""
        out = np.empty((len(X), self.K))
        for k in range(self.K):
            d = X - self.mu[k]
            z = np.linalg.solve(self.chol[k], d.T)          # L^{-1} d
            out[:, k] = (np.log(self.pi[k]) - 0.5 * self.L * LOG2PI - 0.5 * self.logdetC[k]
                         - 0.5 * np.sum(z * z, axis=0))
        return out

    def posterior(self, X):
        la = self.log_a(X)
        return np.exp(la - logsumexp(la, axis=1, keepdims=True))

    def experts(self, X):
        return np.einsum("kml,nl->nkm", self.A, X) + self.b[None]

    def sample_x(self, n, rng):
        ids = rng.choice(self.K, size=n, p=self.pi)
        X = np.empty((n, self.L))
        for k in range(self.K):
            r = np.flatnonzero(ids == k)
            X[r] = self.mu[k] + rng.standard_normal((len(r), self.L)) @ self.chol[k].T
        return X, ids

    # -- best affine predictor of the mixture -------------------------------------------
    def R_lin(self):
        mx = self.pi @ self.mu
        Exx = np.einsum("k,kij->ij", self.pi, self.C + np.einsum("ki,kj->kij", self.mu, self.mu))
        Cxx = Exx - np.outer(mx, mx)
        # E[Y X'] = sum_k pi_k E[(A_k X + b_k + eps) X'] = sum_k pi_k (A_k E_k[XX'] + b_k mu_k')
        Exk = self.C + np.einsum("ki,kj->kij", self.mu, self.mu)
        Eyx = np.einsum("k,kml,kli->mi", self.pi, self.A, Exk) + np.einsum("k,km,ki->mi", self.pi, self.b, self.mu)
        my = np.einsum("k,kml,kl->m", self.pi, self.A, self.mu) + self.pi @ self.b
        Cyx = Eyx - np.outer(my, mx)
        # E[YY'] = sum_k pi_k (S_k + E_k[h h'])
        Ehh = np.zeros((self.M, self.M))
        for k in range(self.K):
            mk = self.A[k] @ self.mu[k] + self.b[k]
            Ehh += self.pi[k] * (self.S[k] + self.A[k] @ self.C[k] @ self.A[k].T + np.outer(mk, mk))
        Cyy = Ehh - np.outer(my, my)
        resid = Cyy - Cyx @ np.linalg.solve(Cxx, Cyx.T)
        return float(np.trace(resid) / self.M), float(np.trace(Cyy) / self.M)


# ----------------------------------------------------------------------------------------------
# Gaussian-exponent integrals
# ----------------------------------------------------------------------------------------------
def gexp_integral(P, eta, c, dA, db, want_grad=False):
    """For f(x) = exp(-0.5 x'Px + eta'x + c) and g(x) = ||dA x + db||^2 return a dict with
         log_mass = log int f dx,   log_I = log int f g dx,   mean, cov, moment = E_{N(mean,cov)} g
    or None if P is not positive definite.  With want_grad, also d log_I / dP (symmetric) and d log_I / d eta."""
    try:
        cf = cho_factor(P, lower=True, check_finite=True)
    except (LinAlgError, ValueError):
        return None
    if np.any(np.diag(cf[0]) <= 0):
        return None
    L = len(eta)
    Sig = cho_solve(cf, np.eye(L))
    Sig = 0.5 * (Sig + Sig.T)
    mu = Sig @ eta
    logdetP = 2 * np.log(np.diag(cf[0])).sum()
    log_mass = c + 0.5 * eta @ mu + 0.5 * L * LOG2PI - 0.5 * logdetP
    r0 = dA @ mu + db
    mom = float(np.trace(dA @ Sig @ dA.T) + r0 @ r0)
    out = dict(log_mass=float(log_mass), mean=mu, cov=Sig, moment=mom,
               log_I=float(log_mass + np.log(mom)) if mom > 0 else -np.inf)
    if want_grad:
        H = dA.T @ dA
        r = H @ mu + dA.T @ db                         # (H mu + u)
        gP = -0.5 * (Sig + np.outer(mu, mu))
        geta = mu.copy()
        if mom > 0:
            SHS = Sig @ H @ Sig
            Sr = Sig @ r
            gP = gP + (-SHS - (np.outer(Sr, mu) + np.outer(mu, Sr))) / mom
            geta = geta + 2 * Sr / mom
        out["gP"] = 0.5 * (gP + gP.T)
        out["geta"] = geta
    return out


def quad_moment(dA, db, mean, cov):
    r = dA @ mean + db
    return float(np.trace(dA @ cov @ dA.T) + r @ r)


# ----------------------------------------------------------------------------------------------
# P1 seed sandwich and closed forms (BC, Sigma_kj, mu_kj, I_kj, G_kj)
# ----------------------------------------------------------------------------------------------
def pair_closed_forms(mix, k, j):
    """Closed forms for the pair (k,j): BC (direct exponent algebra and textbook formula), Sigma_kj, mu_kj, I, G."""
    Pb = 0.5 * (mix.P[k] + mix.P[j])
    etab = 0.5 * (mix.eta[k] + mix.eta[j])
    cb = 0.5 * (mix.c[k] + mix.c[j])
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    gi = gexp_integral(Pb, etab, cb, dA, db)
    BC = np.exp(gi["log_mass"])
    # textbook Bhattacharyya distance (independent formula, used as a cross-check)
    Cbar = 0.5 * (mix.C[k] + mix.C[j])
    dmu = mix.mu[k] - mix.mu[j]
    DB = dmu @ np.linalg.solve(Cbar, dmu) / 8 + 0.5 * (np.linalg.slogdet(Cbar)[1]
                                                     - 0.5 * (mix.logdetC[k] + mix.logdetC[j]))
    I = BC * gi["moment"]
    G = sum(mix.pi[l] * quad_moment(dA, db, mix.mu[l], mix.C[l]) for l in range(mix.K))
    return dict(BC=float(BC), BC_textbook=float(np.exp(-DB)), Sigma=gi["cov"], mu=gi["mean"],
                I=float(I), G=float(G), dA=dA, db=db)


def seed_sandwich(mix):
    """Return R_oracle, lower (Cauchy-Schwarz, h=1), upper (Bhattacharyya), and per-pair dict."""
    lo = up = 0.0
    pairs = {}
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            cf = pair_closed_forms(mix, k, j)
            u = 0.5 * np.sqrt(mix.pi[k] * mix.pi[j]) * cf["I"] / mix.M
            l = mix.pi[k] * mix.pi[j] * cf["I"] ** 2 / cf["G"] / mix.M if cf["G"] > 0 else 0.0
            up += u
            lo += l
            pairs[(k, j)] = dict(BC=cf["BC"], I=cf["I"], G=cf["G"], upper=float(u), lower=float(l))
    return mix.R_oracle, mix.R_oracle + lo, mix.R_oracle + up, pairs


# ----------------------------------------------------------------------------------------------
# Tightened upper bounds
# ----------------------------------------------------------------------------------------------
def chernoff_pair_log(mix, k, j, alpha):
    """log of c_alpha * pi_k^alpha pi_j^(1-alpha) * int p_k^alpha p_j^(1-alpha) g_kj  (pairwise term, times M)."""
    P = alpha * mix.P[k] + (1 - alpha) * mix.P[j]
    eta = alpha * mix.eta[k] + (1 - alpha) * mix.eta[j]
    c = alpha * mix.c[k] + (1 - alpha) * mix.c[j]
    gi = gexp_integral(P, eta, c, mix.A[k] - mix.A[j], mix.b[k] - mix.b[j])
    logc = alpha * np.log(alpha) + (1 - alpha) * np.log1p(-alpha)
    return logc + alpha * np.log(mix.pi[k]) + (1 - alpha) * np.log(mix.pi[j]) + gi["log_I"]


def chernoff_upper(mix, grid=None):
    """Per-pair optimised Chernoff-alpha upper bound.  Returns R_oracle + sum of pair terms, and per-pair (alpha, term)."""
    if grid is None:
        grid = np.linspace(0.02, 0.98, 49)
    total = 0.0
    pairs = {}
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            vals = np.array([chernoff_pair_log(mix, k, j, a) for a in grid])
            if not np.isfinite(vals).any():
                pairs[(k, j)] = dict(alpha=0.5, term=0.0)
                continue
            i0 = int(np.nanargmin(vals))
            lo_a, hi_a = grid[max(i0 - 1, 0)], grid[min(i0 + 1, len(grid) - 1)]
            if i0 == 0:
                lo_a = 1e-6
            if i0 == len(grid) - 1:
                hi_a = 1 - 1e-6
            res = minimize_scalar(lambda a: chernoff_pair_log(mix, k, j, a), bounds=(lo_a, hi_a),
                                  method="bounded", options=dict(xatol=1e-7))
            best_a, best_v = (res.x, res.fun) if res.fun < vals[i0] else (grid[i0], vals[i0])
            term = np.exp(best_v) / mix.M
            total += term
            pairs[(k, j)] = dict(alpha=float(best_a), term=float(term),
                                 term_half=float(np.exp(chernoff_pair_log(mix, k, j, 0.5)) / mix.M))
    return mix.R_oracle + total, pairs


def genchernoff_pair_log(mix, k, j, theta, want_grad=False, logtheta=None):
    """Generalised (multi-component) Chernoff bound for the pair (k,j):
        a_k a_j / p <= prod_l theta_l^theta_l * a_k^(1-theta_k) a_j^(1-theta_j) prod_{l!=k,j} a_l^(-theta_l)
    for theta in the simplex (weighted AM-GM on p = sum_l a_l).  Returns log of the integral of the right side times g,
    or +inf if the resulting precision is not PD."""
    e = -np.asarray(theta, float).copy()
    e[k] += 1.0
    e[j] += 1.0
    P = np.einsum("l,lij->ij", e, mix.P)
    eta = e @ mix.eta
    c = e @ mix.c + e @ np.log(mix.pi)
    gi = gexp_integral(P, eta, c, mix.A[k] - mix.A[j], mix.b[k] - mix.b[j], want_grad=want_grad)
    if gi is None or not np.isfinite(gi["log_I"]):
        return (np.inf, None) if want_grad else np.inf
    th = np.asarray(theta, float)
    if logtheta is None:
        with np.errstate(divide="ignore"):
            logtheta = np.log(th)
    pos = th > 0
    ent = float(np.sum(th[pos] * logtheta[pos]))
    val = ent + gi["log_I"]
    if not want_grad:
        return val
    # d/dtheta_l: d ent = log th_l + 1;  de_m/dtheta_l = -delta_lm
    g = np.zeros(mix.K)
    for l in range(mix.K):
        dlogI = -(np.sum(gi["gP"] * mix.P[l]) + gi["geta"] @ mix.eta[l] + mix.c[l] + np.log(mix.pi[l]))
        g[l] = logtheta[l] + 1 + dlogI
    return val, g


def genchernoff_upper(mix, chern_pairs=None, n_starts=3, rng=None):
    """Optimise the generalised Chernoff bound over theta in the simplex (softmax parametrisation), per pair.
    Starts from the optimal two-component Chernoff alpha (theta_k = 1-alpha, theta_j = alpha, others ~0)."""
    if rng is None:
        rng = np.random.default_rng(0)
    if chern_pairs is None:
        _, chern_pairs = chernoff_upper(mix)
    total = 0.0
    pairs = {}
    K = mix.K
    for k in range(K):
        for j in range(k + 1, K):
            a = chern_pairs[(k, j)]["alpha"]
            best = None
            starts = []
            z0 = np.full(K, -12.0)
            z0[k] = np.log(max(1 - a, 1e-9))
            z0[j] = np.log(max(a, 1e-9))
            starts.append(z0)
            for _ in range(n_starts):
                z = z0.copy()
                z[[l for l in range(K) if l not in (k, j)]] = rng.uniform(-6, -1, size=K - 2)
                starts.append(z)

            def f(z):
                logth = z - logsumexp(z)
                th = np.exp(logth)
                v, g = genchernoff_pair_log(mix, k, j, th, want_grad=True, logtheta=logth)
                if not np.isfinite(v):
                    return 1e6, np.zeros_like(z)
                # chain rule through softmax: dth/dz = diag(th) - th th'
                gz = th * (g - th @ g)
                return v, gz

            for z in starts:
                v0, _ = f(z)
                if v0 >= 1e6:
                    continue
                res = minimize(f, z, jac=True, method="L-BFGS-B", options=dict(maxiter=500))
                if best is None or res.fun < best[0]:
                    best = (res.fun, np.exp(res.x - logsumexp(res.x)))
            twocomp = np.log(chern_pairs[(k, j)]["term"] * mix.M) if chern_pairs[(k, j)]["term"] > 0 else -np.inf
            if best is None or best[0] > twocomp:
                best = (twocomp, None)
            term = np.exp(best[0]) / mix.M
            total += term
            pairs[(k, j)] = dict(term=float(term), theta=None if best[1] is None else best[1].tolist())
    return mix.R_oracle + total, pairs


# ----------------------------------------------------------------------------------------------
# Tightened lower bound: Gaussian-weighted Cauchy-Schwarz / L2(pg)-projection
# ----------------------------------------------------------------------------------------------
def _sym_from_vec(v, L, iu):
    S = np.zeros((L, L))
    S[iu] = v
    return S + S.T - np.diag(np.diag(S))


def gcs_value(mix, k, j, Lam, eta_h, want_grad=False):
    """F = 2 log b - log G for the weight h(x) = exp(-0.5 x'Lam x + eta_h'x):
       b = int h sqrt(a_k a_j) g,  G = int h^2 p g  ->  lower bound on E[w_k w_j g] is b^2 / G = exp(F)."""
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    Pb = 0.5 * (mix.P[k] + mix.P[j]) + Lam
    etab = 0.5 * (mix.eta[k] + mix.eta[j]) + eta_h
    cb = 0.5 * (mix.c[k] + mix.c[j]) + 0.5 * np.log(mix.pi[k] * mix.pi[j])
    gb = gexp_integral(Pb, etab, cb, dA, db, want_grad=want_grad)
    if gb is None or not np.isfinite(gb["log_I"]):
        return (-np.inf, None, None) if want_grad else -np.inf
    logJ = np.empty(mix.K)
    gl = []
    for l in range(mix.K):
        gi = gexp_integral(2 * Lam + mix.P[l], 2 * eta_h + mix.eta[l], mix.c[l] + np.log(mix.pi[l]), dA, db,
                           want_grad=want_grad)
        if gi is None:
            return (-np.inf, None, None) if want_grad else -np.inf
        logJ[l] = gi["log_I"]
        gl.append(gi)
    logG = logsumexp(logJ)
    F = 2 * gb["log_I"] - logG
    if not want_grad:
        return F
    wts = np.exp(logJ - logG)
    gLam = 2 * gb["gP"] - sum(wts[l] * 2 * gl[l]["gP"] for l in range(mix.K))
    geta = 2 * gb["geta"] - sum(wts[l] * 2 * gl[l]["geta"] for l in range(mix.K))
    return F, gLam, geta


def gcs_optimize(mix, k, j, family="full", maxiter=400, use_eta=None):
    """Maximise the Gaussian-weighted Cauchy-Schwarz lower bound for pair (k,j).
    family='full': Lam free symmetric (L(L+1)/2 params) [+ eta if means nonzero].
    Returns (best log lower bound, Lam, eta, info).  Starts at Lam=0, eta=0 (the seed bound)."""
    L = mix.L
    iu = np.triu_indices(L)
    nL = len(iu[0])
    if use_eta is None:
        use_eta = bool(np.any(np.abs(mix.mu) > 0) or np.any(np.abs(mix.b) > 0))
    F0 = gcs_value(mix, k, j, np.zeros((L, L)), np.zeros(L))
    offdiag = (iu[0] != iu[1])

    def unpack(t):
        Lam = _sym_from_vec(t[:nL], L, iu)
        eta_h = t[nL:] if use_eta else np.zeros(L)
        return Lam, eta_h

    def f(t):
        Lam, eta_h = unpack(t)
        F, gLam, geta = gcs_value(mix, k, j, Lam, eta_h, want_grad=True)
        if not np.isfinite(F):
            return 1e6, np.zeros_like(t)
        gv = gLam[iu] * np.where(offdiag, 2.0, 1.0)
        g = np.concatenate([gv, geta]) if use_eta else gv
        return -F, -g

    t0 = np.zeros(nL + (L if use_eta else 0))
    res = minimize(f, t0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxfun=4 * maxiter))
    Fbest = -res.fun if res.fun < 1e6 else -np.inf
    if not (Fbest >= F0):
        Fbest, res_x = F0, t0
    else:
        res_x = res.x
    Lam, eta_h = unpack(res_x)
    return Fbest, Lam, eta_h, dict(F0=float(F0), nit=int(res.nit), success=bool(res.success),
                                   message=str(res.message))


def gcs_lower(mix, maxiter=400):
    total = 0.0
    pairs = {}
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            F, Lam, eta_h, info = gcs_optimize(mix, k, j, maxiter=maxiter)
            term = np.exp(F) / mix.M if np.isfinite(F) else 0.0
            total += term
            pairs[(k, j)] = dict(term=float(term), seed_term=float(np.exp(info["F0"]) / mix.M), info=info,
                                 Lam=Lam, eta=eta_h)
    return mix.R_oracle + total, pairs


# ----------------------------------------------------------------------------------------------
# Dictionary (multi-Gaussian) projection lower bound: ||Proj_V sqrt(w_k w_j)||^2 in L2(p g)
# ----------------------------------------------------------------------------------------------
def dict_lower_pair(mix, k, j, weights):
    """weights: list of (Lam, eta).  Returns b' G^+ b with b_r = <h_r, phi>, G_rs = <h_r, h_s> in L2(p g)."""
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    R = len(weights)
    logb = np.empty(R)
    for r, (Lam, eh) in enumerate(weights):
        gb = gexp_integral(0.5 * (mix.P[k] + mix.P[j]) + Lam, 0.5 * (mix.eta[k] + mix.eta[j]) + eh,
                           0.5 * (mix.c[k] + mix.c[j]) + 0.5 * np.log(mix.pi[k] * mix.pi[j]), dA, db)
        if gb is None:
            return -np.inf
        logb[r] = gb["log_I"]
    logG = np.empty((R, R))
    for r in range(R):
        for s in range(r, R):
            vals = []
            for l in range(mix.K):
                gi = gexp_integral(weights[r][0] + weights[s][0] + mix.P[l], weights[r][1] + weights[s][1] + mix.eta[l],
                                   mix.c[l] + np.log(mix.pi[l]), dA, db)
                if gi is None:
                    return -np.inf
                vals.append(gi["log_I"])
            logG[r, s] = logG[s, r] = logsumexp(vals)
    # scale to avoid overflow: h_r -> h_r * exp(-0.5 logG_rr)
    sc = 0.5 * np.diag(logG)
    Gn = np.exp(logG - sc[:, None] - sc[None, :])
    bn = np.exp(logb - sc)
    w, V = np.linalg.eigh(Gn)
    keep = w > 1e-12 * w.max()
    proj = V[:, keep].T @ bn
    return float(np.log(np.sum(proj ** 2 / w[keep])))


# ----------------------------------------------------------------------------------------------
# Monte Carlo / importance-sampling estimators of the identification cost
# ----------------------------------------------------------------------------------------------
def mc_identification(mix, n, rng, chunk=100_000, use_scipy=False):
    """Plain MC: X ~ p (mixture), V(X) = sum_k w_k ||h_k - m||^2.  Returns (mean V/M, SE, per-pair means (K,K))."""
    from scipy.stats import multivariate_normal
    tot = 0.0
    tot2 = 0.0
    pair = np.zeros((mix.K, mix.K))
    done = 0
    while done < n:
        m_ = min(chunk, n - done)
        X, _ = mix.sample_x(m_, rng)
        if use_scipy:
            la = np.stack([np.log(mix.pi[k]) + multivariate_normal(mix.mu[k], mix.C[k]).logpdf(X)
                           for k in range(mix.K)], axis=1)
            if la.ndim == 1:
                la = la[:, None]
        else:
            la = mix.log_a(X)
        w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
        h = mix.experts(X)
        m = np.einsum("nk,nkm->nm", w, h)
        V = np.einsum("nk,nk->n", w, np.sum((h - m[:, None, :]) ** 2, axis=2)) / mix.M
        tot += V.sum()
        tot2 += (V ** 2).sum()
        for k in range(mix.K):
            for j in range(k + 1, mix.K):
                pair[k, j] += np.sum(w[:, k] * w[:, j] * np.sum((h[:, k] - h[:, j]) ** 2, axis=1)) / mix.M
        done += m_
    mean = tot / n
    var = tot2 / n - mean ** 2
    return mean, np.sqrt(max(var, 0) / (n - 1)), pair / n


def is_pair(mix, k, j, n, rng, chunk=100_000):
    """Importance sampling of E[w_k w_j g_kj] = sqrt(pi_k pi_j) BC_kj E_q[sqrt(w_k w_j) g_kj],
    q = N(mu_kj, Sigma_kj) (normalised geometric mean).  The weight sqrt(w_k w_j) is in [0, 1/2].
    Returns (estimate/M, SE/M, also the 2-component quantity int a_k a_j g/(a_k+a_j) / M and its SE)."""
    cf = pair_closed_forms(mix, k, j)
    Lc = np.linalg.cholesky(cf["Sigma"])
    s1 = s2 = t1 = t2 = 0.0
    done = 0
    while done < n:
        m_ = min(chunk, n - done)
        X = cf["mu"] + rng.standard_normal((m_, mix.L)) @ Lc.T
        la = mix.log_a(X)
        lp = logsumexp(la, axis=1)
        g = np.sum((X @ cf["dA"].T + cf["db"]) ** 2, axis=1)
        phi = np.exp(0.5 * (la[:, k] + la[:, j]) - lp)                     # sqrt(w_k w_j)
        two = np.exp(0.5 * (la[:, k] + la[:, j]) - np.logaddexp(la[:, k], la[:, j]))
        v = phi * g
        u = two * g
        s1 += v.sum(); s2 += (v ** 2).sum()
        t1 += u.sum(); t2 += (u ** 2).sum()
        done += m_
    fac = np.sqrt(mix.pi[k] * mix.pi[j]) * cf["BC"] / mix.M
    mv = s1 / n
    sv = np.sqrt(max(s2 / n - mv ** 2, 0) / (n - 1))
    mt = t1 / n
    st = np.sqrt(max(t2 / n - mt ** 2, 0) / (n - 1))
    return fac * mv, fac * sv, fac * mt, fac * st


def is_identification(mix, n_per_pair, rng):
    tot = var = 0.0
    tot2c = var2c = 0.0
    pairs = {}
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            e, s, e2, s2 = is_pair(mix, k, j, n_per_pair, rng)
            tot += e; var += s ** 2
            tot2c += e2; var2c += s2 ** 2
            pairs[(k, j)] = dict(est=e, se=s, two=e2, two_se=s2)
    return tot, np.sqrt(var), tot2c, np.sqrt(var2c), pairs


# ----------------------------------------------------------------------------------------------
# prototype bank as a Mixture
# ----------------------------------------------------------------------------------------------
def prototype_mixture(L=16, M=8):
    import sys
    sys.path.insert(0, "/home/user/ts-forecasting/original")
    from closed_form_pipeline import pattern_bank
    bank = pattern_bank(L, M)
    K = len(bank)
    D = L + M
    cov = np.stack([it["covariance"] for it in bank])
    return Mixture.from_joint(np.full(K, 1 / K), np.zeros((K, D)), cov, L, names=[it["name"] for it in bank]), bank


# ----------------------------------------------------------------------------------------------
# Exponential-majorant LP (refines the pointwise HM<=GM / Chernoff step)
# ----------------------------------------------------------------------------------------------
def _log_f(s, theta0):
    """log f(s), f(s) = e^s (1+e^s)^(-theta0)."""
    return s - theta0 * np.logaddexp(0.0, s)


def majorant_lp(theta0, alphas, logW, s_lim=40.0, delta=0.01, cap=1e8):
    """Solve  min sum_r c_r W_r  over c >= 0 subject to  sum_r c_r e^{alpha_r s} >= f(s) := e^s (1+e^s)^(-theta0)
    for ALL real s (alphas in [0,1], theta0 in (0,1]).  Rigour:
      * on [-s_lim, s_lim] we impose  sum_r c_r e^{alpha_r s_i} >= f(s_{i+1})  on a grid s_i with spacing delta;
        since every e^{alpha_r s} is nondecreasing and f is increasing, this implies the inequality on each cell;
      * s >= s_lim:  f(s) <= e^{(1-theta0)s} and sum_r c_r e^{(alpha_r-(1-theta0))s} is nondecreasing if all
        alpha_r >= 1-theta0 (we impose the constraint at s_lim with only those alphas);
      * s <= -s_lim: f(s) <= e^s and sum_r c_r e^{(alpha_r-1)s} is nonincreasing in s, so it suffices at -s_lim.
    Coefficients are capped from above at `cap` (this only strengthens the constraints, so it is conservative).
    Returns (log of the optimal sum_r c_r W_r, c, info) with an independent re-verification in info."""
    from scipy.optimize import linprog
    alphas = np.asarray(alphas, float)
    logW = np.asarray(logW, float)
    assert np.all(alphas >= 0) and np.all(alphas <= 1)
    lref = float(np.median(logW))
    lw = logW - lref                                     # variables y_r = c_r W_r / W_ref
    s = np.arange(-s_lim, s_lim, delta)
    s_next = s + delta
    logE = alphas[None, :] * s[:, None] - lw[None, :] - lref * 0 - _log_f(s_next, theta0)[:, None]
    E = np.exp(np.minimum(logE, np.log(cap)))
    hi_ok = alphas >= 1 - theta0 - 1e-15
    tp = np.where(hi_ok, np.exp(np.minimum(alphas * s_lim - lw - (1 - theta0) * s_lim, np.log(cap))), 0.0)
    tm = np.exp(np.minimum(-alphas * s_lim - lw + s_lim, np.log(cap)))
    A_ub = -np.vstack([E, tp[None], tm[None]])
    b_ub = -np.ones(len(s) + 2)
    res = linprog(np.ones(len(alphas)), A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * len(alphas), method="highs")
    if not res.success:
        return np.inf, None, dict(success=False, valid=False, message=str(res.message))
    y = np.maximum(res.x, 0.0)
    # inflate slightly to absorb solver feasibility tolerance, then re-verify with exact (uncapped) values
    y = y * (1 + 1e-6)
    c = y * np.exp(-lw)                                   # c_r * W_ref
    s_chk = np.arange(-s_lim, s_lim, delta)
    lhs = np.exp(logsumexp(alphas[None, :] * s_chk[:, None] + np.log(np.maximum(c, 1e-300))[None, :], axis=1))
    ratio = lhs / np.exp(_log_f(s_chk + delta, theta0))
    tail_hi = np.sum(c[hi_ok] * np.exp(alphas[hi_ok] * s_lim)) / np.exp((1 - theta0) * s_lim)
    tail_lo = np.sum(c * np.exp(-alphas * s_lim)) / np.exp(-s_lim)
    valid = bool(ratio.min() >= 1 and tail_hi >= 1 and tail_lo >= 1)
    logbound = float(np.log(y.sum()) + lref)
    return logbound, c * np.exp(-lref), dict(success=True, valid=valid, min_cell_ratio=float(ratio.min()),
                                             tail_hi=float(tail_hi), tail_lo=float(tail_lo),
                                             n_active=int(np.sum(y > 1e-9 * y.sum())))


def hybrid_lp_pair(mix, k, j, theta_others=None, n_alpha=41, delta=0.01):
    """Upper bound on (M times) E[w_k w_j g_kj] via
         a_k a_j / p <= kappa_theta * a_k a_j (a_k+a_j)^(-theta0) prod_{l != k,j} a_l^(-theta_l)   (weighted AM-GM)
         e^s (1+e^s)^(-theta0) <= sum_r c_r e^{alpha_r s}                                          (LP majorant)
    so the bound is kappa_theta * sum_r c_r * int a_k^alpha_r a_j^(2-theta0-alpha_r) prod a_l^(-theta_l) g dx.
    theta_others: array (K,) with zeros at k, j (None -> all zero, i.e. other components dropped)."""
    K = mix.K
    th = np.zeros(K) if theta_others is None else np.asarray(theta_others, float).copy()
    th[k] = th[j] = 0.0
    theta0 = 1.0 - th.sum()
    assert theta0 > 0
    pos = th > 0
    logkappa = theta0 * np.log(theta0) + float(np.sum(th[pos] * np.log(th[pos])))
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    alphas, logW = [], []
    for a in np.linspace(0.0, 1.0, n_alpha):
        e = -th.copy()
        e[k] += a
        e[j] += 2 - theta0 - a
        P = np.einsum("l,lij->ij", e, mix.P)
        eta = e @ mix.eta
        c = e @ mix.c + e @ np.log(mix.pi)
        gi = gexp_integral(P, eta, c, dA, db)
        if gi is None or not np.isfinite(gi["log_I"]):
            continue
        alphas.append(a)
        logW.append(gi["log_I"])
    if len(alphas) == 0:
        return np.inf, dict(valid=False)
    lv, cvec, info = majorant_lp(theta0, alphas, logW, delta=delta)
    info["alphas"] = alphas
    return logkappa + lv, info


def lp_upper(mix, gen_pairs=None, n_alpha=41, delta=0.01):
    """Per pair: min over {theta=0 LP, theta=(others from the generalised-Chernoff optimum) LP}."""
    total = 0.0
    pairs = {}
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            cands = []
            v0, i0 = hybrid_lp_pair(mix, k, j, None, n_alpha, delta)
            if i0.get("valid", False):
                cands.append((v0, "theta=0"))
            if gen_pairs is not None and gen_pairs[(k, j)]["theta"] is not None:
                th = np.array(gen_pairs[(k, j)]["theta"])
                th[k] = th[j] = 0.0
                if th.sum() > 1e-6:
                    v1, i1 = hybrid_lp_pair(mix, k, j, th, n_alpha, delta)
                    if i1.get("valid", False):
                        cands.append((v1, "theta=genchernoff"))
            best = min(cands) if cands else (np.inf, "none")
            term = np.exp(best[0]) / mix.M
            total += term
            pairs[(k, j)] = dict(term=float(term), which=best[1])
    return mix.R_oracle + total, pairs


# ----------------------------------------------------------------------------------------------
# Predictor-based (regression) upper bound: R_Bayes <= R(f) for f(x) = sum_r psi_r(x) (B_r x + d_r),
# psi_r Gaussian functions; the optimal linear coefficients and the risk are closed form.
# ----------------------------------------------------------------------------------------------
def _gauss_fn_moments(P, eta, c):
    """mass Z = int exp(-0.5x'Px+eta'x+c) dx, mean, second moment E[xx'] of the normalised Gaussian (or None)."""
    try:
        cf = cho_factor(P, lower=True)
    except (LinAlgError, ValueError):
        return None
    if np.any(np.diag(cf[0]) <= 0):
        return None
    L = len(eta)
    Sig = cho_solve(cf, np.eye(L))
    mu = Sig @ eta
    logZ = c + 0.5 * eta @ mu + 0.5 * L * LOG2PI - np.log(np.diag(cf[0])).sum() * 2 * 0.5
    return float(logZ), mu, Sig + np.outer(mu, mu)


def regression_upper(mix, feats, ridge=0.0):
    """feats: list of (Lam, eta, c) for psi_r(x) = exp(-0.5 x'Lam x + eta'x + c); include (0,0,0) for affine terms.
    Returns R(f*) (per step) for the best f in span{psi_r(x) * (1, x)} (M outputs), plus diagnostics.
    R(f) = E||Y||^2/M - 2 tr(Theta C)/M + tr(Theta G Theta')/M is minimised in closed form."""
    K, L, M = mix.K, mix.L, mix.M
    R = len(feats)
    d = L + 1
    G = np.zeros((R * d, R * d))
    Cf = np.zeros((R * d, M))
    logscale = np.zeros(R)
    # normalise each feature by its root second moment to control conditioning
    for r in range(R):
        Lr, er, cr = feats[r]
        vals = []
        for l in range(K):
            mom = _gauss_fn_moments(2 * Lr + mix.P[l], 2 * er + mix.eta[l], 2 * cr + mix.c[l] + np.log(mix.pi[l]))
            if mom is None:
                return np.inf, dict(ok=False, bad=r)
            vals.append(mom[0])
        logscale[r] = 0.5 * logsumexp(vals)
    for r in range(R):
        Lr, er, cr = feats[r]
        for s_ in range(r, R):
            Ls, es, cs = feats[s_]
            blk = np.zeros((d, d))
            for l in range(K):
                mom = _gauss_fn_moments(Lr + Ls + mix.P[l], er + es + mix.eta[l],
                                        cr + cs + mix.c[l] + np.log(mix.pi[l]) - logscale[r] - logscale[s_])
                if mom is None:
                    return np.inf, dict(ok=False, bad=(r, s_))
                Z, mu, Exx = np.exp(mom[0]), mom[1], mom[2]
                blk += Z * np.block([[np.ones((1, 1)), mu[None, :]], [mu[:, None], Exx]])
            G[r * d:(r + 1) * d, s_ * d:(s_ + 1) * d] = blk
            G[s_ * d:(s_ + 1) * d, r * d:(r + 1) * d] = blk.T
        cblk = np.zeros((d, M))
        for l in range(K):
            mom = _gauss_fn_moments(Lr + mix.P[l], er + mix.eta[l], cr + mix.c[l] + np.log(mix.pi[l]) - logscale[r])
            if mom is None:
                return np.inf, dict(ok=False, bad=r)
            Z, mu, Exx = np.exp(mom[0]), mom[1], mom[2]
            hmean = mix.A[l] @ mu + mix.b[l]                     # E[(A x + b)]
            cross = Exx @ mix.A[l].T + np.outer(mu, mix.b[l])     # E[x (A x + b)']
            cblk += Z * np.vstack([hmean[None, :], cross])
        Cf[r * d:(r + 1) * d] = cblk
    EY2 = 0.0
    for l in range(K):
        mh = mix.A[l] @ mix.mu[l] + mix.b[l]
        EY2 += mix.pi[l] * (np.trace(mix.S[l]) + np.trace(mix.A[l] @ mix.C[l] @ mix.A[l].T) + mh @ mh)
    w, V = np.linalg.eigh(G + ridge * np.eye(len(G)))
    keep = w > 1e-11 * w.max()
    proj = V[:, keep].T @ Cf
    explained = float(np.sum(proj ** 2 / w[keep][:, None]))
    # explicit coefficients and exact re-evaluation of the risk of that particular predictor
    Theta = (V[:, keep] @ (proj / w[keep][:, None])).T           # (M, R d)
    risk = (EY2 - 2 * np.trace(Theta @ Cf) + np.trace(Theta @ G @ Theta.T)) / M
    return float(risk), dict(ok=True, explained=explained / M, EY2=EY2 / M, cond=float(w.max() / w[keep].min()),
                             n_kept=int(keep.sum()), Theta=Theta, logscale=logscale)


# ----------------------------------------------------------------------------------------------
# Robust incremental dictionary lower bound
# ----------------------------------------------------------------------------------------------
def _pair_ints(mix, k, j, h1, h2=None):
    """log <h1, phi>  (if h2 is None)  or  log <h1, h2>  in L2(p g_kj)."""
    dA = mix.A[k] - mix.A[j]
    db = mix.b[k] - mix.b[j]
    if h2 is None:
        gb = gexp_integral(0.5 * (mix.P[k] + mix.P[j]) + h1[0], 0.5 * (mix.eta[k] + mix.eta[j]) + h1[1],
                           0.5 * (mix.c[k] + mix.c[j]) + 0.5 * np.log(mix.pi[k] * mix.pi[j]), dA, db)
        return None if gb is None else gb["log_I"]
    vals = []
    for l in range(mix.K):
        gi = gexp_integral(h1[0] + h2[0] + mix.P[l], h1[1] + h2[1] + mix.eta[l], mix.c[l] + np.log(mix.pi[l]), dA, db)
        if gi is None:
            return None
        vals.append(gi["log_I"])
    return float(logsumexp(vals))


def dict_lower_pair_safe(mix, k, j, cands, rel_thresh=1e-9, entry_relerr=1e-11):
    """Greedy-in-order dictionary: keep a candidate only if all its integrals are finite.  Then
    c = truncated pseudo-inverse solution, LB = (b'c)^2 / (c'Gc), deflated by a rounding-error allowance
    (each b_r, G_rs assumed accurate to relative `entry_relerr`; amplification computed explicitly).
    Returns (LB, info).  LB is a lower bound on E[w_k w_j g_kj] (not divided by M)."""
    used, logb, logG = [], [], []
    for h in cands:
        lb_ = _pair_ints(mix, k, j, h)
        if lb_ is None or not np.isfinite(lb_):
            continue
        row = []
        ok = True
        for u in used + [h]:
            v = _pair_ints(mix, k, j, h, u)
            if v is None or not np.isfinite(v):
                ok = False
                break
            row.append(v)
        if not ok:
            continue
        used.append(h)
        logb.append(lb_)
        logG.append(row)
    R = len(used)
    if R == 0:
        return 0.0, dict(n_used=0)
    LG = np.full((R, R), -np.inf)
    for r in range(R):
        for s_, v in enumerate(logG[r]):
            LG[r, s_] = LG[s_, r] = v
    sc = 0.5 * np.diag(LG)
    G = np.exp(LG - sc[:, None] - sc[None, :])
    b = np.exp(np.array(logb) - sc)
    w, V = np.linalg.eigh(G)
    keep = w > rel_thresh * w.max()
    c = V[:, keep] @ ((V[:, keep].T @ b) / w[keep])
    num = b @ c
    den = c @ G @ c
    amp_b = np.abs(b) @ np.abs(c) / abs(num)
    amp_G = np.abs(c) @ np.abs(G) @ np.abs(c) / den
    num_lo = abs(num) * (1 - entry_relerr * amp_b)
    den_hi = den * (1 + entry_relerr * amp_G)
    LB = num_lo ** 2 / den_hi if num_lo > 0 else 0.0
    return float(LB), dict(n_used=R, n_kept=int(keep.sum()), amp_b=float(amp_b), amp_G=float(amp_G),
                           raw=float(num ** 2 / den), c=c, used=used, sc=sc)


def dict_candidates(mix, k, j, Lam, eta_h):
    """Dictionary used in this note: the optimised Gaussian weight h*, its modulations by exp(alpha s(x))
    (s = log a_k - log a_j), by tempered component densities p_l^0.1, and two rescalings of h*."""
    Pk, Pj = mix.P[k], mix.P[j]
    ek, ej = mix.eta[k], mix.eta[j]
    cands = [(Lam, eta_h)]
    for a in (-0.25, -0.1, 0.1, 0.25):
        cands.append((Lam + a * (Pk - Pj), eta_h - a * (ek - ej)))
    for l in range(mix.K):
        cands.append((Lam + 0.1 * mix.P[l], eta_h + 0.1 * mix.eta[l]))
    for s_ in (0.5, 1.5):
        cands.append((s_ * Lam, s_ * eta_h))
    return cands


def regression_features(mix, taus=(0.1, 0.3), pair_taus=(0.2,)):
    """Tempered-likelihood features psi = p_k^tau and pair-overlap features psi = (p_k p_j)^(tau/2) (+ constant)."""
    L = mix.L
    feats = [(np.zeros((L, L)), np.zeros(L), 0.0)]
    for k in range(mix.K):
        for t in taus:
            feats.append((t * mix.P[k], t * mix.eta[k], 0.0))
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            for t in pair_taus:
                feats.append((t * 0.5 * (mix.P[k] + mix.P[j]), t * 0.5 * (mix.eta[k] + mix.eta[j]), 0.0))
    return feats


def regression_predict(mix, feats, info, X):
    Theta = info["Theta"]
    ls = info["logscale"]
    d = mix.L + 1
    out = np.zeros((len(X), mix.M))
    for r, (Lr, er, cr) in enumerate(feats):
        psi = np.exp(-0.5 * np.einsum("ni,ij,nj->n", X, Lr, X) + X @ er + cr - ls[r])
        out += (np.column_stack([np.ones(len(X)), X]) * psi[:, None]) @ Theta[:, r * d:(r + 1) * d].T
    return out
