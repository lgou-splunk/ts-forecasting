"""Mechanism banks and the location-scale-equivariant (right-Haar) Bayes forecaster.

Model per window (T = L + M points): W = c*1 + s*Z, Z | k ~ N(0, Sigma_k), prior pi_k on k and the
right-Haar generalized prior dc ds / s on (c, s). With P = C^{-1} (C = history block),
a = P 1, den = 1'P 1, Pt = P - a a'/den, Q = x'Pt x, A = B P, S = V - A B', d = 1_M - A 1_L:

  p(x | k) = Gamma((L-1)/2)/2 * pi^{-(L-1)/2} |C|^{-1/2} den^{-1/2} Q^{-(L-1)/2}     (Lebesgue, improper-prior marginal)
  y | x, k ~ multivariate t_nu(mu_k, (Q/nu) Omega_k), nu = L-1,
             mu_k = A x + chat d, chat = a'x/den, Omega_k = S + d d'/den.

Invariant (shape) log-likelihood: the density of the maximal invariant u = (x - xbar 1)/||x - xbar 1||
w.r.t. the normalized uniform measure on the unit sphere of 1-perp is
  log p_U(u | k) = -0.5 log|C| - 0.5 log(den/L) - (L-1)/2 log(Q(u)),
equal to 0 for white noise. It is invariant under x -> a + b x (b != 0).
"""
import numpy as np
from scipy.special import gammaln, logsumexp, stdtr

from rd_common import L, M

T = L + M


# --------------------------------------------------------------------------------------------
# Covariance constructors on the T-point window. Index t = 1..T (origin is irrelevant under the
# flat level prior for the non-stationary ones: adding a 11' + 1v' + v1' changes nothing).
# --------------------------------------------------------------------------------------------
def _lag():
    t = np.arange(1, T + 1, dtype=float)
    return t, t[:, None] - t[None, :]


def k_white():
    return np.eye(T)


def k_ar(phi):
    _, lag = _lag()
    return np.sign(phi) ** np.abs(lag).astype(int) * np.abs(phi) ** np.abs(lag)


def k_rw():
    t, _ = _lag()
    return np.minimum(t[:, None], t[None, :])


def k_irw():
    G = np.tril(np.ones((T, T)))
    G2 = G @ G
    return G2 @ G2.T


def k_slope():
    t, _ = _lag()
    return np.outer(t, t)


def k_matern(nu, ell):
    _, lag = _lag()
    r = np.abs(lag) / ell
    if nu == 1.5:
        return (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
    if nu == 2.5:
        return (1 + np.sqrt(5) * r + 5 * r**2 / 3) * np.exp(-np.sqrt(5) * r)
    raise ValueError(nu)


def k_rbf(ell):
    _, lag = _lag()
    return np.exp(-lag**2 / (2 * ell**2))


def k_cos(period):
    _, lag = _lag()
    return np.cos(2 * np.pi * lag / period)


def k_expsinsq(period, ell):
    _, lag = _lag()
    return np.exp(-2 * np.sin(np.pi * lag / period) ** 2 / ell**2)


def prototype_covariances(noise=0.1):
    """Exactly the prototype bank (closed_form_pipeline.pattern_bank), as (names, covs)."""
    import sys
    sys.path.insert(0, "/home/user/ts-forecasting/original")
    from closed_form_pipeline import pattern_bank
    bank = pattern_bank(L, M, noise)
    return [b["name"] for b in bank], np.stack([b["covariance"] for b in bank])


def library_covariances():
    """Candidate library for bank expansion (fixed a priori; see report for rationale).

    Returns list of (name, family, covariance). The prototype 7 come first.
    """
    out = []
    pn, pc = prototype_covariances()
    fam = ["white", "AR", "AR", "periodic", "periodic", "smooth", "trend"]
    for n, c, f in zip(pn, pc, fam):
        out.append(("proto:" + n, "proto/" + f, c))
    I = np.eye(T)

    def add(name, family, cov, nugget):
        out.append((name, family, cov + (nugget + 1e-10) * I))

    for phi in (0.5, 0.95, 0.99):                                # task-specified AR(1)
        add(f"AR1({phi})", "AR", k_ar(phi), 0.1)
    for r in (0.03, 0.1, 0.3, 1.0, 3.0):                         # local level: RW + noise ratio r
        add(f"RW+noise({r})", "RW", k_rw(), r)
    for r in (1.0, 10.0, 100.0, 1000.0):                         # integrated RW (cubic-spline prior)
        add(f"IRW+noise({r:g})", "IRW", k_irw(), r)
    for qs in (0.01, 0.1):                                       # local linear trend
        add(f"LLT(qs={qs})", "LLT", k_rw() + qs * k_irw(), 0.3)
    add("RW+drift", "LLT", k_rw() + 0.1 * k_slope(), 0.3)       # random-walk with random drift
    for nu in (1.5, 2.5):                                        # Matern, a few lengthscales
        for ell in (2.0, 4.0, 8.0, 16.0):
            add(f"Matern{nu}(l={ell:g})", f"Matern{nu}", k_matern(nu, ell), 0.1)
    for ell in (4.0, 8.0, 16.0):                                 # low-nugget smooth variants
        add(f"Matern2.5(l={ell:g},n=.01)", "Matern2.5", k_matern(2.5, ell), 0.01)
    for ell in (1.5, 6.0, 12.0):
        add(f"RBF(l={ell:g})", "smooth", k_rbf(ell), 0.1)
    add("RBF(l=6,n=.01)", "smooth", k_rbf(6.0), 0.01)
    for p in (12, 24, 48, 96):                                   # daily / half-daily cycles
        add(f"cos(p={p})", "periodic", k_cos(p), 0.1)
    add("cos24*RBF24", "periodic", k_cos(24) * k_rbf(24.0), 0.1)
    add("expsinsq(p=24,l=1)", "periodic", k_expsinsq(24, 1.0), 0.1)
    add("cos24+RW(.1)", "periodic", k_cos(24) + 0.1 * k_rw(), 0.1)
    add("cos96+RW(.1)", "periodic", k_cos(96) + 0.1 * k_rw(), 0.1)
    return out


# --------------------------------------------------------------------------------------------
# Equivariant Bayes machinery
# --------------------------------------------------------------------------------------------
class HaarBank:
    """Precomputed per-mechanism quantities for the right-Haar (location-scale) Bayes forecaster."""

    def __init__(self, covs, names=None):
        covs = np.asarray(covs, dtype=float)
        self.K = len(covs)
        self.names = list(names) if names is not None else [str(i) for i in range(self.K)]
        one_L, one_M = np.ones(L), np.ones(M)
        self.logdet, self.den, self.a, self.Pt, self.A, self.d = [], [], [], [], [], []
        self.Om, self.Om_inv, self.Om_logdet, self.Om_diag, self.S = [], [], [], [], []
        for Sig in covs:
            # rescale to unit average diagonal for conditioning (scale is irrelevant)
            Sig = Sig / np.mean(np.diag(Sig))
            C, B, V = Sig[:L, :L], Sig[L:, :L], Sig[L:, L:]
            ch = np.linalg.cholesky(C)
            P = np.linalg.solve(C, np.eye(L))
            P = 0.5 * (P + P.T)
            a = P @ one_L
            den = one_L @ a
            Pt = P - np.outer(a, a) / den
            A = B @ P
            S = V - A @ B.T
            S = 0.5 * (S + S.T)
            d = one_M - A @ one_L
            Om = S + np.outer(d, d) / den
            ev = np.linalg.eigvalsh(S)
            assert ev.min() > 0, ("S not PD", ev.min())
            self.logdet.append(2 * np.log(np.diag(ch)).sum())
            self.den.append(den)
            self.a.append(a)
            self.Pt.append(0.5 * (Pt + Pt.T))
            self.A.append(A)
            self.d.append(d)
            self.S.append(S)
            self.Om.append(Om)
            self.Om_inv.append(np.linalg.inv(Om))
            self.Om_logdet.append(np.linalg.slogdet(Om)[1])
            self.Om_diag.append(np.diag(Om).copy())
        for key in ("logdet", "den", "a", "Pt", "A", "d", "S", "Om", "Om_inv", "Om_logdet", "Om_diag"):
            setattr(self, key, np.array(getattr(self, key)))
        self.nu = L - 1
        # k-dependent constant of the shape log-likelihood
        self.shape_const = -0.5 * self.logdet - 0.5 * np.log(self.den / L)

    # ---- core per-window quantities (all computed on centred windows for stability) ----
    def _centre(self, X):
        X = np.asarray(X, dtype=float)
        xbar = X.mean(axis=1, keepdims=True)
        Xc = X - xbar
        r2 = np.sum(Xc**2, axis=1)
        return Xc, xbar, r2

    def quad(self, Xc):
        """Q[n,k] = xc' Pt_k xc."""
        n = len(Xc)
        Q = np.empty((n, self.K))
        for k in range(self.K):
            Q[:, k] = np.einsum("ni,ni->n", Xc @ self.Pt[k], Xc)
        return Q

    def shape_loglik(self, X):
        """(n,K) invariant log-likelihoods log p_U(u|k); NaN rows for degenerate (constant) windows."""
        Xc, _, r2 = self._centre(X)
        deg = r2 <= 1e-24 * np.maximum(1.0, np.max(np.abs(X), axis=1)) ** 2
        safe = np.where(deg, 1.0, r2)
        U = Xc / np.sqrt(safe)[:, None]
        Q = self.quad(U)
        Q = np.maximum(Q, 1e-300)
        ll = self.shape_const[None, :] - 0.5 * (L - 1) * np.log(Q)
        ll[deg] = np.nan
        return ll, deg

    def forecast(self, X, logpi, return_all=False):
        """Posterior weights, mixture mean and per-mechanism parameters.

        Degenerate (constant) histories get mean = constant, zero predictive scale.
        """
        Xc, xbar, r2 = self._centre(X)
        n = len(Xc)
        ll, deg = self.shape_loglik(X)
        logpi = np.asarray(logpi, dtype=float)
        logits = np.where(deg[:, None], 0.0, ll) + (logpi if logpi.ndim == 2 else logpi[None, :])
        w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        # expert means (centred) : A xc + chat(xc) d ; chat(xc) = a'xc/den
        chat = (Xc @ self.a.T) / self.den[None, :]                       # (n,K)
        mu = np.einsum("kml,nl->nkm", self.A, Xc) + chat[:, :, None] * self.d[None, :, :]
        mu += xbar[:, :, None]
        mean = np.einsum("nk,nkm->nm", w, mu)
        if not return_all:
            return mean, w
        Q = self.quad(Xc)
        Q[deg] = 0.0
        scale2 = (Q / self.nu)[:, :, None] * self.Om_diag[None, :, :]   # per-step t scale^2
        return mean, w, mu, scale2, Q, deg

    def pit(self, X, Y, logpi):
        """Mixture predictive CDF at the realized Y, per step: F(y) = sum_k w_k T_nu((y-mu)/sigma)."""
        mean, w, mu, scale2, Q, deg = self.forecast(X, logpi, return_all=True)
        sig = np.sqrt(scale2)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (Y[:, None, :] - mu) / sig
        F = np.einsum("nk,nkm->nm", w, stdtr(self.nu, np.where(np.isfinite(z), z, 0.0)))
        if deg.any():
            # point-mass predictive at the constant: CDF jumps 0 -> 1 at mu
            yd, md = Y[deg], mean[deg]
            F[deg] = np.where(yd > md, 1.0, np.where(yd < md, 0.0, 0.5))
        return F, mean, w, mu, sig, deg

    def quantiles(self, mu, sig, w, probs, iters=48):
        """Per-step mixture quantiles by vectorized bisection (exact up to 2^-iters of the bracket)."""
        from scipy.stats import t as tdist
        n, K, Mh = mu.shape
        out = []
        tq = tdist.ppf(0.9995, self.nu)
        lo0 = np.min(mu - tq * sig, axis=1)
        hi0 = np.max(mu + tq * sig, axis=1)
        for p in probs:
            lo, hi = lo0.copy(), hi0.copy()
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                with np.errstate(divide="ignore", invalid="ignore"):
                    z = (mid[:, None, :] - mu) / sig
                z = np.where(np.isfinite(z), z, np.where(mid[:, None, :] >= mu, 1e300, -1e300))
                F = np.einsum("nk,nkm->nm", w, stdtr(self.nu, z))
                below = F < p
                lo = np.where(below, mid, lo)
                hi = np.where(below, hi, mid)
            out.append(0.5 * (lo + hi))
        return out

    def log_score(self, X, Y, logpi):
        """Joint log predictive density log p(y_{1:M} | x) (mixture of multivariate t)."""
        mean, w, mu, scale2, Q, deg = self.forecast(X, logpi, return_all=True)
        nu = self.nu
        R = Y[:, None, :] - mu                                            # (n,K,M)
        maha = np.einsum("nkm,kmj,nkj->nk", R, self.Om_inv, R)            # r' Om^-1 r
        Qs = np.where(deg[:, None], np.nan, Q)
        logt = (gammaln((nu + M) / 2) - gammaln(nu / 2) - 0.5 * M * np.log(np.pi)
                - 0.5 * self.Om_logdet[None, :] + 0.5 * nu * np.log(Qs)
                - 0.5 * (nu + M) * np.log(Qs + maha))
        with np.errstate(invalid="ignore"):
            ls = logsumexp(np.log(np.maximum(w, 1e-300)) + logt, axis=1)
        ls[deg] = np.nan
        return ls

    def components(self, X, Y=None):
        """Per-mechanism quantities, computed once and recombined for any prior (see mixture_metrics)."""
        Xc, xbar, r2 = self._centre(X)
        ll, deg = self.shape_loglik(X)
        chat = (Xc @ self.a.T) / self.den[None, :]
        mu = np.einsum("kml,nl->nkm", self.A, Xc) + chat[:, :, None] * self.d[None, :, :] + xbar[:, :, None]
        Q = self.quad(Xc)
        Q[deg] = 0.0
        sig = np.sqrt((Q / self.nu)[:, :, None] * self.Om_diag[None, :, :])
        out = dict(ll=ll, deg=deg, mu=mu, sig=sig, Q=Q)
        if Y is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (Y[:, None, :] - mu) / sig
            out["cdf"] = stdtr(self.nu, np.where(np.isfinite(z), z, 0.0))
            R = Y[:, None, :] - mu
            maha = np.einsum("nkm,kmj,nkj->nk", R, self.Om_inv, R)
            Qs = np.where(deg[:, None], np.nan, Q)
            nu = self.nu
            out["logt"] = (gammaln((nu + M) / 2) - gammaln(nu / 2) - 0.5 * M * np.log(np.pi)
                           - 0.5 * self.Om_logdet[None, :] + 0.5 * nu * np.log(Qs)
                           - 0.5 * (nu + M) * np.log(Qs + maha))
            out["Y"] = Y
        return out

    def log_marginal_lebesgue(self, X, logpi=None):
        """log p(x) w.r.t. Lebesgue under the improper right-Haar prior (for checks)."""
        Xc, _, _ = self._centre(X)
        Q = self.quad(Xc)
        lk = (gammaln((L - 1) / 2) - np.log(2) - 0.5 * (L - 1) * np.log(np.pi)
              - 0.5 * self.logdet[None, :] - 0.5 * np.log(self.den)[None, :]
              - 0.5 * (L - 1) * np.log(Q))
        if logpi is None:
            return lk
        return logsumexp(lk + logpi[None, :], axis=1)


def slice_components(comp, idx):
    """Restrict components to a subset of mechanisms (e.g. the prototype block of the library)."""
    out = dict(comp)
    for key in ("ll", "Q", "logt"):
        if key in comp:
            out[key] = comp[key][:, idx]
    for key in ("mu", "sig", "cdf"):
        if key in comp:
            out[key] = comp[key][:, idx, :]
    return out


def mixture_metrics(comp, logpi):
    """Mixture weights, mean, per-step predictive CDF at Y and joint log score for a prior logpi."""
    ll, deg = comp["ll"], comp["deg"]
    logpi = np.asarray(logpi, dtype=float)
    lp = np.broadcast_to(logpi if logpi.ndim == 2 else logpi[None, :], ll.shape)
    logits = np.where(deg[:, None], lp, ll + lp)
    w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    mean = np.einsum("nk,nkm->nm", w, comp["mu"])
    out = dict(w=w, mean=mean)
    if "cdf" in comp:
        F = np.einsum("nk,nkm->nm", w, comp["cdf"])
        if deg.any():
            yd, md = comp["Y"][deg], mean[deg]
            F[deg] = np.where(yd > md, 1.0, np.where(yd < md, 0.0, 0.5))
        with np.errstate(invalid="ignore"):
            ls = logsumexp(np.log(np.maximum(w, 1e-300)) + comp["logt"], axis=1)
        ls[deg] = np.nan
        out.update(F=F, logscore=ls)
    return out


def em_weights(LL, max_iter=5000, polish=200, init=None):
    """Maximum (composite) likelihood mixing weights over a fixed set of component likelihoods.

    LL: (n,K) log-likelihoods (rows with NaN are dropped). Solves
        max_{pi in simplex} f(pi) = mean_n log sum_k pi_k exp(LL_nk),
    the empirical-Bayes / NPMLE-on-a-grid problem whose EM fixed point is pi_k <- mean_n w_nk.
    Uses the equivalent box-constrained problem min_{pi>=0} -f(pi) + sum_k pi_k (same KKT
    conditions; sum pi = 1 holds automatically at the optimum because sum_k pi_k g_k(pi) = 1),
    solved by L-BFGS-B, then `polish` plain EM steps (monotone, feasible).
    Returns pi, f(pi), iterations, KKT certificate max_k g_k - 1 >= f* - f(pi) (concavity).
    """
    from scipy.optimize import minimize
    LL = LL[np.all(np.isfinite(LL), axis=1)]
    shift = LL.max(axis=1, keepdims=True)
    E = np.exp(LL - shift)                                               # (n,K) in (0,1]
    n, K = E.shape

    def obj(p):
        den = np.maximum(E @ p, 1e-300)
        val = -np.mean(np.log(den)) + p.sum()
        grad = -(E.T @ (1.0 / den)) / n + 1.0
        return val, grad

    p0 = np.full(K, 1.0 / K) if init is None else np.asarray(init, float).copy()
    res = minimize(obj, p0, jac=True, method="L-BFGS-B", bounds=[(0, None)] * K,
                   options=dict(maxiter=max_iter, ftol=1e-15, gtol=1e-12, maxcor=30))
    pi = np.maximum(res.x, 0)
    pi /= pi.sum()
    pi = np.maximum(pi, 1e-300)                                          # keep EM able to move
    for _ in range(polish):
        g = (E.T @ (1.0 / (E @ pi))) / n
        pi = pi * g
        pi /= pi.sum()
    denom = E @ pi
    g = (E.T @ (1.0 / denom)) / n
    f = float(np.mean(np.log(denom)) + shift.mean())
    return pi, f, int(res.nit), float(g.max() - 1.0)


# --------------------------------------------------------------------------------------------
# RevIN plug-in with the raw (zero-mean, fixed-scale) prototype bank, and the prototype student
# --------------------------------------------------------------------------------------------
def revin_normalize(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, ddof=1, keepdims=True)
    deg = sd[:, 0] <= 1e-12
    sd_safe = np.where(deg[:, None], 1.0, sd)
    return (X - mu) / sd_safe, mu, sd_safe, deg


class RevinProtoBayes:
    """Prototype bank Bayes (uniform pi) applied after per-window standardization (seed P3 baseline)."""

    def __init__(self):
        import sys
        sys.path.insert(0, "/home/user/ts-forecasting/original")
        from closed_form_pipeline import pattern_bank
        self.bank = pattern_bank(L, M)
        self.pi = np.full(len(self.bank), 1.0 / len(self.bank))

    def forecast(self, X, return_all=False):
        from closed_form_pipeline import posterior
        Xn, mu, sd, deg = revin_normalize(X)
        w = posterior(Xn, self.bank, self.pi)
        experts = np.stack([Xn @ it["A"].T for it in self.bank], axis=1)    # (n,K,M)
        mean_n = np.einsum("nk,nkm->nm", w, experts)
        mean = mu + sd * mean_n
        mean[deg] = mu[deg]
        if not return_all:
            return mean, w
        mus = mu[:, :, None] + sd[:, :, None] * experts
        sig = sd[:, :, None] * np.sqrt(np.stack([np.diag(it["S"]) for it in self.bank]))[None, :, :]
        sig = np.broadcast_to(sig, mus.shape).copy()
        sig[deg] = 0.0
        mus[deg] = mu[deg][:, :, None]
        return mean, w, mus, sig, deg

    def pit(self, X, Y):
        from scipy.special import ndtr
        mean, w, mus, sig, deg = self.forecast(X, return_all=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (Y[:, None, :] - mus) / sig
        F = np.einsum("nk,nkm->nm", w, ndtr(np.where(np.isfinite(z), z, 0.0)))
        if deg.any():
            yd, md = Y[deg], mean[deg]
            F[deg] = np.where(yd > md, 1.0, np.where(yd < md, 0.0, 0.5))
        return F, mean, w, mus, sig, deg

    def log_score(self, X, Y):
        mean, w, mus, sig, deg = self.forecast(X, return_all=True)
        Xn, mu, sd, _ = revin_normalize(X)
        out = np.full(len(X), np.nan)
        nd = ~deg
        for_k = []
        for k, it in enumerate(self.bank):
            S = it["S"] * 1.0
            Sinv = np.linalg.inv(S)
            ld = np.linalg.slogdet(S)[1]
            R = (Y[nd] - mus[nd, k, :]) / sd[nd]
            maha = np.einsum("nm,mj,nj->n", R, Sinv, R)
            for_k.append(-0.5 * M * np.log(2 * np.pi) - 0.5 * ld - M * np.log(sd[nd, 0]) - 0.5 * maha)
        lk = np.stack(for_k, axis=1)
        out[nd] = logsumexp(np.log(np.maximum(w[nd], 1e-300)) + lk, axis=1)
        return out


class RevinProtoStudent:
    """The prototype's 2023-parameter trained student (quadratic gate + linear experts), RevIN-wrapped."""

    def __init__(self, path="/home/user/ts-forecasting/original/artifacts/trained_model.npz"):
        with np.load(path) as f:
            self.gate = f["gate"].copy()
            self.experts = f["experts"].copy()
        self.iu = np.triu_indices(L)

    def raw(self, Xn):
        feats = np.column_stack((np.ones(len(Xn)), Xn, Xn[:, self.iu[0]] * Xn[:, self.iu[1]]))
        logits = feats @ self.gate
        w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        aug = np.column_stack((np.ones(len(Xn)), Xn))
        ex = np.einsum("ni,kih->nkh", aug, self.experts)
        return np.einsum("nk,nkh->nh", w, ex)

    def forecast(self, X):
        Xn, mu, sd, deg = revin_normalize(X)
        mean = mu + sd * self.raw(Xn)
        mean[deg] = mu[deg]
        return mean


def sample_bank(covs, pi, n, rng):
    """Draw zero-mean windows (n,T) from the mixture; returns windows and mechanism ids."""
    covs = np.asarray(covs)
    ids = rng.choice(len(covs), size=n, p=pi)
    out = np.empty((n, covs.shape[1]))
    for k in range(len(covs)):
        rows = np.flatnonzero(ids == k)
        if len(rows):
            ch = np.linalg.cholesky(covs[k])
            out[rows] = rng.standard_normal((len(rows), covs.shape[1])) @ ch.T
    return out, ids
