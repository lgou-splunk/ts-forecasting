"""Independent re-implementation (verifier) of the ETT data protocol and of the right-Haar
location-scale equivariant Bayes forecaster.

Written from the task specification and from first principles; it deliberately does NOT import
the implementer's rd_*.py modules.  The Haar machinery uses the ANCHORED-DIFFERENCE representation
z = (x_1 - x_L, ..., x_{L-1} - x_L, y_1 - x_L, ..., y_M - x_L), which is exactly location invariant:
  - with a flat prior on the level c, E[y | x] = x_L + E[z_y | z_x] and Cov(y | x, s) = s^2 Cov(z_y | z_x)
    (the level is eliminated by conditioning on x_L, no GLS / chat formula is used);
  - integrating the scale with ds/s gives the k-dependent shape likelihood
        p(x | k) propto |Sigma_zx,k|^{-1/2} (z_x' Sigma_zx,k^{-1} z_x)^{-(L-1)/2}
    (any invertible linear re-parametrisation of the L-1 contrasts changes this only by a
    k-independent factor, so posterior weights are unaffected).
"""
import os
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from scipy.special import logsumexp, gammaln, stdtr

VDIR = Path(__file__).resolve().parent
DATA = VDIR / "data"
L, M = 16, 8
T = L + M
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]


def per_day(name):
    return 24 if name.startswith("ETTh") else 96


def load_z(name):
    import pandas as pd
    df = pd.read_csv(DATA / f"{name}.csv")
    vals = df.iloc[:, 1:8].to_numpy(dtype=np.float64)
    d = per_day(name)
    tr_end = 12 * 30 * d
    mu = vals[:tr_end].mean(0)
    sd = vals[:tr_end].std(0)              # population sd (StandardScaler)
    return (vals - mu) / sd


def split_bounds(name):
    d = per_day(name)
    return {"train": (0, 360 * d), "val": (360 * d, 480 * d), "test": (480 * d, 600 * d)}


def windows(name, split, z=None):
    """Rolling windows, stride 1; a window belongs to the split containing all its targets.
    Returns X (n_tau,7,L), Y (n_tau,7,M), day index within split (n_tau,)."""
    if z is None:
        z = load_z(name)
    lo, hi = split_bounds(name)[split]
    from numpy.lib.stride_tricks import sliding_window_view
    # window starting row r covers rows r..r+T-1; targets rows r+L..r+T-1 must lie in [lo, hi)
    starts = np.arange(max(lo - L, 0), hi - T + 1)
    starts = starts[starts + L >= lo]
    sw = sliding_window_view(z, T, axis=0)            # (rows-T+1, 7, T)
    Wn = sw[starts]                                   # (n_tau, 7, T)
    first_target = starts + L
    day = (first_target - lo) // per_day(name)
    return np.ascontiguousarray(Wn[:, :, :L]), np.ascontiguousarray(Wn[:, :, L:]), day


# ------------------------------------------------------------------------------------------------
# right-Haar Bayes forecaster in the anchored-difference representation
# ------------------------------------------------------------------------------------------------
def anchor_matrix():
    """(T-1) x T matrix mapping a window w to z = (w_1..w_{L-1}, w_{L+1}..w_T) - w_L."""
    D = np.eye(T) - np.outer(np.ones(T), np.eye(T)[L - 1])
    return np.delete(D, L - 1, axis=0)


class AnchoredHaar:
    def __init__(self, covs):
        covs = np.asarray(covs, float)
        self.K = len(covs)
        D = anchor_matrix()
        self.G, self.ldet, self.Pxx, self.Om, self.Om_inv, self.Om_ld = [], [], [], [], [], []
        for S in covs:
            S = S / np.trace(S) * T
            Z = D @ S @ D.T
            Zxx, Zyx, Zyy = Z[:L - 1, :L - 1], Z[L - 1:, :L - 1], Z[L - 1:, L - 1:]
            Pxx = np.linalg.inv(Zxx)
            Pxx = 0.5 * (Pxx + Pxx.T)
            G = Zyx @ Pxx                                  # E[z_y | z_x] = G z_x
            Om = Zyy - G @ Zyx.T
            Om = 0.5 * (Om + Om.T)
            self.G.append(G); self.Pxx.append(Pxx); self.ldet.append(np.linalg.slogdet(Zxx)[1])
            self.Om.append(Om); self.Om_inv.append(np.linalg.inv(Om)); self.Om_ld.append(np.linalg.slogdet(Om)[1])
        for k in ("G", "ldet", "Pxx", "Om", "Om_inv", "Om_ld"):
            setattr(self, k, np.array(getattr(self, k)))
        self.nu = L - 1

    def parts(self, X):
        """Per-mechanism log shape-likelihood (k-dependent part), expert means, Q, degeneracy."""
        X = np.asarray(X, float)
        zx = X[:, :L - 1] - X[:, L - 1:L]
        deg = np.ptp(X, axis=1) == 0
        n = len(X)
        Q = np.empty((n, self.K))
        mu = np.empty((n, self.K, M))
        for k in range(self.K):
            Q[:, k] = np.einsum("ni,ni->n", zx @ self.Pxx[k], zx)
            mu[:, k, :] = X[:, L - 1:L] + zx @ self.G[k].T
        Qs = np.where(deg[:, None], 1.0, Q)
        ll = -0.5 * self.ldet[None, :] - 0.5 * (L - 1) * np.log(Qs)
        return ll, mu, Q, deg

    def weights(self, ll, deg, logpi, power_extra=0.0, Q=None):
        """Posterior weights; power_extra=1 multiplies by 1/Q_k (the MRE re-weighting)."""
        lp = np.asarray(logpi, float)
        lp = lp if lp.ndim == 2 else np.broadcast_to(lp[None, :], ll.shape)
        lg = ll + lp
        if power_extra:
            lg = lg - power_extra * np.log(np.where(deg[:, None], 1.0, Q))
        lg = np.where(deg[:, None], lp, lg)
        return np.exp(lg - logsumexp(lg, axis=1, keepdims=True))

    def mean(self, X, logpi, mre=False):
        ll, mu, Q, deg = self.parts(X)
        w = self.weights(ll, deg, logpi, 1.0 if mre else 0.0, Q)
        return np.einsum("nk,nkm->nm", w, mu), w

    def predictive(self, X, Y, logpi):
        """Per-step mixture CDF at Y (multivariate-t components, nu=L-1), joint log score, mean."""
        ll, mu, Q, deg = self.parts(X)
        w = self.weights(ll, deg, logpi)
        mean = np.einsum("nk,nkm->nm", w, mu)
        Qs = np.where(deg[:, None], np.nan, Q)
        sc = np.sqrt((Qs / self.nu)[:, :, None] * np.einsum("kmm->km", self.Om)[None])
        F = np.einsum("nk,nkm->nm", w, stdtr(self.nu, (Y[:, None, :] - mu) / sc))
        R = Y[:, None, :] - mu
        maha = np.einsum("nkm,kmj,nkj->nk", R, self.Om_inv, R)
        nu = self.nu
        logt = (gammaln((nu + M) / 2) - gammaln(nu / 2) - 0.5 * M * np.log(np.pi) - 0.5 * self.Om_ld[None]
                + 0.5 * nu * np.log(Qs) - 0.5 * (nu + M) * np.log(Qs + maha))
        ls = logsumexp(np.log(np.maximum(w, 1e-300)) + logt, axis=1)
        if deg.any():
            F[deg] = np.where(Y[deg] > mean[deg], 1.0, np.where(Y[deg] < mean[deg], 0.0, 0.5))
            ls[deg] = np.nan
        return F, ls, mean, w


def em_simplex(LL, iters=200000, tol=1e-10, check_every=500):
    """Plain EM for max_pi mean log sum_k pi_k exp(LL_nk) with SQUAREM-free over-relaxation-free
    updates; returns pi, certificate max_k g_k - 1 (upper bound on sub-optimality)."""
    LL = LL[np.all(np.isfinite(LL), axis=1)]
    E = np.exp(LL - LL.max(1, keepdims=True))
    n, K = E.shape
    pi = np.full(K, 1.0 / K)
    for it in range(iters):
        g = E.T @ (1.0 / (E @ pi)) / n
        pi = pi * g
        pi /= pi.sum()
        if it % check_every == 0 and g.max() - 1 < tol:
            break
    g = E.T @ (1.0 / (E @ pi)) / n
    return pi, float(g.max() - 1.0), it


def eb_frank_wolfe_newton(LL, iters=600, tol=1e-8):
    """Alternative EB solver: exponentiated-gradient / multiplicative EM accelerated with SQUAREM
    (Varadhan & Roland 2008), monotone safeguard.  Used as an independent solver."""
    LL = LL[np.all(np.isfinite(LL), axis=1)]
    E = np.exp(LL - LL.max(1, keepdims=True))
    n, K = E.shape
    f = lambda p: np.mean(np.log(E @ p))

    def em(p):
        q = p * (E.T @ (1.0 / (E @ p)) / n)
        return q / q.sum()
    p = np.full(K, 1.0 / K)
    fp = f(p)
    for it in range(iters):
        p1 = em(p); p2 = em(p1)
        r = p1 - p; v = p2 - p1 - r
        alpha = -np.sqrt((r @ r) / max(v @ v, 1e-300))
        alpha = min(alpha, -1.0)
        pn = p - 2 * alpha * r + alpha**2 * v
        pn = np.maximum(pn, 1e-14)          # positive floor: lets EM revive a component
        pn /= pn.sum()
        pn = em(pn)
        fn = f(pn)
        if not np.isfinite(fn) or fn < f(p2):
            pn, fn = p2, f(p2)
        p, fp = pn, fn
        if it % 10 == 0:
            g = E.T @ (1.0 / (E @ p)) / n
            if g.max() - 1.0 < tol:
                break
    g = E.T @ (1.0 / (E @ p)) / n
    return p, float(g.max() - 1.0), it


def batch_stats(v, batch):
    """Mean and SE from non-overlapping batch means; v (n,), batch ids (n,)."""
    B = int(batch.max()) + 1
    bm = np.array([np.nanmean(v[batch == b]) for b in range(B)])
    return float(np.nanmean(v)), float(bm.std(ddof=1) / np.sqrt(B)), bm
