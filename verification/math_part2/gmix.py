"""Independent implementation of finite Gaussian-mixture forecasting formulas.

Written from scratch for the math_part2 verification (does NOT import or copy the
prototype in original/closed_form_pipeline.py).  General NONZERO-mean version:

    Z ~ Cat(pi),  X | Z=k ~ N(mu_k, Sigma_k),  X = [x (L); y (M)].

Linear algebra deliberately uses different routes from the prototype
(np.linalg.solve / eigh / slogdet instead of scipy cho_factor / cho_solve).
"""
import numpy as np
from scipy.special import logsumexp


class GaussMixForecaster:
    def __init__(self, pi, mu, Sigma, L):
        self.pi = np.asarray(pi, dtype=float)
        self.mu = np.asarray(mu, dtype=float)
        self.Sigma = np.asarray(Sigma, dtype=float)
        self.K, self.d = self.mu.shape
        self.L = L
        self.M = self.d - L
        assert np.isclose(self.pi.sum(), 1.0)
        self.mx = self.mu[:, :L]
        self.my = self.mu[:, L:]
        self.C = self.Sigma[:, :L, :L]
        self.B = self.Sigma[:, L:, :L]          # Cov(y, x)
        self.D = self.Sigma[:, L:, L:]
        # expert k:  m_k(x) = A_k x + b_k,  A_k = B_k C_k^{-1}
        self.A = np.stack([np.linalg.solve(self.C[k], self.B[k].T).T for k in range(self.K)])
        self.b = self.my - np.einsum("kml,kl->km", self.A, self.mx)
        S = self.D - np.einsum("kml,knl->kmn", self.A, self.B)
        self.S = 0.5 * (S + np.transpose(S, (0, 2, 1)))
        self.P = np.stack([np.linalg.solve(self.C[k], np.eye(L)) for k in range(self.K)])
        self.P = 0.5 * (self.P + np.transpose(self.P, (0, 2, 1)))
        sign, logdet = np.linalg.slogdet(self.C)
        assert np.all(sign > 0)
        self.logdetC = logdet
        self.trS = np.trace(self.S, axis1=1, axis2=2)

    # ---- section 4: posterior over mechanisms -------------------------------
    def logits(self, X):
        X = np.atleast_2d(X)
        out = np.empty((len(X), self.K))
        for k in range(self.K):
            R = X - self.mx[k]
            out[:, k] = (np.log(self.pi[k]) - 0.5 * self.logdetC[k]
                         - 0.5 * np.einsum("ni,ij,nj->n", R, self.P[k], R))
        return out

    def weights(self, X):
        lg = self.logits(X)
        return np.exp(lg - logsumexp(lg, axis=1, keepdims=True))

    # ---- section 3/5: experts and mixture predictor ---------------------------
    def experts(self, X):
        X = np.atleast_2d(X)
        return np.einsum("ni,kmi->nkm", X, self.A) + self.b[None, :, :]

    def predict(self, X, full_cov=False):
        w = self.weights(X)
        E = self.experts(X)
        m = np.einsum("nk,nkm->nm", w, E)
        dev = E - m[:, None, :]
        if full_cov:
            V = (np.einsum("nk,kab->nab", w, self.S)
                 + np.einsum("nk,nka,nkb->nab", w, dev, dev))
        else:
            V = (w @ np.stack([np.diag(s) for s in self.S])
                 + np.einsum("nk,nkm->nm", w, dev ** 2))
        return m, V, w, E

    def risk_terms(self, X):
        """Per-history (1/M)tr V(x), its within part and identification part."""
        w = self.weights(X)
        E = self.experts(X)
        m = np.einsum("nk,nkm->nm", w, E)
        within = w @ self.trS / self.M
        ident = np.einsum("nk,nk->n", w, ((E - m[:, None, :]) ** 2).sum(-1)) / self.M
        return within + ident, within, ident, w, E, m

    # ---- section 3: oracle risk ------------------------------------------------
    def R_oracle(self):
        return float(np.dot(self.pi, self.trS) / self.M)

    # ---- section 7: mixture moments and best affine predictor -----------------
    def mixture_moments(self):
        pi = self.pi
        mbx = pi @ self.mx
        mby = pi @ self.my
        dx = self.mx - mbx
        dy = self.my - mby
        Cbar = np.einsum("k,kab->ab", pi, self.C) + np.einsum("k,ka,kb->ab", pi, dx, dx)
        Bbar = np.einsum("k,kab->ab", pi, self.B) + np.einsum("k,ka,kb->ab", pi, dy, dx)
        Dbar = np.einsum("k,kab->ab", pi, self.D) + np.einsum("k,ka,kb->ab", pi, dy, dy)
        return mbx, mby, Cbar, Bbar, Dbar

    def best_linear(self):
        mbx, mby, Cbar, Bbar, Dbar = self.mixture_moments()
        Alin = np.linalg.solve(Cbar, Bbar.T).T
        blin = mby - Alin @ mbx
        Slin = Dbar - Alin @ Bbar.T
        R_lin = float(np.trace(Slin) / self.M)
        R_0 = float(np.trace(Dbar) / self.M)
        return dict(A=Alin, b=blin, R_lin=R_lin, R_0=R_0, Cbar=Cbar, Bbar=Bbar, Dbar=Dbar,
                    mbx=mbx, mby=mby, gain=float(np.trace(Bbar @ np.linalg.solve(Cbar, Bbar.T)) / self.M))

    # ---- section 7.1: excess risk of an arbitrary affine predictor ------------
    def affine_risk_formula(self, Ahat, bhat):
        bl = self.best_linear()
        d = bhat + Ahat @ bl["mbx"] - bl["mby"]
        dA = Ahat - bl["A"]
        return bl["R_lin"] + (d @ d + np.trace(dA @ bl["Cbar"] @ dA.T)) / self.M

    def affine_risk_raw_moments(self, Ahat, bhat):
        """Independent route: E||y - Ahat x - bhat||^2 from raw second moments."""
        pi = self.pi
        Exx = np.einsum("k,kab->ab", pi, self.C + np.einsum("ka,kb->kab", self.mx, self.mx))
        Eyx = np.einsum("k,kab->ab", pi, self.B + np.einsum("ka,kb->kab", self.my, self.mx))
        Eyy = np.einsum("k,kab->ab", pi, self.D + np.einsum("ka,kb->kab", self.my, self.my))
        Ex = pi @ self.mx
        Ey = pi @ self.my
        val = (np.trace(Eyy) - 2 * np.trace(Ahat @ Eyx.T) - 2 * bhat @ Ey
               + np.trace(Ahat @ Exx @ Ahat.T) + 2 * bhat @ (Ahat @ Ex) + bhat @ bhat)
        return float(val / self.M)

    def sample(self, n, rng, stratified=False):
        if stratified:
            z = np.repeat(np.arange(self.K), n // self.K)
        else:
            z = rng.choice(self.K, size=n, p=self.pi)
        X = np.empty((len(z), self.d))
        for k in range(self.K):
            idx = np.flatnonzero(z == k)
            # eigen-factor (not Cholesky) so the sampling route differs from the prototype
            lam, U = np.linalg.eigh(self.Sigma[k])
            G = U * np.sqrt(np.clip(lam, 0, None))
            X[idx] = self.mu[k] + rng.standard_normal((len(idx), self.d)) @ G.T
        return X, z


def quad_features(X):
    n, L = X.shape
    iu = np.triu_indices(L)
    return np.column_stack((np.ones(n), X, X[:, iu[0]] * X[:, iu[1]])), iu


def exact_gate_general(model):
    """Section 6 with NONZERO means: logit_k = c_k + q_k^T x + x^T Q_k x."""
    L = model.L
    iu = np.triu_indices(L)
    W = np.zeros((1 + L + len(iu[0]), model.K))
    for k in range(model.K):
        P = model.P[k]
        mu = model.mx[k]
        W[0, k] = np.log(model.pi[k]) - 0.5 * model.logdetC[k] - 0.5 * mu @ P @ mu
        W[1:1 + L, k] = P @ mu
        Q = -0.5 * P
        W[1 + L:, k] = np.where(iu[0] == iu[1], Q[iu], 2 * Q[iu])
    return W


def softmax_rows(Z):
    return np.exp(Z - logsumexp(Z, axis=1, keepdims=True))


def mse_se(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))
