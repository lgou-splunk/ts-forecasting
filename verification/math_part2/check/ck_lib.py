"""Independent re-implementation used by the adversarial CHECK of the math_part2 findings.

Written from the document's definitions (Part 2 sections 2-9).  It does NOT import the
prototype (original/closed_form_pipeline.py) nor the verifier's modules (gmix.py,
mechanisms.py).  Scripts that compare against the prototype import it only at the very end.

Conventions (doc section 9): t = -15..8 (history t <= 0, L=16; future t = 1..8, M=8);
7 equal-weight zero-mean mechanisms; measurement noise variance 0.1 plus 1e-10 stabiliser.
Linear-algebra route differs from the prototype: covariance of AR by state propagation,
Cholesky whitening matrices R^{-1}, A_k = B_k R^{-T} R^{-1}.
"""
import numpy as np

T = np.arange(-15, 9, dtype=float)
L, M = 16, 8
NOISE, JIT = 0.1, 1e-10
NAMES = ("white", "AR_pos", "AR_neg", "periodic", "local_periodic", "RBF", "linear_trend")
K = len(NAMES)
PI = np.full(K, 1.0 / K)
OMEGA = 2 * np.pi / 8.0


def ar_cov_by_propagation(phi, n):
    """Cov of s_0 ~ N(0,1), s_i = phi s_{i-1} + sqrt(1-phi^2) eta_i, by propagating second moments."""
    P = np.zeros((n, n))
    P[0, 0] = 1.0
    for i in range(1, n):
        P[i, :i] = phi * P[i - 1, :i]          # Cov(s_i, s_j) = phi Cov(s_{i-1}, s_j), j < i
        P[:i, i] = P[i, :i]
        P[i, i] = phi ** 2 * P[i - 1, i - 1] + (1 - phi ** 2)
    return P


def latent(name, t=T):
    n = len(t)
    d = t[:, None] - t[None, :]
    Phi = np.column_stack((np.cos(OMEGA * t), np.sin(OMEGA * t)))
    if name == "white":
        return np.eye(n)
    if name == "AR_pos":
        return ar_cov_by_propagation(0.85, n)
    if name == "AR_neg":
        return ar_cov_by_propagation(-0.85, n)
    if name == "periodic":                       # a cos(wt) + b sin(wt), a,b ~ N(0,1)
        return Phi @ Phi.T
    if name == "local_periodic":                 # carrier modulated by RBF(12) amplitudes
        return (Phi @ Phi.T) * np.exp(-0.5 * (d / 12.0) ** 2)
    if name == "RBF":
        return np.exp(-0.5 * (d / 3.0) ** 2)
    if name == "linear_trend":                   # a + b t/15, Var a = 0.6, Var b = 0.4
        F = np.column_stack((np.ones(n), t / 15.0))
        return F @ np.diag([0.6, 0.4]) @ F.T
    raise KeyError(name)


def sigma(name, noise=NOISE, jit=JIT, t=T):
    return latent(name, t) + (noise + jit) * np.eye(len(t))


def all_sigmas(noise=NOISE, jit=JIT):
    return np.stack([sigma(nm, noise, jit) for nm in NAMES])


class Mix:
    """Finite Gaussian mixture forecaster, general (possibly nonzero) means."""

    def __init__(self, Sig, mu=None, pi=PI, L=L):
        Sig = np.asarray(Sig, float)
        Kc, d, _ = Sig.shape
        mu = np.zeros((Kc, d)) if mu is None else np.asarray(mu, float)
        self.K, self.L, self.M = Kc, L, d - L
        self.pi = np.asarray(pi, float)
        self.mu = mu
        self.mx, self.my = mu[:, :L], mu[:, L:]
        self.Sig = Sig
        self.C, self.B, self.D = Sig[:, :L, :L], Sig[:, L:, :L], Sig[:, L:, L:]
        self.R = np.linalg.cholesky(self.C)
        self.Rinv = np.stack([np.linalg.inv(r) for r in self.R])
        self.logdet = 2 * np.log(np.diagonal(self.R, axis1=1, axis2=2)).sum(1)
        BRt = np.einsum("kmi,kji->kmj", self.B, self.Rinv)          # B R^{-T}
        self.A = np.einsum("kmi,kij->kmj", BRt, self.Rinv)          # B R^{-T} R^{-1} = B C^{-1}
        S = self.D - np.einsum("kmi,kni->kmn", BRt, BRt)            # D - B C^{-1} B^T
        self.S = 0.5 * (S + S.transpose(0, 2, 1))
        self.b = self.my - np.einsum("kmi,ki->km", self.A, self.mx)
        self.trS = np.trace(self.S, axis1=1, axis2=2)
        self.P = np.einsum("kji,kjl->kil", self.Rinv, self.Rinv)    # C^{-1} = R^{-T} R^{-1}

    # ----- section 4
    def logits(self, X):
        out = np.empty((len(X), self.K))
        for k in range(self.K):
            r = (X - self.mx[k]) @ self.Rinv[k].T
            out[:, k] = np.log(self.pi[k]) - 0.5 * self.logdet[k] - 0.5 * np.einsum("ni,ni->n", r, r)
        return out

    def weights(self, X):
        lg = self.logits(X)
        lg -= lg.max(1, keepdims=True)
        w = np.exp(lg)
        return w / w.sum(1, keepdims=True)

    # ----- sections 3, 5
    def experts(self, X):
        return np.einsum("ni,kmi->nkm", X, self.A) + self.b[None]

    def predict(self, X):
        w = self.weights(X)
        E = self.experts(X)
        m = np.einsum("nk,nkm->nm", w, E)
        dev = E - m[:, None, :]
        Vdiag = w @ np.stack([np.diag(s) for s in self.S]) + np.einsum("nk,nkm->nm", w, dev ** 2)
        within = w @ self.trS / self.M
        ident = np.einsum("nk,nk->n", w, (dev ** 2).sum(-1)) / self.M
        return dict(w=w, E=E, m=m, Vdiag=Vdiag, within=within, ident=ident)

    # ----- section 7
    def mixture_moments(self):
        mub = self.pi @ self.mu
        dm = self.mu - mub
        Sb = np.einsum("k,kij->ij", self.pi, self.Sig) + np.einsum("k,ki,kj->ij", self.pi, dm, dm)
        L = self.L
        return mub, Sb[:L, :L], Sb[L:, :L], Sb[L:, L:]

    def closed_forms(self):
        mub, Cb, Bb, Db = self.mixture_moments()
        Alin = np.linalg.solve(Cb, Bb.T).T
        R0 = np.trace(Db) / self.M
        Rlin = np.trace(Db - Alin @ Bb.T) / self.M
        Ror = float(self.pi @ self.trS) / self.M
        return dict(R_0=R0, R_lin=Rlin, R_oracle=Ror, Alin=Alin, mubar=mub, Cbar=Cb, Bbar=Bb, Dbar=Db)


def quad_features(X):
    iu = np.triu_indices(X.shape[1])
    return np.column_stack((np.ones(len(X)), X, X[:, iu[0]] * X[:, iu[1]]))


def softmax(lg):
    lg = lg - lg.max(1, keepdims=True)
    e = np.exp(lg)
    return e / e.sum(1, keepdims=True)


# ---------------------------------------------------------------- generative sampler
def simulate(name, n, rng, noise=NOISE, jit=JIT, t=T, sqrt_cache={}):
    """Exact Gaussian windows.  white/AR/periodic/trend by their generative definitions;
    RBF and local_periodic by a symmetric eigen square root of the kernel written above."""
    nt = len(t)
    if name == "white":
        lat = rng.standard_normal((n, nt))
    elif name in ("AR_pos", "AR_neg"):
        phi = 0.85 if name == "AR_pos" else -0.85
        lat = np.empty((n, nt))
        lat[:, 0] = rng.standard_normal(n)
        c = np.sqrt(1 - phi ** 2)
        for i in range(1, nt):
            lat[:, i] = phi * lat[:, i - 1] + c * rng.standard_normal(n)
    elif name == "periodic":
        ab = rng.standard_normal((n, 2))
        lat = ab[:, :1] * np.cos(OMEGA * t) + ab[:, 1:] * np.sin(OMEGA * t)
    elif name == "linear_trend":
        ab = rng.standard_normal((n, 2)) * np.sqrt([0.6, 0.4])
        lat = ab[:, :1] + ab[:, 1:] * (t / 15.0)
    elif name in ("RBF", "local_periodic"):
        key = (name, nt)
        if key not in sqrt_cache:
            ev, U = np.linalg.eigh(latent(name, t))
            sqrt_cache[key] = U * np.sqrt(np.clip(ev, 0, None))
        G = sqrt_cache[key]
        lat = rng.standard_normal((n, nt)) @ G.T
    else:
        raise KeyError(name)
    return lat + np.sqrt(noise + jit) * rng.standard_normal((n, nt))
