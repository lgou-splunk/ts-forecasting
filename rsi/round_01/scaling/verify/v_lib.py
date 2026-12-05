"""Independent verification library for item I4 (scaling).  Written from scratch; does NOT import
the implementer's scaling_lib / ss_lib.

Family A (AR(1)+noise): latent s stationary unit variance, x = s + e, e ~ N(0, r), r = 0.1.
  Algorithm here: sparse-precision (GMRF) algebra instead of a Kalman filter.
    Q_s = tridiagonal precision of s;  B = Q_s + I/r  (tridiagonal SPD, banded Cholesky).
    (Sigma_s + r I)^{-1} = I/r - B^{-1}/r^2               (Woodbury)
    log det(Sigma_s + r I) = -log det Q_s + L log r + log det B
                           = (L-1) log(1-phi^2) + L log r + log det B
    E[s | x] = B^{-1} x / r,   Var(s_L | x) = (B^{-1})_{LL} = 1 / U_{LL}^2  (B = U'U, U upper bidiagonal)
    E[x_{L+h} | x] = phi^h E[s_L | x],  Var = phi^{2h} Var(s_L|x) + 1 - phi^{2h} + r.

Family B (sinusoid a cos(2 pi f t) + b sin(2 pi f t) + e, a,b ~ N(0,1)):
  Algorithm here: NON-centred clock t = 0..L-1 with the full (non-diagonal) 2x2 Gram matrix.
    D = r I + Phi'Phi,  loglik = -1/2 [L log(2 pi r) + log det(D/r) + (x'x - b'D^{-1}b)/r], b = Phi'x
    posterior amplitude mean mu = D^{-1} b, cov = r D^{-1};  future mean Phi_f mu.
  Reference on a uniform frequency grid via zero-padded FFT (b(f) = Re/Im of the DFT).
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded

R = 0.1
M = 8
LOG2PI = np.log(2 * np.pi)
PHI_LO, PHI_HI = -0.95, 0.95
F_LO, F_HI = 1 / 20, 1 / 4


# --------------------------------------------------------------------------------------------
# streaming log-sum-exp mixture (my own implementation)
# --------------------------------------------------------------------------------------------
class Mix:
    def __init__(self, n):
        self.c = np.full(n, -np.inf)     # running max of log weights
        self.z = np.zeros(n)             # sum exp(lw - c)
        self.m1 = np.zeros((n, M))       # sum exp(lw - c) * mean
        self.m2 = np.zeros((n, M))       # sum exp(lw - c) * (var + mean^2)
        self.v = np.zeros((n, M))        # sum exp(lw - c) * var   (within)

    def add(self, lw, mean, var):
        """lw (n,), mean (n,M), var (M,) or (n,M) for ONE node."""
        cn = np.maximum(self.c, lw)
        a = np.exp(self.c - cn)
        b = np.exp(lw - cn)
        self.z = self.z * a + b
        self.m1 = self.m1 * a[:, None] + b[:, None] * mean
        self.m2 = self.m2 * a[:, None] + b[:, None] * (var + mean ** 2)
        self.v = self.v * a[:, None] + b[:, None] * var
        self.c = cn

    def out(self):
        mean = self.m1 / self.z[:, None]
        var = self.m2 / self.z[:, None] - mean ** 2
        within = self.v / self.z[:, None]
        logZ = self.c + np.log(self.z)
        return mean, var, within, logZ


# --------------------------------------------------------------------------------------------
# AR family, GMRF algebra
# --------------------------------------------------------------------------------------------
def ar_sample(L, N, rng):
    phi = rng.uniform(PHI_LO, PHI_HI, N)
    T = L + M
    # exact stationary AR(1) via its MA representation-free recursion, written differently:
    eps = rng.standard_normal((N, T))
    s = np.empty((N, T))
    s[:, 0] = eps[:, 0]
    c = np.sqrt(1 - phi ** 2)
    for t in range(1, T):
        s[:, t] = phi * s[:, t - 1] + c * eps[:, t]
    x = s + np.sqrt(R) * rng.standard_normal((N, T))
    return phi, x[:, :L], x[:, L:]


def ar_node(X, phi, XT=None):
    """Exact log-likelihood (n,), forecast mean (n,M) and variance (M,) for one AR node."""
    n, L = X.shape
    if XT is None:
        XT = np.ascontiguousarray(X.T)
    a = 1.0 / (1.0 - phi ** 2)
    diag = np.full(L, a * (1 + phi ** 2) + 1.0 / R)
    diag[0] = a + 1.0 / R
    diag[-1] = a + 1.0 / R
    off = np.full(L - 1, -a * phi)
    ab = np.zeros((2, L))
    ab[0, 1:] = off
    ab[1, :] = diag
    U = cholesky_banded(ab, lower=False)          # upper form
    logdetB = 2.0 * np.sum(np.log(U[1]))
    Z = cho_solve_banded((U, False), XT / R)      # (L,n) posterior mean of s
    quad = np.einsum("ij,ij->j", XT, XT) / R - np.einsum("ij,ij->j", XT, Z) / R
    logdet = (L - 1) * np.log(1 - phi ** 2) + L * np.log(R) + logdetB
    ll = -0.5 * (L * LOG2PI + logdet + quad)
    h = np.arange(1, M + 1)
    ph = phi ** h
    mean = Z[-1][:, None] * ph[None, :]
    vL = 1.0 / U[1, -1] ** 2
    var = ph ** 2 * vL + (1 - ph ** 2) + R
    return ll, mean, var


def ar_mix(X, nodes, logq):
    XT = np.ascontiguousarray(X.T)
    acc = Mix(X.shape[0])
    for phi, lq in zip(nodes, logq):
        ll, mean, var = ar_node(X, phi, XT)
        acc.add(ll + lq, mean, var)
    return acc.out()


def ar_dense(X, phi, L):
    """Dense reference for testing (small L)."""
    T = L + M
    lag = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    C = phi ** lag + R * np.eye(T)
    Cxx, Cyx = C[:L, :L], C[L:, :L]
    Lc = np.linalg.cholesky(Cxx)
    z = np.linalg.solve(Lc, X.T)
    ll = -0.5 * (L * LOG2PI + 2 * np.log(np.diag(Lc)).sum() + np.sum(z ** 2, 0))
    A = np.linalg.solve(Cxx, Cyx.T).T
    var = np.diag(C[L:, L:] - A @ Cyx.T)
    return ll, X @ A.T, var


# --------------------------------------------------------------------------------------------
# Sinusoid family, non-centred clock, full 2x2 Gram
# --------------------------------------------------------------------------------------------
def sin_sample(L, N, rng):
    f = rng.uniform(F_LO, F_HI, N)
    a = rng.standard_normal(N)
    b = rng.standard_normal(N)
    t = np.arange(L + M)
    ph = 2 * np.pi * f[:, None] * t[None, :]
    x = a[:, None] * np.cos(ph) + b[:, None] * np.sin(ph) + np.sqrt(R) * rng.standard_normal((N, L + M))
    return (f, a, b), x[:, :L], x[:, L:]


def sin_gram_direct(f, L):
    """G11, G12, G22 on t = 0..L-1 (direct sums, vectorised over f)."""
    f = np.atleast_1d(np.asarray(f, float))
    t = np.arange(L)
    out = np.empty((3, f.size))
    for s in range(0, f.size, 4096):
        ph = 2 * np.pi * np.outer(f[s:s + 4096], t)
        c, sn = np.cos(ph), np.sin(ph)
        out[0, s:s + 4096] = np.sum(c * c, 1)
        out[1, s:s + 4096] = np.sum(c * sn, 1)
        out[2, s:s + 4096] = np.sum(sn * sn, 1)
    return out


def sin_nodes_eval(X, f, xx=None, gram=None):
    """For a block of frequency nodes f (G,): loglik (n,G), future means (n,G,M) via mu, variances (G,M)."""
    n, L = X.shape
    f = np.asarray(f, float)
    t = np.arange(L)
    tf = np.arange(L, L + M)
    ph = 2 * np.pi * np.outer(t, f)
    bc = X @ np.cos(ph)
    bs = X @ np.sin(ph)
    if xx is None:
        xx = np.einsum("ij,ij->i", X, X)
    G11, G12, G22 = gram if gram is not None else sin_gram_direct(f, L)
    d11, d12, d22 = R + G11, G12, R + G22
    det = d11 * d22 - d12 ** 2
    i11, i12, i22 = d22 / det, -d12 / det, d11 / det
    mu1 = bc * i11 + bs * i12
    mu2 = bc * i12 + bs * i22
    quad = (xx[:, None] - (bc * mu1 + bs * mu2)) / R
    ll = -0.5 * (L * (LOG2PI + np.log(R)) + np.log(det / R ** 2)[None, :] + quad)
    phf = 2 * np.pi * np.outer(f, tf)
    cf, sf = np.cos(phf), np.sin(phf)                     # (G,M)
    var = R * (cf ** 2 * i11[:, None] + 2 * cf * sf * i12[:, None] + sf ** 2 * i22[:, None]) + R
    return ll, mu1, mu2, cf, sf, var


def sin_mix_nodes(X, nodes, logq, block=None):
    """Mixture over an explicit node list (used for K-banks)."""
    n, L = X.shape
    if block is None:
        block = int(max(32, min(4096, 1.5e6 / n)))
    xx = np.einsum("ij,ij->i", X, X)
    c = np.full(n, -np.inf)
    z = np.zeros(n)
    m1 = np.zeros((n, M))
    m2 = np.zeros((n, M))
    v = np.zeros((n, M))
    for s in range(0, len(nodes), block):
        f = nodes[s:s + block]
        ll, mu1, mu2, cf, sf, var = sin_nodes_eval(X, f, xx)
        lw = ll + logq[s:s + block][None, :]
        cn = np.maximum(c, lw.max(1))
        a = np.exp(c - cn)
        p = np.exp(lw - cn[:, None])
        pm1, pm2 = p * mu1, p * mu2
        mean_contrib = pm1 @ cf + pm2 @ sf
        sq = (pm1 * mu1) @ cf ** 2 + 2 * (pm1 * mu2) @ (cf * sf) + (pm2 * mu2) @ sf ** 2
        pv = p @ var
        z = z * a + p.sum(1)
        m1 = m1 * a[:, None] + mean_contrib
        m2 = m2 * a[:, None] + sq + pv
        v = v * a[:, None] + pv
        c = cn
    mean = m1 / z[:, None]
    return mean, m2 / z[:, None] - mean ** 2, v / z[:, None], c + np.log(z)


def sin_reference_fft(X, nfft, rule="simpson", chunk=8):
    """Reference Bayes predictor by quadrature on the uniform grid f_j = j/nfft over [F_LO, F_HI]
    (nfft must make F_LO*nfft, F_HI*nfft integers with an even number of intervals for Simpson).
    b(f) = (Re, -Im) of the zero-padded DFT.  Returns mean, var, within, logZ."""
    n, L = X.shape
    j0, j1 = int(round(F_LO * nfft)), int(round(F_HI * nfft))
    assert abs(j0 - F_LO * nfft) < 1e-9 and abs(j1 - F_HI * nfft) < 1e-9
    G = j1 - j0 + 1
    f = np.arange(j0, j1 + 1) / nfft
    h = 1.0 / nfft
    if rule == "simpson":
        assert (G - 1) % 2 == 0
        w = np.ones(G)
        w[1:-1:2] = 4
        w[2:-1:2] = 2
        w *= h / 3
    else:
        w = np.full(G, h)
        w[0] = w[-1] = h / 2
    logq = np.log(w / (F_HI - F_LO))
    G11, G12, G22 = sin_gram_closed(f, L)
    d11, d12, d22 = R + G11, G12, R + G22
    det = d11 * d22 - d12 ** 2
    i11, i12, i22 = d22 / det, -d12 / det, d11 / det
    const = -0.5 * (L * (LOG2PI + np.log(R)) + np.log(det / R ** 2)) + logq
    tf = np.arange(L, L + M)
    phf = 2 * np.pi * np.outer(f, tf)
    cf, sf = np.cos(phf), np.sin(phf)
    var_node = R * (cf ** 2 * i11[:, None] + 2 * cf * sf * i12[:, None] + sf ** 2 * i22[:, None]) + R
    out_mean = np.empty((n, M))
    out_var = np.empty((n, M))
    out_within = np.empty((n, M))
    out_logZ = np.empty(n)
    for s in range(0, n, chunk):
        Xc = X[s:s + chunk]
        F = np.fft.rfft(Xc, n=nfft, axis=1)[:, j0:j1 + 1]
        bc = F.real
        bs = -F.imag
        mu1 = bc * i11 + bs * i12
        mu2 = bc * i12 + bs * i22
        xx = np.einsum("ij,ij->i", Xc, Xc)
        lw = const[None, :] - 0.5 * (xx[:, None] - (bc * mu1 + bs * mu2)) / R
        cmax = lw.max(1)
        p = np.exp(lw - cmax[:, None])
        z = p.sum(1)
        pm1, pm2 = p * mu1, p * mu2
        mean = (pm1 @ cf + pm2 @ sf) / z[:, None]
        sq = ((pm1 * mu1) @ cf ** 2 + 2 * (pm1 * mu2) @ (cf * sf) + (pm2 * mu2) @ sf ** 2) / z[:, None]
        within = (p @ var_node) / z[:, None]
        out_mean[s:s + chunk] = mean
        out_var[s:s + chunk] = sq + within - mean ** 2
        out_within[s:s + chunk] = within
        out_logZ[s:s + chunk] = cmax + np.log(z)
    return out_mean, out_var, out_within, out_logZ


def sin_gram_closed(f, L):
    """Closed-form Gram sums on t = 0..L-1 (Dirichlet kernels), vectorised; cross-checked vs direct."""
    w = 2 * np.pi * np.asarray(f, float)
    # sum_t cos(2 w t) and sum_t sin(2 w t), t = 0..L-1
    S_c = np.sin(L * w) * np.cos((L - 1) * w) / np.sin(w)
    S_s = np.sin(L * w) * np.sin((L - 1) * w) / np.sin(w)
    G11 = 0.5 * (L + S_c)
    G22 = 0.5 * (L - S_c)
    G12 = 0.5 * S_s
    return G11, G12, G22


# --------------------------------------------------------------------------------------------
def simpson_grid(lo, hi, G):
    assert (G - 1) % 2 == 0
    x = np.linspace(lo, hi, G)
    h = x[1] - x[0]
    w = np.ones(G)
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    return x, w * h / 3


def midpoint_bank(K, lo, hi):
    e = np.linspace(lo, hi, K + 1)
    return 0.5 * (e[1:] + e[:-1]), np.full(K, -np.log(K))


def crossing_int(Ks, ex, thr):
    """Smallest listed K with ex <= thr for it and all larger listed K (integer, no interpolation),
    and the log-log interpolated crossing (same convention as the implementer)."""
    Ks = np.asarray(Ks, float)
    ex = np.asarray(ex, float)
    o = np.argsort(Ks)
    Ks, ex = Ks[o], ex[o]
    ok = ex <= thr
    if not ok[-1]:
        return np.nan, np.nan
    i = len(Ks) - 1
    while i > 0 and ok[i - 1]:
        i -= 1
    if i == 0:
        return Ks[0], Ks[0]
    k0, k1, e0, e1 = Ks[i - 1], Ks[i], ex[i - 1], ex[i]
    t = (np.log(thr) - np.log(e0)) / (np.log(e1) - np.log(e0))
    return float(Ks[i]), float(np.exp(np.log(k0) + t * (np.log(k1) - np.log(k0))))
