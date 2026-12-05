"""Library for item I4 (scaling): continuous-parameter priors, K-node banks, Fisher information,
predictive sensitivity, and the quadrature/quantization theory of bank excess risk.

Families (observation noise variance r = 0.1, horizon M = 8):
  A  AR(1) latent with unit stationary variance, phi ~ U(-0.95, 0.95):
        s_1 ~ N(0,1), s_{t+1} = phi s_t + sqrt(1-phi^2) eta_t,  x_t = s_t + eps_t.
  B  sinusoid  a cos(2 pi f tau) + b sin(2 pi f tau) + eps,  a, b ~ N(0,1),  f ~ U(1/20, 1/4).
     (stationary in tau, so the time origin is irrelevant; we use the centred history clock
      tau = t - (L-1)/2, t = 0..L+M-1, which makes the 2x2 Gram matrix exactly diagonal.)

A "bank" is a finite set of parameter nodes theta_g with log-weights log q_g (prior mass or
quadrature weight x prior density).  The predictive mean of a bank is
      m(x) = sum_g w_g(x) m_g(x),   w_g propto q_g p(x | theta_g),
so a K-node bank with q_g = 1/K at equal-width midpoints IS the midpoint quadrature rule for
the continuous-prior Bayes predictor; the reference is a high-order composite Gauss-Legendre rule.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp

NOISE = 0.1
M = 8
LOG2PI = np.log(2 * np.pi)
PHI_LO, PHI_HI = -0.95, 0.95
F_LO, F_HI = 1 / 20, 1 / 4


# ================================================================================================
# Quadrature helpers
# ================================================================================================
def composite_gl(edges, n):
    """Composite Gauss-Legendre rule with n nodes on each panel [edges[i], edges[i+1]]."""
    x, w = np.polynomial.legendre.leggauss(n)
    a, b = edges[:-1], edges[1:]
    nodes = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * x[None, :]
    weights = 0.5 * (b - a)[:, None] * w[None, :]
    return nodes.ravel(), weights.ravel()


def equal_mass_edges(grid, density, K, lo, hi):
    """Cell edges splitting [lo,hi] into K cells of equal mass of `density` (tabulated on grid)."""
    d = np.maximum(density, 1e-300)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]) * np.diff(grid))])
    cum /= cum[-1]
    targets = np.linspace(0, 1, K + 1)
    edges = np.interp(targets, cum, grid)
    edges[0], edges[-1] = lo, hi
    return edges


def cell_bank(edges, lo, hi):
    """Nodes at cell midpoints, log-weights = log(prior mass of cell) under the uniform prior."""
    nodes = 0.5 * (edges[1:] + edges[:-1])
    logq = np.log(np.diff(edges) / (hi - lo))
    return nodes, logq


def uniform_bank(K, lo, hi):
    edges = np.linspace(lo, hi, K + 1)
    return cell_bank(edges, lo, hi)


# ================================================================================================
# Streaming mixture accumulator (log-sum-exp over node blocks)
# ================================================================================================
class MixAcc:
    """Accumulates sum_g exp(logw_g) * [1, m_g, E(y^2|g)] over node blocks without storing all nodes."""

    def __init__(self, n, M_=M):
        self.mx = np.full(n, -np.inf)
        self.s0 = np.zeros(n)
        self.s1 = np.zeros((n, M_))
        self.s2 = np.zeros((n, M_))

    def add(self, logw, moments_fn):
        """logw: (n, G) ; moments_fn(p) -> (sum_g p m_g, sum_g p E[y^2]_g[, sum_g p V_g]), each (n, M)."""
        bmx = logw.max(axis=1)
        new = np.maximum(self.mx, bmx)
        sc = np.exp(self.mx - new)          # exp(-inf) = 0 on first block
        p = np.exp(logw - new[:, None])
        mom = moments_fn(p)
        m1, m2 = mom[0], mom[1]
        self.s0 = self.s0 * sc + p.sum(axis=1)
        self.s1 = self.s1 * sc[:, None] + m1
        self.s2 = self.s2 * sc[:, None] + m2
        if len(mom) > 2:
            if not hasattr(self, "s3"):
                self.s3 = np.zeros_like(self.s1)
            self.s3 = self.s3 * sc[:, None] + mom[2]
        self.mx = new

    def within(self):
        """sum_g w_g V_g (posterior average of the node predictive variances), if accumulated."""
        return self.s3 / self.s0[:, None]

    def result(self):
        mean = self.s1 / self.s0[:, None]
        var = self.s2 / self.s0[:, None] - mean ** 2
        logZ = self.mx + np.log(self.s0)
        return mean, var, logZ


# ================================================================================================
# Family A: AR(1) + noise
# ================================================================================================
def ar_sample(L, N, rng, phi=None):
    if phi is None:
        phi = rng.uniform(PHI_LO, PHI_HI, size=N)
    T = L + M
    s = np.empty((N, T))
    s[:, 0] = rng.standard_normal(N)
    q = np.sqrt(1 - phi ** 2)
    eta = rng.standard_normal((N, T))
    for t in range(1, T):
        s[:, t] = phi * s[:, t - 1] + q * eta[:, t]
    x = s + np.sqrt(NOISE) * rng.standard_normal((N, T))
    return phi, x[:, :L], x[:, L:]


def ar_gains(phi, L):
    """History-independent Kalman quantities for nodes phi (G,): gains k_t, 1/S_t, sum log S_t, P_{L|L}."""
    phi = np.asarray(phi, float)
    G = phi.size
    P = np.ones(G)
    k = np.empty((L, G))
    invS = np.empty((L, G))
    sumlogS = np.zeros(G)
    Pf = None
    for t in range(L):
        S = P + NOISE
        k[t] = P / S
        invS[t] = 1.0 / S
        sumlogS += np.log(S)
        Pf = P * NOISE / S
        P = phi ** 2 * Pf + (1 - phi ** 2)
    return dict(phi=phi, k=k, invS=invS, sumlogS=sumlogS, PfL=Pf)


def ar_filter(X, g):
    """Run the Kalman filters of all nodes on histories X (n, L).
    Returns loglik (n,G) and the one-step predictive mean m_{L+1|L} (n,G)."""
    phi, k, invS = g["phi"], g["k"], g["invS"]
    n, L = X.shape
    G = phi.size
    mpred = np.zeros((n, G))
    quad = np.zeros((n, G))
    e = np.empty((n, G))
    tmp = np.empty((n, G))
    phik = phi[None, :] * k
    for t in range(L):
        np.subtract(X[:, t:t + 1], mpred, out=e)
        np.multiply(e, e, out=tmp)
        tmp *= invS[t]
        quad += tmp
        mpred *= phi
        e *= phik[t]
        mpred += e
    loglik = -0.5 * (quad + g["sumlogS"] + L * LOG2PI)
    return loglik, mpred


def ar_node_moments(g):
    """phi^(h-1) (G,M) multiplier for the forecast, and per-node predictive variance V (G,M)."""
    phi = g["phi"]
    h = np.arange(1, M + 1)
    pw = phi[:, None] ** (h[None, :] - 1)          # E[x_{L+h}] = phi^(h-1) m_{L+1|L}
    p2h = phi[:, None] ** (2 * h[None, :])
    V = p2h * g["PfL"][:, None] + (1 - p2h) + NOISE
    return pw, V


def ar_bank_predict(X, nodes, logq, block=None, L=None):
    """Mixture predictive mean/variance/log-marginal for histories X under a node bank."""
    n, L = X.shape
    acc = MixAcc(n)
    G = len(nodes)
    block = block or G
    for s in range(0, G, block):
        sl = slice(s, min(G, s + block))
        g = ar_gains(nodes[sl], L)
        ll, mp = ar_filter(X, g)
        pw, V = ar_node_moments(g)
        logw = ll + logq[sl][None, :]

        def mom(p, mp=mp, pw=pw, V=V):
            pm = p * mp
            m1 = pm @ pw
            m2 = p @ V + (pm * mp) @ (pw ** 2)
            return m1, m2
        acc.add(logw, mom)
    return acc.result()


def ar_dense_cov(phi, T):
    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    return phi ** lag + NOISE * np.eye(T)


def ar_dense_cov_dphi(phi, T):
    lag = np.abs(np.arange(T)[:, None] - np.arange(T)[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(lag > 0, lag * phi ** np.maximum(lag - 1, 0), 0.0)
    return d


def ar_fisher_exact(phi, L):
    """Exact Fisher information of an L-window for phi: 0.5 tr(C^-1 dC C^-1 dC)."""
    C = ar_dense_cov(phi, L)
    dC = ar_dense_cov_dphi(phi, L)
    Z = np.linalg.solve(C, dC)
    return 0.5 * np.einsum("ij,ji->", Z, Z)


def ar_fisher_whittle(phi, L, nlam=4096):
    """Whittle approximation L*(1/4pi) int (d_phi log f)^2 dlambda; f = (1-phi^2)/|1-phi e^il|^2 + r."""
    lam = (np.arange(nlam) + 0.5) * 2 * np.pi / nlam - np.pi
    c = np.cos(lam)
    den = 1 - 2 * phi * c + phi ** 2
    fs = (1 - phi ** 2) / den
    dfs = (-2 * phi * den - (1 - phi ** 2) * (-2 * c + 2 * phi)) / den ** 2
    f = fs + NOISE
    return L * 0.5 * np.mean((dfs / f) ** 2)


def ar_expert(phi, L):
    """A (M,L): E[y | x, phi] = A x, and conditional covariance S (M,M), dense."""
    T = L + M
    C = ar_dense_cov(phi, T)
    Cxx, Cyx = C[:L, :L], C[L:, :L]
    A = np.linalg.solve(Cxx, Cyx.T).T
    return A, C


def ar_sensitivity(phi, L, d=1e-5):
    """s_L(phi) = E_{x|phi} ||d/dphi (A_phi x)||^2 / M = tr(dA C_xx dA')/M (central differences)."""
    Ap, _ = ar_expert(phi + d, L)
    Am, _ = ar_expert(phi - d, L)
    A0, C = ar_expert(phi, L)
    dA = (Ap - Am) / (2 * d)
    Cxx = C[:L, :L]
    return np.einsum("ij,jk,ik->", dA, Cxx, dA) / M


def ar_sensitivity_analytic(phi, L):
    T = L + M
    C = ar_dense_cov(phi, T)
    dC = ar_dense_cov_dphi(phi, T)
    Cxx, Cyx = C[:L, :L], C[L:, :L]
    dCxx, dCyx = dC[:L, :L], dC[L:, :L]
    A = np.linalg.solve(Cxx, Cyx.T).T
    dA = np.linalg.solve(Cxx, (dCyx - A @ dCxx).T).T
    return np.einsum("ij,jk,ik->", dA, Cxx, dA) / M


# ================================================================================================
# Family B: sinusoid with Gaussian amplitudes + noise
# ================================================================================================
def sin_clock(L):
    tau = np.arange(L + M) - (L - 1) / 2.0
    return tau[:L], tau[L:]


def sin_sample(L, N, rng):
    f = rng.uniform(F_LO, F_HI, size=N)
    a = rng.standard_normal(N)
    b = rng.standard_normal(N)
    tau = np.arange(L + M) - (L - 1) / 2.0
    w = 2 * np.pi * f
    sig = a[:, None] * np.cos(w[:, None] * tau[None, :]) + b[:, None] * np.sin(w[:, None] * tau[None, :])
    x = sig + np.sqrt(NOISE) * rng.standard_normal((N, L + M))
    return (f, a, b), x[:, :L], x[:, L:]


def sin_gram(f, L):
    """Diagonal Gram entries G11 = sum cos^2, G22 = sum sin^2 on the centred clock (closed form)."""
    w = 2 * np.pi * np.asarray(f, float)
    D = np.sin(L * w) / np.sin(w)                 # sum_tau cos(2 w tau) on symmetric tau
    return 0.5 * (L + D), 0.5 * (L - D)


def sin_block(X, f, xx=None):
    """Per-node log-likelihood (n,G), posterior amplitude means mu1, mu2 (n,G),
    and future basis (G,M) cos/sin plus posterior amplitude variances v1, v2 (G,)."""
    n, L = X.shape
    th, tf = sin_clock(L)
    w = 2 * np.pi * np.asarray(f, float)
    Cm = np.cos(np.outer(th, w))
    Sm = np.sin(np.outer(th, w))
    G11, G22 = sin_gram(f, L)
    d1 = NOISE + G11
    d2 = NOISE + G22
    cx = X @ Cm
    sx = X @ Sm
    if xx is None:
        xx = np.einsum("ij,ij->i", X, X)
    loglik = (-0.5 * (L * (LOG2PI + np.log(NOISE)) + np.log(d1 * d2 / NOISE ** 2))[None, :]
              - 0.5 * (xx[:, None] - cx ** 2 / d1[None, :] - sx ** 2 / d2[None, :]) / NOISE)
    mu1 = cx / d1[None, :]
    mu2 = sx / d2[None, :]
    Cf = np.cos(np.outer(w, tf))
    Sf = np.sin(np.outer(w, tf))
    v1 = NOISE / d1                                 # posterior var of a given f
    v2 = NOISE / d2
    return loglik, mu1, mu2, Cf, Sf, v1, v2


def sin_bank_predict(X, nodes, logq, block=20000):
    n, L = X.shape
    acc = MixAcc(n)
    xx = np.einsum("ij,ij->i", X, X)
    G = len(nodes)
    for s in range(0, G, block):
        sl = slice(s, min(G, s + block))
        ll, mu1, mu2, Cf, Sf, v1, v2 = sin_block(X, nodes[sl], xx)
        logw = ll + logq[sl][None, :]
        V = Cf ** 2 * v1[:, None] + Sf ** 2 * v2[:, None] + NOISE     # (G,M)

        def mom(p, mu1=mu1, mu2=mu2, Cf=Cf, Sf=Sf, V=V):
            pm1 = p * mu1
            pm2 = p * mu2
            m1 = pm1 @ Cf + pm2 @ Sf
            m2 = p @ V + (pm1 * mu1) @ (Cf ** 2) + 2 * (pm1 * mu2) @ (Cf * Sf) + (pm2 * mu2) @ (Sf ** 2)
            return m1, m2
        acc.add(logw, mom)
    return acc.result()


def sin_dense_cov(f, T, L):
    tau = np.arange(T) - (L - 1) / 2.0
    w = 2 * np.pi * f
    return np.cos(w * (tau[:, None] - tau[None, :])) + NOISE * np.eye(T)


def sin_fisher(f, L):
    """Exact Fisher information for f of the marginal (amplitude-integrated) L-window, O(L) via
    Woodbury: C = Phi Phi' + rI, dC = U V' with U=[dPhi, Phi], V=[Phi, dPhi];
    I = 0.5 tr((V'C^-1U)^2)."""
    f = np.atleast_1d(np.asarray(f, float))
    th, _ = sin_clock(L)
    out = np.empty(f.size)
    for i, fi in enumerate(f):
        w = 2 * np.pi * fi
        c, s = np.cos(w * th), np.sin(w * th)
        Phi = np.stack([c, s], 1)
        dPhi = 2 * np.pi * th[:, None] * np.stack([-s, c], 1)
        Gm = Phi.T @ Phi
        Dinv = np.linalg.inv(NOISE * np.eye(2) + Gm)
        U = np.concatenate([dPhi, Phi], 1)
        V = np.concatenate([Phi, dPhi], 1)
        VU = V.T @ U
        VP = V.T @ Phi
        PU = Phi.T @ U
        Q = (VU - VP @ Dinv @ PU) / NOISE
        out[i] = 0.5 * np.trace(Q @ Q)
    return out


def sin_expert(f, L):
    th, tf = sin_clock(L)
    w = 2 * np.pi * f
    Phi = np.stack([np.cos(w * th), np.sin(w * th)], 1)
    Phf = np.stack([np.cos(w * tf), np.sin(w * tf)], 1)
    D = NOISE * np.eye(2) + Phi.T @ Phi
    return Phf @ np.linalg.solve(D, Phi.T), Phi


def sin_sensitivity(f, L, d=None):
    """s_L(f) = tr(dA C dA')/M with C = Phi Phi' + rI; central differences in f."""
    f = np.atleast_1d(np.asarray(f, float))
    if d is None:
        d = 1e-4 / L
    out = np.empty(f.size)
    for i, fi in enumerate(f):
        Ap, _ = sin_expert(fi + d, L)
        Am, _ = sin_expert(fi - d, L)
        dA = (Ap - Am) / (2 * d)
        _, Phi = sin_expert(fi, L)
        dAP = dA @ Phi
        out[i] = (np.sum(dAP ** 2) + NOISE * np.sum(dA ** 2)) / M
    return out


# ================================================================================================
# Quadrature/quantization theory for the posterior mean on a uniform grid
# ================================================================================================
def grid_mean_error_factor(r, nu=257, kmax=None):
    """Ghat(r) = E_u[(theta_tilde - theta_hat)^2] / sigma^2 for a Gaussian likelihood of sd sigma,
    flat prior, nodes on a uniform grid of spacing h = r sigma with random offset u ~ U(0,1).
    Limits: Ghat -> r^2/12 (nearest-node quantization) as r -> inf; ~ (8 pi^2/r^2) exp(-4 pi^2/r^2)
    (super-exponential quadrature regime) as r -> 0."""
    r = float(r)
    if kmax is None:
        kmax = int(np.ceil(12.0 / r)) + 3
    u = (np.arange(nu) + 0.5) / nu
    k = np.arange(-kmax, kmax + 1)
    z = (k[None, :] - u[:, None]) * r            # node positions in sigma units relative to theta_hat
    lw = -0.5 * z ** 2
    lw -= lw.max(axis=1, keepdims=True)
    w = np.exp(lw)
    delta = (w * z).sum(1) / w.sum(1)
    return float(np.mean(delta ** 2))


def first_crossing(K_list, excess, thr):
    """Smallest K in the list such that excess <= thr for this and all larger listed K.
    Log-log interpolation to the crossing from the bracketing pair. Returns (K_interp, K_listed)."""
    K = np.asarray(K_list, float)
    e = np.asarray(excess, float)
    order = np.argsort(K)
    K, e = K[order], e[order]
    ok = e <= thr
    if not ok[-1]:
        return np.nan, np.nan
    idx = len(K) - 1
    while idx > 0 and ok[idx - 1]:
        idx -= 1
    if idx == 0:
        return K[0], K[0]
    k0, k1, e0, e1 = K[idx - 1], K[idx], e[idx - 1], e[idx]
    if e1 <= 0 or e0 <= 0:
        return k1, k1
    t = (np.log(thr) - np.log(e0)) / (np.log(e1) - np.log(e0))
    return float(np.exp(np.log(k0) + t * (np.log(k1) - np.log(k0)))), float(k1)


# ================================================================================================
# Node-block-outer prediction (basis computed once per node block, reused across history chunks)
# ================================================================================================
def _ar_block_fn(nodes, L):
    g = ar_gains(nodes, L)
    pw, V = ar_node_moments(g)

    def fn(Xc, logq):
        ll, mp = ar_filter(Xc, g)

        def mom(p):
            pm = p * mp
            pv = p @ V
            return pm @ pw, pv + (pm * mp) @ (pw ** 2), pv
        return ll + logq[None, :], mom
    return fn


def _sin_block_fn(nodes, L):
    th, tf = sin_clock(L)
    w = 2 * np.pi * np.asarray(nodes, float)
    Cm = np.cos(np.outer(th, w))
    Sm = np.sin(np.outer(th, w))
    G11, G22 = sin_gram(nodes, L)
    d1 = NOISE + G11
    d2 = NOISE + G22
    const = -0.5 * (L * (LOG2PI + np.log(NOISE)) + np.log(d1 * d2 / NOISE ** 2))
    Cf = np.cos(np.outer(w, tf))
    Sf = np.sin(np.outer(w, tf))
    V = Cf ** 2 * (NOISE / d1)[:, None] + Sf ** 2 * (NOISE / d2)[:, None] + NOISE
    C2, S2, CS = Cf ** 2, Sf ** 2, 2 * Cf * Sf

    def fn(Xc, logq):
        xx = np.einsum("ij,ij->i", Xc, Xc)
        cx = Xc @ Cm
        sx = Xc @ Sm
        mu1 = cx / d1[None, :]
        mu2 = sx / d2[None, :]
        ll = const[None, :] - 0.5 * (xx[:, None] - cx * mu1 - sx * mu2) / NOISE

        def mom(p):
            pm1 = p * mu1
            pm2 = p * mu2
            m1 = pm1 @ Cf + pm2 @ Sf
            pv = p @ V
            m2 = pv + (pm1 * mu1) @ C2 + (pm1 * mu2) @ CS + (pm2 * mu2) @ S2
            return m1, m2, pv
        return ll + logq[None, :], mom
    return fn


def bank_predict(family, X, nodes, logq, max_elems=3_000_000, node_block=None, return_within=False):
    n, L = X.shape
    G = len(nodes)
    if node_block is None:
        node_block = int(min(40000, max(2000, 1e7 / L))) if family == "sin" else 8000
    gb = min(G, node_block)
    nc = max(1, min(n, max_elems // gb))
    chunks = [slice(s, min(n, s + nc)) for s in range(0, n, nc)]
    accs = [MixAcc(c.stop - c.start) for c in chunks]
    maker = _ar_block_fn if family == "ar" else _sin_block_fn
    for s in range(0, G, gb):
        sl_ = slice(s, min(G, s + gb))
        fn = maker(nodes[sl_], L)
        lq = logq[sl_]
        for c, acc in zip(chunks, accs):
            logw, mom = fn(X[c], lq)
            acc.add(logw, mom)
    outs = [a.result() for a in accs]
    res = tuple(np.concatenate([o[i] for o in outs]) for i in range(3))
    if return_within:
        res = res + (np.concatenate([a.within() for a in accs]),)
    return res
