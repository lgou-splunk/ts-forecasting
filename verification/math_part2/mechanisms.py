"""Independent construction of the 7 prototype mechanisms (math_part2 verification).

Two independent routes, neither of which uses the prototype's pattern_bank:
  * simulate(name, n, rng): GENERATIVE simulation (recursions, random coefficients,
    process convolution of white noise) + N(0, noise) measurement noise;
  * latent_covariance(name): covariance derived from the generative definition
    (as T T^T of the generating linear map where one exists, else the kernel that the
    construction integrates to).

Time grid: t = -15..8 (history t <= 0: 16 points; future t = 1..8: 8 points).
"""
import numpy as np

T_GRID = np.arange(-15, 9, dtype=float)
L_HIST, M_FUT = 16, 8
NOISE = 0.1
JITTER = 1e-10
NAMES = ["white", "AR_positive_OU", "AR_negative", "periodic", "local_periodic", "RBF", "linear_trend"]
PERIOD = 8.0
OMEGA = 2 * np.pi / PERIOD
AR_PHI = {"AR_positive_OU": 0.85, "AR_negative": -0.85}
RBF_ELL = 3.0
LP_ELL = 12.0
TREND_VAR = (0.6, 0.4)      # intercept variance, slope variance
TREND_SCALE = 15.0          # ts = t / 15

# process-convolution grids (spacing h, half-width W = 7 ell beyond the time range)
PC_SPACING = {RBF_ELL: 0.5, LP_ELL: 1.0}


def ar_map(phi, n):
    """s = T eta for s_0 = eta_0 (stationary, unit variance), s_i = phi s_{i-1} + sqrt(1-phi^2) eta_i."""
    T = np.zeros((n, n))
    T[0, 0] = 1.0
    for i in range(1, n):
        T[i] = phi * T[i - 1]
        T[i, i] = np.sqrt(1 - phi ** 2)
    return T


def pc_map(t, ell, h=None, width=7.0):
    """Process-convolution map G (len(t) x n_grid): f(t) = sum_j g(t-u_j) sqrt(h) xi_j,
    g(u) = c exp(-u^2/ell^2), c^2 = sqrt(2/pi)/ell  ->  Cov f = G G^T ~ exp(-(t-s)^2/(2 ell^2))."""
    h = PC_SPACING.get(ell, 0.5) if h is None else h
    u = np.arange(t.min() - width * ell, t.max() + width * ell + h / 2, h)
    c = np.sqrt(np.sqrt(2 / np.pi) / ell)
    return c * np.exp(-((t[:, None] - u[None, :]) ** 2) / ell ** 2) * np.sqrt(h)


def rbf_kernel(t, ell):
    d = t[:, None] - t[None, :]
    return np.exp(-d ** 2 / (2 * ell ** 2))


def latent_covariance(name, t=T_GRID):
    n = len(t)
    if name == "white":
        return np.eye(n)
    if name in AR_PHI:
        T = ar_map(AR_PHI[name], n)
        return T @ T.T
    if name == "periodic":
        F = np.column_stack((np.cos(OMEGA * t), np.sin(OMEGA * t)))
        return F @ F.T
    if name == "local_periodic":
        # amplitude-modulated carrier a(t) cos(wt) + b(t) sin(wt), a, b iid GP(RBF ell=12)
        k = rbf_kernel(t, LP_ELL)
        return k * (np.outer(np.cos(OMEGA * t), np.cos(OMEGA * t)) + np.outer(np.sin(OMEGA * t), np.sin(OMEGA * t)))
    if name == "RBF":
        return rbf_kernel(t, RBF_ELL)
    if name == "linear_trend":
        F = np.column_stack((np.ones(n), t / TREND_SCALE))
        return F @ np.diag(TREND_VAR) @ F.T
    raise KeyError(name)


def covariance(name, noise=NOISE, jitter=JITTER, t=T_GRID):
    return latent_covariance(name, t) + (noise + jitter) * np.eye(len(t))


def simulate(name, n, rng, noise=NOISE, jitter=JITTER, t=T_GRID, history_only=False):
    """Generative simulation of n independent windows (rows)."""
    tt = t[:L_HIST] if history_only else t
    nt = len(tt)
    if name == "white":
        lat = rng.standard_normal((n, nt))
    elif name in AR_PHI:
        phi = AR_PHI[name]
        lat = np.empty((n, nt))
        lat[:, 0] = rng.standard_normal(n)                 # stationary initialization
        innov = np.sqrt(1 - phi ** 2)
        for i in range(1, nt):
            lat[:, i] = phi * lat[:, i - 1] + innov * rng.standard_normal(n)
    elif name == "periodic":
        a, b = rng.standard_normal((2, n, 1))
        lat = a * np.cos(OMEGA * tt) + b * np.sin(OMEGA * tt)
    elif name == "linear_trend":
        a = rng.standard_normal((n, 1)) * np.sqrt(TREND_VAR[0])
        b = rng.standard_normal((n, 1)) * np.sqrt(TREND_VAR[1])
        lat = a + b * (tt / TREND_SCALE)
    elif name == "RBF":
        G = pc_map(tt, RBF_ELL)
        lat = rng.standard_normal((n, G.shape[1])) @ G.T
    elif name == "local_periodic":
        G = pc_map(tt, LP_ELL)
        amp_a = rng.standard_normal((n, G.shape[1])) @ G.T
        amp_b = rng.standard_normal((n, G.shape[1])) @ G.T
        lat = amp_a * np.cos(OMEGA * tt) + amp_b * np.sin(OMEGA * tt)
    else:
        raise KeyError(name)
    return lat + np.sqrt(noise + jitter) * rng.standard_normal((n, nt))


def discretized_covariance(name, t=T_GRID):
    """Exact covariance of the *discretized* simulator (only differs for RBF / local_periodic)."""
    if name == "RBF":
        G = pc_map(t, RBF_ELL)
        return G @ G.T
    if name == "local_periodic":
        G = pc_map(t, LP_ELL)
        k = G @ G.T
        return k * (np.outer(np.cos(OMEGA * t), np.cos(OMEGA * t)) + np.outer(np.sin(OMEGA * t), np.sin(OMEGA * t)))
    return latent_covariance(name, t)
