"""Implementation checks for scaling_lib (not proofs): Kalman vs dense, Woodbury vs dense,
Fisher information (exact vs Whittle vs Monte Carlo score variance), sensitivity derivatives."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import numpy as np
from scipy.stats import multivariate_normal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scaling_lib as sl

out = {}
rng = np.random.default_rng(1)

# ---- 1. AR Kalman filter vs dense Gaussian algebra ------------------------------------------
L = 16
phis = np.array([-0.93, -0.4, 0.0, 0.5, 0.94])
_, X, Y = sl.ar_sample(L, 50, rng)
g = sl.ar_gains(phis, L)
ll, mp = sl.ar_filter(X, g)
pw, V = sl.ar_node_moments(g)
err_ll = err_m = err_v = 0.0
for j, phi in enumerate(phis):
    C = sl.ar_dense_cov(phi, L + sl.M)
    Cxx, Cyx, Cyy = C[:L, :L], C[L:, :L], C[L:, L:]
    ll_d = multivariate_normal(np.zeros(L), Cxx).logpdf(X)
    A = np.linalg.solve(Cxx, Cyx.T).T
    S = Cyy - A @ Cyx.T
    m_d = X @ A.T
    m_k = mp[:, j:j + 1] * pw[j][None, :]
    err_ll = max(err_ll, np.max(np.abs(ll[:, j] - ll_d)))
    err_m = max(err_m, np.max(np.abs(m_k - m_d)))
    err_v = max(err_v, np.max(np.abs(V[j] - np.diag(S))))
out["AR_kalman_vs_dense"] = dict(max_abs_loglik=err_ll, max_abs_mean=err_m, max_abs_var=err_v)

# mixture predictor vs dense mixture
nodes, logq = sl.uniform_bank(7, sl.PHI_LO, sl.PHI_HI)
mean_k, var_k, logZ_k = sl.ar_bank_predict(X, nodes, logq)
lls, means, vars_ = [], [], []
for phi in nodes:
    C = sl.ar_dense_cov(phi, L + sl.M)
    Cxx, Cyx, Cyy = C[:L, :L], C[L:, :L], C[L:, L:]
    lls.append(multivariate_normal(np.zeros(L), Cxx).logpdf(X))
    A = np.linalg.solve(Cxx, Cyx.T).T
    means.append(X @ A.T)
    vars_.append(np.diag(Cyy - A @ Cyx.T))
lls = np.stack(lls, 1) + logq[None, :]
w = np.exp(lls - lls.max(1, keepdims=True))
w /= w.sum(1, keepdims=True)
means = np.stack(means, 1)
mean_d = np.einsum("nk,nkh->nh", w, means)
var_d = w @ np.stack(vars_) + np.einsum("nk,nkh->nh", w, (means - mean_d[:, None, :]) ** 2)
out["AR_bank_vs_dense"] = dict(max_abs_mean=float(np.max(np.abs(mean_k - mean_d))),
                               max_abs_var=float(np.max(np.abs(var_k - var_d))))

# block-streaming invariance
mean_b, var_b, logZ_b = sl.ar_bank_predict(X, nodes, logq, block=3)
out["AR_block_streaming_invariance"] = float(max(np.max(np.abs(mean_b - mean_k)), np.max(np.abs(logZ_b - logZ_k))))

# ---- 2. Sinusoid Woodbury vs dense ---------------------------------------------------------------
for L in (16, 64):
    (f, a, b), X, Y = sl.sin_sample(L, 40, rng)
    fn = np.array([0.06, 0.11, 0.1234, 0.2, 0.249])
    llw, mu1, mu2, Cf, Sf, v1, v2 = sl.sin_block(X, fn)
    e_ll = e_m = e_v = 0.0
    for j, fj in enumerate(fn):
        C = sl.sin_dense_cov(fj, L + sl.M, L)
        Cxx, Cyx, Cyy = C[:L, :L], C[L:, :L], C[L:, L:]
        ll_d = multivariate_normal(np.zeros(L), Cxx).logpdf(X)
        A = np.linalg.solve(Cxx, Cyx.T).T
        S = Cyy - A @ Cyx.T
        m_d = X @ A.T
        m_w = mu1[:, j:j + 1] * Cf[j][None, :] + mu2[:, j:j + 1] * Sf[j][None, :]
        Vw = Cf[j] ** 2 * v1[j] + Sf[j] ** 2 * v2[j] + sl.NOISE
        e_ll = max(e_ll, np.max(np.abs(llw[:, j] - ll_d)))
        e_m = max(e_m, np.max(np.abs(m_w - m_d)))
        e_v = max(e_v, np.max(np.abs(Vw - np.diag(S))))
    out[f"SIN_woodbury_vs_dense_L{L}"] = dict(max_abs_loglik=float(e_ll), max_abs_mean=float(e_m),
                                              max_abs_var=float(e_v))
    # gram closed form
    th, _ = sl.sin_clock(L)
    G11, G22 = sl.sin_gram(fn, L)
    G11d = (np.cos(2 * np.pi * np.outer(th, fn)) ** 2).sum(0)
    out[f"SIN_gram_closed_form_L{L}"] = float(np.max(np.abs(G11 - G11d)))
    off = (np.cos(2 * np.pi * np.outer(th, fn)) * np.sin(2 * np.pi * np.outer(th, fn))).sum(0)
    out[f"SIN_gram_offdiag_L{L}"] = float(np.max(np.abs(off)))

# ---- 3. Fisher information checks -----------------------------------------------------------------
# AR: exact vs Whittle; exact vs Monte Carlo variance of the score (finite-difference KF loglik)
fis = {}
for L in (16, 64, 256):
    rows = []
    for phi in (-0.9, 0.0, 0.6, 0.94):
        rows.append(dict(phi=phi, exact=float(sl.ar_fisher_exact(phi, L)),
                         whittle=float(sl.ar_fisher_whittle(phi, L))))
    fis[L] = rows
out["AR_fisher_exact_vs_whittle"] = fis
L = 64
mc = []
for phi in (0.0, 0.6, 0.94):
    phiv, X, _ = sl.ar_sample(L, 20000, np.random.default_rng(7), phi=np.full(20000, phi))
    d = 1e-5
    g2 = sl.ar_gains(np.array([phi - d, phi + d]), L)
    ll2, _ = sl.ar_filter(X, g2)
    score = (ll2[:, 1] - ll2[:, 0]) / (2 * d)
    mc.append(dict(phi=phi, exact=float(sl.ar_fisher_exact(phi, L)), mc_score_var=float(score.var()),
                   mc_se=float(score.var() * np.sqrt(2 / 20000)), mc_score_mean=float(score.mean())))
out["AR_fisher_vs_MC_score_variance_L64_N20000_seed7"] = mc

# Sinusoid: Woodbury Fisher vs dense 0.5 tr(...)
L = 32
fs = np.array([0.07, 0.15, 0.23])
fw = sl.sin_fisher(fs, L)
fd = []
for fi in fs:
    C = sl.sin_dense_cov(fi, L, L)
    d = 1e-6
    dC = (sl.sin_dense_cov(fi + d, L, L) - sl.sin_dense_cov(fi - d, L, L)) / (2 * d)
    Z = np.linalg.solve(C, dC)
    fd.append(0.5 * np.einsum("ij,ji->", Z, Z))
out["SIN_fisher_woodbury_vs_dense_L32"] = dict(woodbury=fw.tolist(), dense=[float(v) for v in fd])

# ---- 4. Sensitivity derivative checks -------------------------------------------------------------
sens = []
for phi in (-0.9, 0.1, 0.8):
    sens.append(dict(phi=phi, analytic=float(sl.ar_sensitivity_analytic(phi, 16)),
                     fd=float(sl.ar_sensitivity(phi, 16))))
out["AR_sensitivity_analytic_vs_fd_L16"] = sens
s1 = sl.sin_sensitivity(np.array([0.1, 0.2]), 64, d=1e-4 / 64)
s2 = sl.sin_sensitivity(np.array([0.1, 0.2]), 64, d=1e-6 / 64)
out["SIN_sensitivity_fd_step_check_L64"] = {"step_1e-4_over_L": s1.tolist(), "step_1e-6_over_L": s2.tolist()}

# ---- 5. grid factor limits --------------------------------------------------------------------------
gf = []
for r in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 30.0):
    G = sl.grid_mean_error_factor(r)
    asym = (8 * np.pi ** 2 / r ** 2) * np.exp(-4 * np.pi ** 2 / r ** 2)
    gf.append(dict(r=r, Ghat=G, quantization_r2_over_12=r * r / 12, small_r_asymptotic=asym))
out["grid_factor"] = gf
print(json.dumps(out, indent=1, default=float))
