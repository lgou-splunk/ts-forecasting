"""Unit checks of v_lib against dense Gaussian algebra (implementation checks, not proofs)."""
import os, sys, json
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.stats import multivariate_normal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v_lib as V

rng = np.random.default_rng(424242)
out = {}
# AR: GMRF vs dense
for L in (16, 64):
    _, X, _ = V.ar_sample(L, 40, rng)
    e = [0, 0, 0]
    for phi in (-0.949, -0.6, 0.0, 0.3, 0.93):
        ll, m, v = V.ar_node(X, phi)
        lld, md, vd = V.ar_dense(X, phi, L)
        e = [max(e[0], np.abs(ll - lld).max()), max(e[1], np.abs(m - md).max()), max(e[2], np.abs(v - vd).max())]
    out[f"ar_gmrf_vs_dense_L{L}"] = dict(loglik=e[0], mean=e[1], var=e[2])
# SIN: closed Gram vs direct; node eval vs dense covariance
for L in (16, 64):
    f = rng.uniform(V.F_LO, V.F_HI, 7)
    g1 = np.array(V.sin_gram_closed(f, L)); g2 = V.sin_gram_direct(f, L)
    out[f"sin_gram_closed_vs_direct_L{L}"] = float(np.abs(g1 - g2).max())
    _, X, _ = V.sin_sample(L, 30, rng)
    ll, mu1, mu2, cf, sf, var = V.sin_nodes_eval(X, f)
    mean = mu1[:, :, None] * cf[None] + mu2[:, :, None] * sf[None]
    e = [0, 0, 0]
    for j, fj in enumerate(f):
        t = np.arange(L + V.M)
        C = np.cos(2 * np.pi * fj * np.subtract.outer(t, t)) + V.R * np.eye(L + V.M)
        lld = multivariate_normal(np.zeros(L), C[:L, :L]).logpdf(X)
        A = np.linalg.solve(C[:L, :L], C[L:, :L].T).T
        S = C[L:, L:] - A @ C[L:, :L].T
        e = [max(e[0], np.abs(ll[:, j] - lld).max()), max(e[1], np.abs(mean[:, j] - X @ A.T).max()),
             max(e[2], np.abs(var[j] - np.diag(S)).max())]
    out[f"sin_nodes_vs_dense_L{L}"] = dict(loglik=e[0], mean=e[1], var=e[2])
# FFT reference vs explicit-node mixture on the same grid (trapezoid and simpson)
L = 32
_, X, _ = V.sin_sample(L, 20, rng)
nfft = 20 * 400
j0, j1 = int(round(V.F_LO * nfft)), int(round(V.F_HI * nfft))
f = np.arange(j0, j1 + 1) / nfft
for rule in ("simpson", "trap"):
    G = len(f); h = 1 / nfft
    if rule == "simpson":
        w = np.ones(G); w[1:-1:2] = 4; w[2:-1:2] = 2; w *= h / 3
    else:
        w = np.full(G, h); w[0] = w[-1] = h / 2
    a = V.sin_reference_fft(X, nfft, rule=rule)
    b = V.sin_mix_nodes(X, f, np.log(w / (V.F_HI - V.F_LO)))
    out[f"sin_fft_vs_nodes_{rule}"] = [float(np.abs(a[i] - b[i]).max()) for i in range(4)]
# streaming mixture vs one-shot softmax for AR
L = 16
_, X, _ = V.ar_sample(L, 25, rng)
nodes, lq = V.midpoint_bank(9, V.PHI_LO, V.PHI_HI)
mean, var, within, logZ = V.ar_mix(X, nodes, lq)
lls, ms, vs = [], [], []
for p in nodes:
    a, b, c = V.ar_dense(X, p, L); lls.append(a + np.log(1 / 9)); ms.append(b); vs.append(c)
lls = np.stack(lls, 1); w = np.exp(lls - lls.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
ms = np.stack(ms, 1); md = np.einsum('nk,nkh->nh', w, ms)
vd = w @ np.stack(vs) + np.einsum('nk,nkh->nh', w, (ms - md[:, None]) ** 2)
from scipy.special import logsumexp
out["ar_mix_vs_dense"] = dict(mean=float(np.abs(mean - md).max()), var=float(np.abs(var - vd).max()),
                              logZ=float(np.abs(logZ - logsumexp(lls, 1)).max()))
print(json.dumps(out, indent=1, default=float))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v_test_lib.json"), "w"), indent=1, default=float)
