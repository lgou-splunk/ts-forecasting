"""Spectral Bhattacharyya rate vs exact finite-n Bhattacharyya coefficients.

For stationary Gaussian processes with spectral densities f_k, f_j (on [-pi, pi], with
gamma(h) = (1/2pi) int f(l) e^{ilh} dl), the per-sample Bhattacharyya distance of n-windows
converges to  B_kj = (1/4pi) int log[ (f_k + f_j) / (2 sqrt(f_k f_j)) ] dl   (Szego-type limit).
Appendix A.4 sign-flip AR (no measurement noise): f_pm = q/|1 -+ r e^{il}|^2  =>  B = 0.5 log(1+r^2),
i.e. BC_n ~ (1+r^2)^{-n/2}: exactly the per-step rate in the document's bound.
"""
import os, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import toeplitz

lam = np.linspace(-np.pi, np.pi, 200001)[:-1]
def ar_spec(phi, q, noise=0.0):
    return q / np.abs(1 - phi * np.exp(1j * lam)) ** 2 + noise
def rbf_spec(ell, noise=0.0, n_alias=50):
    s = 0.0
    for k in range(-n_alias, n_alias + 1):
        w = lam + 2 * np.pi * k
        s = s + np.sqrt(2 * np.pi) * ell * np.exp(-0.5 * (ell * w) ** 2)
    return s + noise
def acov(f, n):
    # gamma(h) = (1/2pi) int f e^{ilh} dl  (Riemann sum on the uniform grid)
    h = np.arange(n)
    return np.array([np.mean(f * np.cos(lam * hh)) for hh in h])
def spectral_rate(fk, fj):
    return np.mean(np.log((fk + fj) / (2 * np.sqrt(fk * fj)))) / 2   # (1/4pi) int = (1/2) mean over grid
def exact_logBC(gk, gj, n):
    Ck, Cj = toeplitz(gk[:n]), toeplitz(gj[:n])
    Cb = 0.5 * (Ck + Cj)
    return -(0.5 * np.linalg.slogdet(Cb)[1] - 0.25 * (np.linalg.slogdet(Ck)[1] + np.linalg.slogdet(Cj)[1]))

r = 0.6; q = 1 - r * r
pairs = {
  "AppA_signflip_AR_r0.6_no_noise": (ar_spec(r, q), ar_spec(-r, q)),
  "AR+0.85_vs_AR-0.85_noise0.1": (ar_spec(0.85, 1 - 0.85**2, 0.1), ar_spec(-0.85, 1 - 0.85**2, 0.1)),
  "white_vs_AR+0.85_noise0.1": (np.full_like(lam, 1.0) + 0.1, ar_spec(0.85, 1 - 0.85**2, 0.1)),
  "AR+0.85_vs_RBF3_noise0.1": (ar_spec(0.85, 1 - 0.85**2, 0.1), rbf_spec(3.0, 0.1)),
}
out = {}
for name, (fk, fj) in pairs.items():
    B = spectral_rate(fk, fj)
    gk, gj = acov(fk, 513), acov(fj, 513)
    rows = []
    for n in [2, 4, 8, 16, 32, 64, 128, 256, 512]:
        lb = exact_logBC(gk, gj, n)
        rows.append(dict(n=n, minus_logBC_over_n=-lb / n, increment_rate=None))
    for i in range(1, len(rows)):
        n0, n1 = rows[i - 1]["n"], rows[i]["n"]
        rows[i]["increment_rate"] = (rows[i]["minus_logBC_over_n"] * n1 - rows[i - 1]["minus_logBC_over_n"] * n0) / (n1 - n0)
    out[name] = dict(spectral_rate=B, finite_n=rows)
    if name.startswith("AppA"):
        out[name]["closed_form_0.5log(1+r^2)"] = 0.5 * np.log(1 + r * r)
print(json.dumps(out, indent=1, default=float))
