"""Sanity checks for common.py (run first). Seed 7001.

Checks: (1) my kernels reproduce the prototype bank covariances; (2) the
location-scale steelman is exactly equivariant; (3) seasonal naive / local AR
index logic on hand-made series; (4) Gaussian conditional mean of a fixed
component equals the bank expert.
"""
import numpy as np
from common import (get_bank, k_ar, k_cos, k_trend, noise, LAG, T, L, M,
                    ls_equivariant, pred_seasonal, pred_local_ar, pred_drift,
                    bank_linear, component)

bank, pi = get_bank()
rng = np.random.default_rng(7001)

# (1) kernels
recon = {
    "white": np.eye(len(T)),
    "AR_positive_OU": k_ar(0.85),
    "AR_negative": k_ar(-0.85),
    "periodic": k_cos(8),
    "local_periodic": k_cos(8) * np.exp(-LAG ** 2 / (2 * 12.0 ** 2)),
    "RBF": np.exp(-LAG ** 2 / (2 * 3.0 ** 2)),
    "linear_trend": k_trend(),
}
for it in bank:
    err = np.abs(recon[it["name"]] + noise() + 1e-10 * np.eye(len(T)) - it["covariance"]).max()
    print(f"kernel {it['name']:15s} max|diff| = {err:.2e}")
    assert err < 1e-12

# (2) equivariance of steelman
X = rng.normal(size=(50, L)).cumsum(1)
m0, _ = ls_equivariant(X, bank, pi)
alpha, beta = 3.7, -12.5
m1, _ = ls_equivariant(alpha * X + beta, bank, pi)
eq_err = np.abs(m1 - (alpha * m0 + beta)).max()
print(f"LS-equivariance max error = {eq_err:.2e}")
assert eq_err < 1e-9

# (3) seasonal naive and local AR on hand-made series
x = np.arange(L, dtype=float)[None, :]            # 0..15
print("seasonal s=8 :", pred_seasonal(x, 8)[0])   # expect 8..15
print("seasonal s=7 :", pred_seasonal(x, 7)[0])   # expect 9..15, 9
print("seasonal s=12:", pred_seasonal(x, 12)[0])  # expect 4..11
assert np.allclose(pred_seasonal(x, 8)[0], np.arange(8, 16))
assert np.allclose(pred_seasonal(x, 7)[0], [9, 10, 11, 12, 13, 14, 15, 9])
assert np.allclose(pred_seasonal(x, 12)[0], np.arange(4, 12))
ar_line = pred_local_ar(x, 1)[0]                   # exact line: x_t = 1 + x_{t-1}
print("local AR(1) on a line:", np.round(ar_line, 6))
assert np.allclose(ar_line, np.arange(16, 24), atol=1e-5)
geo = (0.9 ** np.arange(L))[None, :] * 5.0
ar_geo = pred_local_ar(geo, 2)[0]
assert np.allclose(ar_geo, 5.0 * 0.9 ** np.arange(L, L + M), atol=1e-5)
assert np.allclose(pred_drift(x)[0], np.arange(16, 24))
print("local AR(2) on geometric decay and drift on a line: OK")

# (4) component() reproduces bank experts
for it in bank:
    c = component(it["covariance"])
    assert np.abs(c["A"] - it["A"]).max() < 1e-10
A_lin, cov = bank_linear(bank, pi)
print("bank-linear A shape", A_lin.shape, "R0 =", np.trace(cov[L:, L:]) / M,
      "Rlin =", np.trace(cov[L:, L:] - A_lin @ cov[L:, :L].T) / M)
print("ALL SANITY CHECKS PASSED")
