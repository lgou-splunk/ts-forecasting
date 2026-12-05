"""Numeric checks of the new propositions stated in the math_part2 report (P1b, P6).

P1b (gate-error certificate, exact experts): for any gate q(x) on the simplex,
    E||g_q - m||^2 <= E[ ||q(x)-w(x)||_1^2 max_k ||m_k(x)-m(x)||^2 ]
                  <= 2 E[ KL(w(x)||q(x)) max_k ||m_k(x)-m(x)||^2 ]           (Pinsker)
    where g_q(x) = sum_k q_k(x) m_k(x).
P6 (zero-mean symmetry): with all mu_k = 0, w(-x) = w(x) and m(-x) = -m(x).
P5b (doc line 480, "zero linear gain does not mean unpredictable"): explicit L = M = 1 example with
    Bbar = 0 (so R_lin = R_0) but R_Bayes < R_0; integrals by adaptive quadrature.

Run:  python c_propositions.py   (seed 20261207; ~20 s)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mechanisms as mech  # noqa: E402
from gmix import GaussMixForecaster, quad_features, softmax_rows  # noqa: E402

L, M, K = mech.L_HIST, mech.M_FUT, len(mech.NAMES)
PI = np.full(K, 1.0 / K)
model = GaussMixForecaster(PI, np.zeros((K, L + M)), np.stack([mech.covariance(n) for n in mech.NAMES]), L)
saved = np.load(HERE.parent.parent / "original" / "artifacts" / "trained_model.npz")
rng = np.random.default_rng(20261207)
X = np.vstack([mech.simulate(n, 30_000, rng)[:, :L] for n in mech.NAMES])   # stratified, pi uniform

w = model.weights(X)
E = model.experts(X)
m = np.einsum("nk,nkm->nm", w, E)
feats, _ = quad_features(X)
q = softmax_rows(feats @ saved["gate"])                       # trained 2023-parameter gate
gq = np.einsum("nk,nkm->nm", q, E)
lhs = ((gq - m) ** 2).sum(1) / M
spread = ((E - m[:, None, :]) ** 2).sum(2).max(1) / M
l1 = np.abs(q - w).sum(1)
kl = (w * (np.log(np.clip(w, 1e-300, None)) - np.log(np.clip(q, 1e-300, None)))).sum(1)
r1 = l1 ** 2 * spread
r2 = 2 * kl * spread
se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
print(f"P1b with the TRAINED gate and exact experts ({len(X)} stratified histories):")
print(f"   E||g_q - m||^2/M                         = {lhs.mean():.6f} +- {se(lhs):.1e}")
print(f"   E[||q-w||_1^2 max_k||m_k-m||^2]/M        = {r1.mean():.6f} +- {se(r1):.1e}   (pointwise bound holds: {np.all(lhs <= r1 + 1e-12)})")
print(f"   2 E[KL(w||q) max_k||m_k-m||^2]/M         = {r2.mean():.6f} +- {se(r2):.1e}   (pointwise bound holds: {np.all(lhs <= r2 + 1e-12)})")
print(f"   E[KL(w||q)] (= population CE excess of the trained gate) = {kl.mean():.5f} +- {se(kl):.1e}")
# full trained student vs exact-expert student: how the student's approximation error splits
aug = np.column_stack((np.ones(len(X)), X))
ex_tr = np.einsum("ni,kih->nkh", aug, saved["experts"])
g_full = np.einsum("nk,nkm->nm", q, ex_tr)
g_wex = np.einsum("nk,nkm->nm", w, ex_tr)
for lab, g in (("trained gate + trained experts", g_full), ("exact gate + trained experts", g_wex),
               ("trained gate + exact experts", gq)):
    v = ((g - m) ** 2).sum(1) / M
    print(f"   E||g - m||^2/M  {lab:32s} = {v.mean():.6f} +- {se(v):.1e}")
d_exp = ((ex_tr - E) ** 2).sum(2)          # n x K
cert = (w * d_exp).sum(1) / M
print(f"   P1 certificate for 'exact gate + trained experts': E[sum_k w_k ||m~_k - m_k||^2]/M = {cert.mean():.6f}"
      f" (closed form sum_k pi_k E[.|Z=k] -> see b_bayes_risk.log for the truncation version)")

print("\nP6 zero-mean symmetry (all mu_k = 0):")
w_neg = model.weights(-X)
m_neg = np.einsum("nk,nkm->nm", w_neg, model.experts(-X))
print(f"   max|w(-x) - w(x)| = {np.max(np.abs(w_neg - w)):.1e};  max|m(-x) + m(x)| = {np.max(np.abs(m_neg + m)):.1e}")

print("\nP5b zero linear gain, positive nonlinear gain (L=M=1, pi=(1/2,1/2), zero means):")
from scipy.integrate import quad
from scipy.stats import norm
C1, C2, B1, B2, D1, D2 = 1.0, 4.0, 0.5, -0.5, 1.0, 1.0
A1, A2 = B1 / C1, B2 / C2
S1, S2 = D1 - B1 ** 2 / C1, D2 - B2 ** 2 / C2
px = lambda x: 0.5 * norm.pdf(x, scale=np.sqrt(C1)) + 0.5 * norm.pdf(x, scale=np.sqrt(C2))
from scipy.special import expit
w1 = lambda x: expit(norm.logpdf(x, scale=np.sqrt(C1)) - norm.logpdf(x, scale=np.sqrt(C2)))   # pi equal
mfun = lambda x: x * (A1 * w1(x) + A2 * (1 - w1(x)))
Em2 = 2 * quad(lambda x: mfun(x) ** 2 * px(x), 0.0, 80.0, epsabs=1e-14, epsrel=1e-12, limit=200)[0]   # even integrand
R0 = 0.5 * (D1 + D2)
Bbar, Cbar = 0.5 * (B1 + B2), 0.5 * (C1 + C2)
Rlin = R0 - Bbar ** 2 / Cbar
Ror = 0.5 * (S1 + S2)
print(f"   Bbar = {Bbar}; R_0 = {R0:.6f}; R_lin = {Rlin:.6f}; R_Bayes = R_0 - E[m(x)^2] = {R0 - Em2:.6f}; "
      f"R_oracle = {Ror:.6f}")
