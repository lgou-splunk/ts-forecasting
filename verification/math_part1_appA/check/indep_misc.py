"""Adversarial check (math_part1_appA): miscellaneous independent checks.

 (a) A.4 for general n, symbolically in r (sympy): with Pbar = (P+ + P-)/2,
        A_n^4 = det P+ det P- / det(Pbar)^2 = q^2 (1+r^2)^{-2(n-1)}  (i.e. A_n = sqrt(q)(1+r^2)^{-(n-1)/2}),   (Pbar^{-1})_{nn} = q,
     for n = 1..12 (exact rational functions of r; q = 1 - r^2).
 (b) psi(s) = E sech(sZ) bounds used by the verifier's 'proved' two-sided bound (finding 17 / NP2):
        2 phi(1) gd(1) / max(1, s) <= psi(s) <= min(1, sqrt(pi/2)/s).
     The verifier only checked these on a 3001-point grid.  Analytic proof (ours):
       upper: psi <= 1 since sech <= 1; for s > 0, psi(s) = (1/s) int sech(u) phi(u/s) du <= phi(0) pi / s = sqrt(pi/2)/s.
       lower: s >= 1: psi(s) >= (1/s) int_{-1}^{1} sech(u) phi(u/s) du >= (phi(1)/s) 2 gd(1), gd(1) = int_0^1 sech = 2 atan(tanh(1/2));
              0 <= s < 1: psi(s) >= psi(1) (sech(s|z|) is non-increasing in s) >= 2 phi(1) gd(1).
     Here: the constant, and a numerical spot check at 4,000 random s (fresh seed) by quad.
 (c) A6 caveat (finding 07): 'R*_h = q(1-a^{2h})/(1-a^2)' needs martingale-difference innovations, white noise
     is not enough.  Counterexample: eps_t = eta_t + c(eta_{t-1}^2 - 1), eta iid N(0,1): uncorrelated, Var = 1+2c^2 = q,
     but E[eps_{t+1} | past] != 0, so a nonlinear predictor beats a X_t (MC, SeedSequence(777)).
 (d) Re-run of the single 3-SE brute-force cell of indep_appA_mc.py (r=0.6, n=32) with 3 fresh seeds.
 (e) Refined quadrature for P_e(n)/((1/2)A_n) at (r=0.9, n=1024): composite GL vs scipy.quad.
 (f) A4 (doc line 117): 'two exact values suffice for a KNOWN frequency, but this is not the same guarantee for unknown
     frequency, noise or drift'.  Cleaner statement: for a single noiseless sinusoid with UNKNOWN omega, three consecutive
     values with X_{t-1} != 0 still determine the whole future (Prony): cos(omega) = (X_t + X_{t-2}) / (2 X_{t-1}).
     sympy identity + numeric extrapolation test (SeedSequence(777)).
Run:  python indep_misc.py
"""
import json
import os
import time

import numpy as np
import sympy as sp
from scipy import integrate, stats

for k_ in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k_, "2")
HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()

# ---------------------------------------------------------------- (a) general-n symbolic A_n
print("=== (a) A_n and tilted endpoint variance, symbolic in r, n = 1..12")
r = sp.symbols('r', positive=True)
q = 1 - r ** 2
ok = True
for n in range(1, 13):
    def prec(sgn):
        P = sp.zeros(n + 1, n + 1)
        P[0, 0] += 1                                   # x_0 ~ N(0,1)
        for j in range(n):                             # (x_{j+1} - sgn r x_j)^2 / q
            P[j + 1, j + 1] += 1 / q
            P[j, j] += r ** 2 / q
            P[j, j + 1] += -sgn * r / q
            P[j + 1, j] += -sgn * r / q
        return P
    Pp, Pm = prec(1), prec(-1)
    Pbar = (Pp + Pm) / 2
    offdiag_zero = all(sp.simplify(Pbar[i, j]) == 0 for i in range(n + 1) for j in range(n + 1) if i != j)
    detp, detm = sp.factor(Pp.det()), sp.factor(Pm.det())
    detbar = sp.factor(sp.prod([sp.simplify(Pbar[i, i]) for i in range(n + 1)]))
    An_4 = sp.factor(detp * detm / detbar ** 2)                 # A_n^4 = det P+ det P- / det(Pbar)^2 (no branch issue)
    target_4 = q ** 2 * (1 + r ** 2) ** (-2 * (n - 1))
    endvar = sp.simplify(1 / Pbar[n, n])
    good = offdiag_zero and sp.simplify(An_4 - target_4) == 0 and sp.simplify(endvar - q) == 0
    ok &= good
    if n in (1, 2, 3, 12):
        print(f"  n={n:2d}: det P+ = {detp}, det P- = {detm}, Pbar diagonal: {offdiag_zero}, A_n^4 = {An_4}, "
              f"(Pbar^-1)_nn = {sp.factor(endvar)}  -> {'PASS' if good else 'FAIL'}")
print(f"  all n = 1..12: {'PASS' if ok else 'FAIL'}")

# ---------------------------------------------------------------- (b) psi bounds
print("\n=== (b) psi(s) = E sech(sZ) bounds")


def sech(u):
    e = np.exp(-np.abs(u))
    return 2 * e / (1 + e * e)


def psi(s):
    if s <= 1:
        return 2 * integrate.quad(lambda z: sech(s * z) * stats.norm.pdf(z), 0, np.inf, epsabs=1e-14, epsrel=1e-12, limit=200)[0]
    return (2 / s) * integrate.quad(lambda u: sech(u) * stats.norm.pdf(u / s), 0, np.inf, epsabs=1e-14, epsrel=1e-12, limit=200)[0]


gd1 = 2 * np.arctan(np.tanh(0.5))
c_lb = 2 * stats.norm.pdf(1.0) * gd1
print(f"  2 phi(1) gd(1) = {c_lb:.6f} (gd(1) = {gd1:.6f} = int_0^1 sech);  psi(1) = {psi(1.0):.6f}")
rng = np.random.default_rng(np.random.SeedSequence(777).spawn(4)[0])
ss = np.exp(rng.uniform(np.log(1e-3), np.log(1e4), 4000))
vals = np.array([psi(s) for s in ss])
lb = c_lb / np.maximum(1, ss)
ub = np.minimum(1, np.sqrt(np.pi / 2) / ss)
print(f"  4,000 random s in [1e-3, 1e4]: min psi/LB = {np.min(vals / lb):.4f} (>= 1), max psi/UB = {np.max(vals / ub):.6f} (<= 1)")

# ---------------------------------------------------------------- (c) A6 white-noise counterexample
print("\n=== (c) A6: AR(1) with white-noise but non-martingale-difference innovations")
a, c = 0.85, 0.5
qv = 1 + 2 * c * c
rng = np.random.default_rng(np.random.SeedSequence(777).spawn(4)[1])
T = 4_000_000
eta = rng.standard_normal(T + 1)
eps = eta[1:] + c * (eta[:-1] ** 2 - 1)               # eps_t, t = 1..T
ac = [np.corrcoef(eps[k:], eps[:-k])[0, 1] for k in (1, 2, 3)]
print(f"  eps_t = eta_t + {c}(eta_(t-1)^2 - 1): Var = {eps.var():.4f} (q = {qv}), autocorrelations lags 1..3 = {np.round(ac, 4)} (white noise)")
x = np.empty(T)
x[0] = rng.standard_normal() * np.sqrt(qv / (1 - a * a))
for t in range(1, T):
    x[t] = a * x[t - 1] + eps[t]
# predictor of X_{t+1} from the past: a X_t + beta (e_t^2 - mean), e_t = X_t - a X_{t-1} observed (a known)
e_obs = x[1:] - a * x[:-1]                           # = eps_t for t = 1..T-1
tgt = x[2:] - a * x[1:-1]                             # eps_{t+1}
feat = e_obs[:-1] ** 2 - np.mean(e_obs ** 2)
half = tgt.size // 2
beta = np.dot(feat[:half], tgt[:half]) / np.dot(feat[:half], feat[:half])
r_lin = tgt[half:] ** 2
r_nl = (tgt[half:] - beta * feat[half:]) ** 2
d = r_lin - r_nl
se_ = lambda v: v.std(ddof=1) / np.sqrt(v.size)
print(f"  held-out one-step MSE: a X_t -> {r_lin.mean():.5f} +- {se_(r_lin):.5f} (formula R*_1 = q = {qv}); "
      f"a X_t + beta(e_t^2 - m), beta = {beta:.4f} -> {r_nl.mean():.5f} +- {se_(r_nl):.5f}; improvement {d.mean():.5f} +- {se_(d):.5f}")
print("  => with white-noise-only innovations the Bayes risk is strictly below q(1-a^2h)/(1-a^2) for h=1;"
      " the A6 formula needs E[eps_{t+k} | H_t] = 0 (e.g. iid innovations)")

# ---------------------------------------------------------------- (d) re-run of the 3-SE brute-force cell
print("\n=== (d) brute-force (X_{n+1}-m_n)^2 - q at r=0.6, n=32 with 3 fresh seeds (400,000 paths each)")
with open(os.path.join(HERE, "results_indep_appA_exact.json")) as fh:
    EX = json.load(fh)
rr, n = 0.6, 32
qq = 1 - rr * rr
exact = EX[f"r={rr},n={n}"]["Delta_F1"]
for sd in np.random.SeedSequence(778).spawn(3):
    g = np.random.default_rng(sd)
    vals_ = []
    for _ in range(4):
        N = 100_000
        J = np.where(g.random(N) < 0.5, 1.0, -1.0)
        xx = g.standard_normal(N)
        Q = np.zeros(N)
        for _j in range(n):
            xn = J * rr * xx + np.sqrt(qq) * g.standard_normal(N)
            Q += xx * xn
            xx = xn
        xnext = J * rr * xx + np.sqrt(qq) * g.standard_normal(N)
        vals_.append((xnext - rr * xx * np.tanh(rr * Q / qq)) ** 2 - qq)
    v = np.concatenate(vals_)
    print(f"  seed {sd.entropy}/{sd.spawn_key}: {v.mean():+.5f} +- {se_(v):.5f}  (exact {exact:.6f}, z = {(v.mean() - exact) / se_(v):+.2f})")

# ---------------------------------------------------------------- (e) P_e quadrature refinement
print("\n=== (e) P_e(n)/((1/2)A_n) at r=0.9, n=1024: composite Gauss-Legendre vs scipy.quad")
rr, n = 0.9, 1024
qq = 1 - rr * rr
v_ = qq / (1 + rr * rr)
dd = np.full(n + 1, v_); dd[0] = dd[n] = qq
cc = (rr / qq) ** 2 * dd[:-1] * dd[1:]


def phi_t(t):
    t = np.atleast_1d(np.asarray(t, dtype=float))
    th = np.ones_like(t)
    ls = np.zeros_like(t)
    for j in range(n):
        th = 1 + cc[j] * t * t / th
        ls += np.log(th)
    return np.exp(-0.5 * ls)


sig = np.sqrt(cc.sum())
GLX, GLW = np.polynomial.legendre.leggauss(24)
for npanel in (600, 2400):
    br = np.unique(np.concatenate([[0.0], np.geomspace(1e-4 / sig, 1e8, npanel)]))
    aa, bb = br[:-1], br[1:]
    t = ((aa + bb)[:, None] / 2 + (bb - aa)[:, None] / 2 * GLX[None, :]).ravel()
    w = ((bb - aa)[:, None] / 2 * GLW[None, :]).ravel()
    print(f"  composite GL, {npanel} panels: {(2 / np.pi) * np.sum(w * phi_t(t) / (1 + t * t)):.10f}")
qv_ = (2 / np.pi) * sum(integrate.quad(lambda t: phi_t(t)[0] / (1 + t * t), lo, hi, epsabs=1e-14, epsrel=1e-12, limit=200)[0]
                        for lo, hi in ((0, 1 / sig), (1 / sig, 10 / sig), (10 / sig, 100 / sig), (100 / sig, 10.0), (10.0, np.inf)))
print(f"  scipy.quad (split):          {qv_:.10f}")
# ---------------------------------------------------------------- (f) unknown-frequency sinusoid (Prony)
print("\n=== (f) A4: single noiseless sinusoid with UNKNOWN omega from three consecutive values")
tt_, A_, B_, w_ = sp.symbols('t A B omega', real=True)
X_ = lambda s: A_ * sp.cos(w_ * s) + B_ * sp.sin(w_ * s)
ident = sp.simplify(sp.expand_trig(X_(tt_) + X_(tt_ - 2) - 2 * sp.cos(w_) * X_(tt_ - 1)))
print(f"  sympy: X_t + X_(t-2) - 2 cos(w) X_(t-1) = {ident}  (so cos w = (X_t + X_(t-2)) / (2 X_(t-1)) when X_(t-1) != 0)")
rng = np.random.default_rng(np.random.SeedSequence(777).spawn(4)[2])
worst = 0.0
for _ in range(10000):
    Aa, Bb = rng.standard_normal(2)
    ww = rng.uniform(0.05, np.pi - 0.05)
    xs = Aa * np.cos(ww * np.arange(0, 13)) + Bb * np.sin(ww * np.arange(0, 13))
    if abs(xs[1]) < 1e-3:
        continue
    cw = (xs[2] + xs[0]) / (2 * xs[1])
    pred = list(xs[:3])
    for k in range(3, 13):
        pred.append(2 * cw * pred[-1] - pred[-2])
    worst = max(worst, np.max(np.abs(np.array(pred[3:]) - xs[3:])) / max(1.0, np.max(np.abs(xs))))
print(f"  10,000 random (A, B, omega), extrapolating X_3..X_12 from X_0, X_1, X_2 only: max relative error {worst:.1e}")
print(f"\n[elapsed {time.time() - T0:.1f}s]")
