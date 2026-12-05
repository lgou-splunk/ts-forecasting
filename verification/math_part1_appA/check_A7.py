"""Checks for Part 1, A7 (doc lines 163-186): zero covariance but strict Bayes gain.

Model: class 1 (prob 1/2): x~N(0,1), y = x + eps;  class 2 (prob 1/2): x~N(0,4), y = -x/4 + eps;
eps ~ N(0, sigma^2) independent.  Claims: Cov(x,y)=0 (best affine predictor = 0) and
E[y|x] = x(5/4 w1(x) - 1/4) with w1 = N(x;0,1)/(N(x;0,1)+N(x;0,4)), so Bayes gain > 0.

Also checks the claim that for a FIXED joint Gaussian (x,y), nonzero cross-covariance B is
necessary and sufficient for a point-prediction gain, including singular C = Cov(x).

Run:  python check_A7.py
"""
import os
from fractions import Fraction as Fr
import numpy as np
from scipy import integrate, stats
import mpmath as mp

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")

SEED = 20261205
seeds = np.random.SeedSequence(SEED).spawn(8)


def w1(x):
    # N(x;0,4)/N(x;0,1) = 0.5 exp(3x^2/8)  ->  w1 = 1/(1 + 0.5 exp(3x^2/8)); stable form
    return 1.0 / (1.0 + 0.5 * np.exp(np.minimum(3 * x * x / 8, 700)))


def m(x):
    return x * (1.25 * w1(x) - 0.25)


def pmix(x):
    return 0.5 * stats.norm.pdf(x, 0, 1) + 0.5 * stats.norm.pdf(x, 0, 2)


# ------------------------------------------------ quadrature (exact up to quad error)
G = integrate.quad(lambda x: pmix(x) * m(x) ** 2, -np.inf, np.inf, epsabs=1e-14, epsrel=1e-12)[0]
Jw = integrate.quad(lambda x: pmix(x) * w1(x) * (1 - w1(x)) * (1.25 * x) ** 2, -np.inf, np.inf,
                    epsabs=1e-14, epsrel=1e-12)[0]
Ew1 = integrate.quad(lambda x: pmix(x) * w1(x), -np.inf, np.inf, epsabs=1e-14)[0]
mp.mp.dps = 30
w1m = lambda x: 1 / (1 + mp.mpf(1) / 2 * mp.exp(3 * x * x / 8))
pm = lambda x: (mp.npdf(x, 0, 1) + mp.npdf(x, 0, 2)) / 2
G_mp = mp.quad(lambda x: pm(x) * (x * (mp.mpf(5) / 4 * w1m(x) - mp.mpf(1) / 4)) ** 2, [-mp.inf, 0, mp.inf])
print("=== A7 quadrature")
print(f"E[w1(x)] = {Ew1:.12f} (should be 1/2)")
print(f"Bayes gain G = Var(E[y|x]) = E[m(x)^2] = {G:.12f} (scipy) / {mp.nstr(G_mp, 15)} (mpmath, 30 dps)")
print(f"identifiability-cost term J = E[w1(1-w1)(5x/4)^2] = {Jw:.12f};  G + J = {G + Jw:.12f} (must equal Var(y)-sigma^2 = 5/8)")
for s2 in (0.1, 1.0):
    R0 = 5 / 8 + s2
    print(f"sigma^2={s2}: R_0 = R_lin = {R0:.6f}, R_Bayes = sigma^2 + J = {s2 + Jw:.6f}, gain = {G:.6f}, "
          f"relative gain = {G / R0:.4%}")

# exact rational certificate with the odd feature x^3 (not a new claim of the doc; a stronger certificate)
Ex2, Ex4, Ex6 = Fr(5, 2), Fr(51, 2), Fr(975, 2)
Ex3y, Exy = Fr(1, 2) * 3 + Fr(1, 2) * Fr(-1, 4) * 48, Fr(1, 2) * 1 + Fr(1, 2) * Fr(-1, 4) * 4
det = Ex2 * Ex6 - Ex4 * Ex4
gain_cubic = (Exy * Exy * Ex6 - 2 * Exy * Ex3y * Ex4 + Ex3y * Ex3y * Ex2) / det
print(f"exact: E[xy] = {Exy}, E[x^3 y] = {Ex3y};  best predictor in span(x, x^3) has gain {gain_cubic} = {float(gain_cubic):.6f}"
      f" = {float(gain_cubic) / G:.1%} of the Bayes gain")

# ------------------------------------------------ Monte Carlo, >= 1e6 samples per sigma^2
print("\n=== A7 Monte Carlo (N = 4,000,000 per sigma^2, 4 chunks of 1e6; SE = iid standard error)")
N, CH = 4_000_000, 1_000_000
for idx, s2 in enumerate((0.1, 1.0)):
    rng = np.random.default_rng(seeds[idx])
    acc = {k: [] for k in ("xy", "y2", "res2", "gainpair", "m2", "w1", "x", "y", "mx")}
    for _ in range(N // CH):
        cls = rng.random(CH) < 0.5
        x = np.where(cls, rng.standard_normal(CH), 2 * rng.standard_normal(CH))
        y = np.where(cls, x, -x / 4) + np.sqrt(s2) * rng.standard_normal(CH)
        mx = m(x)
        acc["xy"].append(x * y); acc["y2"].append(y * y); acc["res2"].append((y - mx) ** 2)
        acc["gainpair"].append(y * y - (y - mx) ** 2); acc["m2"].append(mx * mx); acc["w1"].append(w1(x))
        acc["x"].append(x); acc["y"].append(y); acc["mx"].append(mx)
    a = {k: np.concatenate(v) for k, v in acc.items()}
    se = lambda v: v.std(ddof=1) / np.sqrt(v.size)
    R0 = 5 / 8 + s2
    print(f"sigma^2 = {s2}:")
    print(f"  E[xy] = {a['xy'].mean():+.5f} +- {se(a['xy']):.5f}   (claim 0)")
    print(f"  E[y^2] = R_0 = R_lin = {a['y2'].mean():.5f} +- {se(a['y2']):.5f}   (exact {R0:.5f})")
    print(f"  E[(y-m(x))^2] = R_Bayes = {a['res2'].mean():.5f} +- {se(a['res2']):.5f}   (quadrature {s2 + Jw:.5f})")
    print(f"  gain, paired estimator E[y^2-(y-m)^2] = {a['gainpair'].mean():.5f} +- {se(a['gainpair']):.5f};"
          f" Rao-Blackwell E[m(x)^2] = {a['m2'].mean():.5f} +- {se(a['m2']):.5f}   (quadrature {G:.5f})")
    print(f"  relative gain over best linear (=0) predictor: {a['m2'].mean() / R0:.4%} +- {se(a['m2']) / R0:.4%}")
    print(f"  E[w1(x)] = {a['w1'].mean():.5f} +- {se(a['w1']):.5f} (claim 1/2)")
    # binned check of E[y|x] = m(x): 40 quantile bins
    qs = np.quantile(a["x"], np.linspace(0, 1, 41))
    b = np.clip(np.searchsorted(qs, a["x"], side="right") - 1, 0, 39)
    zs = []
    for k in range(40):
        sel = b == k
        dlt = a["y"][sel] - a["mx"][sel]
        zs.append(dlt.mean() / (dlt.std(ddof=1) / np.sqrt(sel.sum())))
    zs = np.array(zs)
    print(f"  binned check E[y - m(x) | x in bin] over 40 quantile bins: max|z| = {np.abs(zs).max():.2f}, "
          f"chi2 = {np.sum(zs ** 2):.1f} on 40 df (p = {stats.chi2.sf(np.sum(zs ** 2), 40):.3f})")
    # contrast: binned mean of y vs the zero linear predictor
    zs0 = []
    for k in range(40):
        sel = b == k
        yy = a["y"][sel]
        zs0.append(yy.mean() / (yy.std(ddof=1) / np.sqrt(sel.sum())))
    print(f"  same bins, E[y | bin] vs linear predictor 0: max|z| = {np.max(np.abs(zs0)):.1f} (rejects 'no gain')")
    # cubic certificate on held-out data
    tr, te = slice(0, CH), slice(CH, N)
    Phi = lambda u: np.column_stack([u, u ** 3])
    coef, *_ = np.linalg.lstsq(Phi(a["x"][tr]), a["y"][tr], rcond=None)
    dcub = a["y"][te] ** 2 - (a["y"][te] - Phi(a["x"][te]) @ coef) ** 2
    print(f"  held-out gain of OLS on (x, x^3): {dcub.mean():.5f} +- {se(dcub):.5f} (exact population {float(gain_cubic):.5f})")

# pooled high-N Rao-Blackwell estimate of G (does not depend on sigma^2), independent stream
rng = np.random.default_rng(seeds[7])
NB, CHB = 20_000_000, 2_000_000
sums, sq = 0.0, 0.0
for _ in range(NB // CHB):
    cls = rng.random(CHB) < 0.5
    x = np.where(cls, rng.standard_normal(CHB), 2 * rng.standard_normal(CHB))
    v = m(x) ** 2
    sums += v.sum(); sq += (v * v).sum()
meanG = sums / NB
seG = np.sqrt((sq / NB - meanG ** 2) / (NB - 1))
print(f"\npooled Rao-Blackwell estimate of G with N = {NB:,} (fresh stream): {meanG:.6f} +- {seG:.6f} "
      f"(quadrature {G:.6f}, z = {(meanG - G) / seG:+.2f})")

# ------------------------------------------------ fixed joint Gaussian, incl. singular C
print("\n=== Fixed joint Gaussian: gain = tr(B C^+ B^T) > 0  <=>  B != 0  (C may be singular)")
rng = np.random.default_rng(seeds[5])
worst_range, min_gain_ratio, n_cases = 0.0, np.inf, 0
for trial in range(2000):
    dx, dy = rng.integers(2, 7), rng.integers(1, 4)
    rank = rng.integers(1, dx + dy)               # rank-deficient joint covariance
    Gm = rng.standard_normal((dx + dy, rank))
    if trial % 2 == 0:
        Gm[1] = Gm[0]                             # force duplicate x-coordinates -> singular C
    S = Gm @ Gm.T
    C, Bt = S[:dx, :dx], S[:dx, dx:]
    Cp = np.linalg.pinv(C, rcond=1e-12)
    worst_range = max(worst_range, np.abs(C @ Cp @ Bt - Bt).max() / max(1.0, np.abs(Bt).max()))
    gain = np.trace(Bt.T @ Cp @ Bt)
    nb2 = np.sum(Bt ** 2)
    if nb2 > 1e-10:
        min_gain_ratio = min(min_gain_ratio, gain / nb2 * np.linalg.norm(C, 2))   # gain >= ||B||_F^2/||C||_2
        n_cases += 1
print(f"2000 random rank-deficient joint covariances: max ||C C^+ B^T - B^T|| (rel) = {worst_range:.2e} "
      f"(range(B^T) in range(C)); min over {n_cases} cases with B!=0 of gain*||C||_2/||B||_F^2 = {min_gain_ratio:.4f} (>= 1 proves gain>0)")
# explicit singular example with MC regression
rng = np.random.default_rng(seeds[6])
Nn = 1_000_000
u, v, e = rng.standard_normal((3, Nn))
X = np.column_stack([u, u, v])                    # C = [[1,1,0],[1,1,0],[0,0,1]] singular
y = 0.5 * u - 0.3 * v + 0.2 * e
C = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1.0]]); Bt = np.array([[0.5], [0.5], [-0.3]])
gain_th = (Bt.T @ np.linalg.pinv(C) @ Bt).item()
coef, *_ = np.linalg.lstsq(X, y, rcond=None)
res = (y - X @ coef) ** 2
print(f"singular-C example x=(u,u,v), y=0.5u-0.3v+0.2e: tr(B C^+ B^T) = {gain_th:.6f} (exact 0.34); "
      f"MC residual MSE {res.mean():.5f} +- {res.std(ddof=1) / np.sqrt(Nn):.5f} vs D - B C^+ B^T = {0.25 + 0.09 + 0.04 - gain_th:.5f}")
