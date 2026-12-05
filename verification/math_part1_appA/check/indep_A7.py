"""Adversarial check (math_part1_appA): independent recomputation for Part 1 A7 (doc lines 163-186).

Mixture: class 1 (1/2): x ~ N(0,1), y = x + e;  class 2 (1/2): x ~ N(0,4), y = -x/4 + e;  e ~ N(0, s2).
Checks (independent of the verifier's code and seeds):
 1. Bayes gain G = Var E[y|x] by two methods that do NOT use the w1 form:
      (a) mpmath quadrature of [sum_k pi_k E[y|x,k] N_k(x)]^2 / p(x)   (30 digits)
      (b) Gauss-Hermite (probabilists') on each class:  G = 1/2 E[m(Z)^2] + 1/2 E[m(2Z)^2]
    and the identity  G + E[Var_k(E[y|x,k]) | x] = E[(E[y|x,k])^2] = 5/8.
 2. Exact rational moment certificates: best predictor in span{x, x^3, ..., x^(2K-1)}, K = 1..8
    (exact Fractions; E x^(2m) = (2m-1)!! (1+4^m)/2, E x^(2m-1) y = (2m-1)!! (1-4^(m-1))/2).
 3. Monte Carlo, fresh seed SeedSequence(4242), N = 4,000,000 per s2 in {0.1, 1}: E[xy], R_0, R_Bayes, gain
    (paired and Rao-Blackwell), residual orthogonality to test functions h(x).
 4. Fixed joint Gaussian with singular C: random rank-deficient designs x = A u (A tall, rank-deficient),
    compare OLS residual (MC, N = 400,000) with D - B C^+ B^T.
Run:  python indep_A7.py
"""
import os
import time
from fractions import Fraction as Fr

import mpmath as mp
import numpy as np

for k_ in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k_, "2")
T0 = time.time()

# ---------------------------------------------------------------- 1. G by two independent quadratures
mp.mp.dps = 30
N1 = lambda x: mp.npdf(x, 0, 1)
N4 = lambda x: mp.npdf(x, 0, 2)
pmix = lambda x: (N1(x) + N4(x)) / 2
num = lambda x: (x * N1(x) - (x / 4) * N4(x)) / 2           # E[y|x] p(x)
G_mp = 2 * mp.quad(lambda x: num(x) ** 2 / pmix(x), [0, 1, 3, 6, 12, mp.inf])
EkSq = 2 * mp.quad(lambda x: (x ** 2 * N1(x) + (x / 4) ** 2 * N4(x)) / 2, [0, 1, 3, 6, 12, mp.inf])   # E[(E[y|x,k])^2]
print("=== A7: Bayes gain G = Var E[y|x]")
print(f"(a) mpmath (no w1 form):  G = {mp.nstr(G_mp, 20)};  E[(E[y|x,k])^2] = {mp.nstr(EkSq, 20)} (exact 5/8)")


def m_np(x):
    n1 = np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
    n4 = np.exp(-x * x / 8) / np.sqrt(8 * np.pi)
    return (x * n1 - (x / 4) * n4) / (n1 + n4)


for deg in (60, 120, 240):
    z, w = np.polynomial.hermite_e.hermegauss(deg)
    w = w / np.sqrt(2 * np.pi)
    Ggh = 0.5 * np.sum(w * m_np(z) ** 2) + 0.5 * np.sum(w * m_np(2 * z) ** 2)
    print(f"(b) Gauss-Hermite, {deg:3d} nodes per class: G = {Ggh:.15f}")
G = float(G_mp)
for s2 in (0.1, 1.0):
    R0 = 5 / 8 + s2
    print(f"s2={s2}: R_0 = R_lin = {R0:.6f}, R_Bayes = R_0 - G = {R0 - G:.6f}, relative gain G/R_0 = {G / R0:.4%}")

# ---------------------------------------------------------------- 2. polynomial certificates (exact)
print("\n=== A7: exact certificates c^T Sigma^{-1} c over odd polynomial features (lower bounds on G)")


def dfact(k):  # (2m-1)!! with k = 2m-1
    out = 1
    while k > 1:
        out *= k
        k -= 2
    return out


def Ex_even(m):        # E x^(2m)
    return Fr(dfact(2 * m - 1) * (1 + 4 ** m), 2)


def Exy_odd(m):        # E x^(2m-1) y
    return Fr(dfact(2 * m - 1), 2) * (1 - Fr(4 ** m, 4))


def solve_frac(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = next(i for i in range(c, n) if M[i][c] != 0)
        M[c], M[p] = M[p], M[c]
        for i in range(n):
            if i != c and M[i][c] != 0:
                f = M[i][c] / M[c][c]
                M[i] = [a - f * bb for a, bb in zip(M[i], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


print(f"moments: E x^2 = {Ex_even(1)}, E x^4 = {Ex_even(2)}, E x^6 = {Ex_even(3)}, E xy = {Exy_odd(1)}, E x^3 y = {Exy_odd(2)}")
for K in range(1, 9):
    Sig = [[Ex_even((2 * i + 1 + 2 * j + 1) // 2) for j in range(K)] for i in range(K)]   # E x^(2i+1) x^(2j+1)
    c = [Exy_odd(i + 1) for i in range(K)]
    if all(ci == 0 for ci in c):
        gain = Fr(0)
    else:
        beta = solve_frac(Sig, c)
        gain = sum(ci * bi for ci, bi in zip(c, beta))
    gs = str(gain) if K <= 3 else f"{float(gain):.10f}"
    print(f"  features x^1..x^{2 * K - 1}: gain = {gs}  ({float(gain):.6f} = {float(gain) / G:.2%} of G)")

# ---------------------------------------------------------------- 3. Monte Carlo (fresh seed)
print("\n=== A7 Monte Carlo, SeedSequence(4242), N = 4,000,000 per s2 (4 chunks of 1e6), iid SE")
ss = np.random.SeedSequence(4242).spawn(4)
se = lambda a: a.std(ddof=1) / np.sqrt(a.size)
for idx, s2 in enumerate((0.1, 1.0)):
    rng = np.random.default_rng(ss[idx])
    xs, ys = [], []
    for _ in range(4):
        cls = rng.integers(0, 2, 1_000_000)
        x = rng.standard_normal(1_000_000) * np.where(cls == 0, 1.0, 2.0)
        y = np.where(cls == 0, x, -x / 4) + np.sqrt(s2) * rng.standard_normal(1_000_000)
        xs.append(x); ys.append(y)
    x, y = np.concatenate(xs), np.concatenate(ys)
    mx = m_np(x)
    R0 = 5 / 8 + s2
    pair = y * y - (y - mx) ** 2
    print(f"s2={s2}: E[xy] = {np.mean(x * y):+.5f} +- {se(x * y):.5f} | R_0 (E y^2) = {np.mean(y * y):.5f} +- {se(y * y):.5f} (exact {R0:.5f}) | "
          f"R_Bayes = {np.mean((y - mx) ** 2):.5f} +- {se((y - mx) ** 2):.5f} (exact {R0 - G:.5f})")
    print(f"        gain: paired {pair.mean():.5f} +- {se(pair):.5f} (z={(pair.mean() - G) / se(pair):+.2f}); "
          f"Rao-Blackwell E m^2 = {np.mean(mx * mx):.5f} +- {se(mx * mx):.5f} (z={(np.mean(mx * mx) - G) / se(mx * mx):+.2f}); "
          f"relative gain {pair.mean() / R0:.3%} +- {se(pair) / R0:.3%}")
    tests = {"x": x, "x^3/10": x ** 3 / 10, "sign(x)": np.sign(x), "x*1{|x|<1}": x * (np.abs(x) < 1), "x*exp(-x^2/8)": x * np.exp(-x * x / 8)}
    zs = {k: np.mean((y - mx) * h) / se((y - mx) * h) for k, h in tests.items()}
    z0 = {k: np.mean(y * h) / se(y * h) for k, h in tests.items()}
    print("        orthogonality of y - m(x): " + ", ".join(f"{k}: z={v:+.2f}" for k, v in zs.items()))
    print("        same test functions on y - 0 (zero linear predictor): " + ", ".join(f"{k}: z={v:+.1f}" for k, v in z0.items()))

# ---------------------------------------------------------------- 4. fixed Gaussian with singular C
print("\n=== Fixed joint Gaussian, singular C: gain = tr(B C^+ B^T), check against OLS residual (MC)")
rng = np.random.default_rng(ss[2])
worst = 0.0
for trial in range(6):
    du, dx = 3, 5
    A = rng.standard_normal((dx, du))                  # x = A u: Cov(x) = A A^T has rank 3 < 5
    bvec = rng.standard_normal(du)
    sig_e = 0.5
    C = A @ A.T
    Bt = A @ bvec                                      # Cov(x, y) for y = b^T u + e
    D = bvec @ bvec + sig_e ** 2
    gain = Bt @ np.linalg.pinv(C) @ Bt
    N = 400_000
    u = rng.standard_normal((N, du))
    X = u @ A.T
    y = u @ bvec + sig_e * rng.standard_normal(N)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = np.mean((y - X @ coef) ** 2)
    worst = max(worst, abs(resid - (D - gain)) / sig_e ** 2)
    print(f"  trial {trial}: rank C = {np.linalg.matrix_rank(C)}, gain tr(BC^+B^T) = {gain:.5f} vs Var y - sig_e^2 = {D - sig_e ** 2:.5f}; "
          f"OLS residual {resid:.5f} vs D - gain = {D - gain:.5f}")
print(f"max relative residual mismatch: {worst:.2e}")
print(f"\n[elapsed {time.time() - T0:.1f}s]")
