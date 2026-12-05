"""CHECK 5: exact (rational / symbolic / 50-digit) spot checks of findings marked verified or prior_art.
  (a) section 7.1 identity on a NON-Gaussian finite discrete law with nonzero means, in exact rationals
      (finding 08: 'holds for any finite-second-moment distribution');
  (b) section 5 optimality decomposition R(g) = R_Bayes + E||g - m||^2/M, exact, discrete law with
      several y per x (finding 03 / 04);
  (c) section 6 quadratic expansion incl. linear term and off-diagonal factor (finding 05), sympy;
  (d) P2 pairwise identity (finding 15), sympy;
  (e) trained 136-parameter linear model, 50-digit evaluation of the 7.1 formula from the saved
      coefficients (finding 08 numbers);
  (f) AR(+-0.85) sign-flip symmetry: Sigma_AR- = D Sigma_AR+ D, D = diag((-1)^t) (bears on P3's
      'needs 1004 parameters').
Run: python ck5_exact_checks.py   (< 30 s)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import random
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp

import ck_lib as c

ROOT = Path(__file__).resolve().parents[3]


def rat(rng, lo=-5, hi=5, den=7):
    return sp.Rational(rng.randint(lo * den, hi * den), den)


def part_a():
    rng = random.Random(2468)
    Lx, My, n = 3, 2, 8
    w = [sp.Rational(rng.randint(1, 9)) for _ in range(n)]
    tot = sum(w)
    p = [wi / tot for wi in w]
    xs = [sp.Matrix([rat(rng) + 3 for _ in range(Lx)]) for _ in range(n)]        # nonzero means
    ys = [sp.Matrix([rat(rng) ** 2 - 2 for _ in range(My)]) for _ in range(n)]   # skewed, non-Gaussian
    mx = sum((pi * x for pi, x in zip(p, xs)), sp.zeros(Lx, 1))
    my = sum((pi * y for pi, y in zip(p, ys)), sp.zeros(My, 1))
    Cb = sum((pi * (x - mx) * (x - mx).T for pi, x in zip(p, xs)), sp.zeros(Lx, Lx))
    Bb = sum((pi * (y - my) * (x - mx).T for pi, x, y in zip(p, xs, ys)), sp.zeros(My, Lx))
    Db = sum((pi * (y - my) * (y - my).T for pi, y in zip(p, ys)), sp.zeros(My, My))
    A = Bb * Cb.inv()
    Rlin = (Db - A * Bb.T).trace() / My
    Ah = sp.Matrix(My, Lx, lambda i, j: rat(rng))
    bh = sp.Matrix([rat(rng) for _ in range(My)])
    direct = sum(pi * ((y - Ah * x - bh).T * (y - Ah * x - bh))[0, 0] for pi, x, y in zip(p, xs, ys)) / My
    d = bh + Ah * mx - my
    formula = Rlin + ((d.T * d)[0, 0] + ((Ah - A) * Cb * (Ah - A).T).trace()) / My
    print(f"(a) 7.1 identity, discrete non-Gaussian law (n={n} atoms, L=3, M=2, nonzero means): "
          f"direct - formula = {sp.simplify(direct - formula)} (exact); value {sp.nsimplify(direct)} = {float(direct):.6f}")
    # the code's shortcut d = b_hat (valid only when mubar = 0) is wrong here:
    short = Rlin + ((bh.T * bh)[0, 0] + ((Ah - A) * Cb * (Ah - A).T).trace()) / My
    print(f"    code shortcut d = b_hat on this nonzero-mean law: {float(short):.6f} vs {float(direct):.6f}")


def part_b():
    rng = random.Random(1357)
    My = 2
    xs = [sp.Rational(v) for v in (-2, 0, 1, 3)]
    atoms = []
    for x in xs:
        for _ in range(3):
            atoms.append((x, sp.Matrix([rat(rng) + x, rat(rng) * x]), sp.Rational(rng.randint(1, 5))))
    tot = sum(a[2] for a in atoms)
    atoms = [(x, y, q / tot) for x, y, q in atoms]
    m = {}
    for x in xs:
        px = sum(q for xx, _, q in atoms if xx == x)
        m[x] = sum((q * y for xx, y, q in atoms if xx == x), sp.zeros(My, 1)) / px
    R = lambda g: sum(q * ((y - g[x]).T * (y - g[x]))[0, 0] for x, y, q in atoms) / My
    Rb = R(m)
    g = {x: sp.Matrix([rat(rng), rat(rng)]) for x in xs}
    pen = sum(q * ((g[x] - m[x]).T * (g[x] - m[x]))[0, 0] for x, _, q in atoms) / My
    print(f"(b) R(g) - R_Bayes - E||g-m||^2/M for an arbitrary g, exact: {sp.simplify(R(g) - Rb - pen)}")


def part_c():
    n = 3
    xs = sp.symbols("x0:3")
    mus = sp.symbols("mu0:3")
    P = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"P{min(i, j)}{max(i, j)}"))
    x = sp.Matrix(xs)
    mu = sp.Matrix(mus)
    expr = sp.expand((-(x - mu).T * P * (x - mu) / 2)[0, 0])
    poly = sp.Poly(expr, *xs)
    ok = True
    ok &= sp.simplify(poly.coeff_monomial(1) - (-(mu.T * P * mu)[0, 0] / 2)) == 0
    for i in range(n):
        ok &= sp.simplify(poly.coeff_monomial(xs[i]) - (P * mu)[i]) == 0
        for j in range(i, n):
            want = -P[i, i] / 2 if i == j else -P[i, j]
            ok &= sp.simplify(poly.coeff_monomial(xs[i] * xs[j]) - want) == 0
    print(f"(c) -1/2 (x-mu)^T P (x-mu): const -1/2 mu^T P mu, linear P mu, diag -P_ii/2, off-diag -P_ij: {ok}")


def part_d():
    w1, w2 = sp.symbols("w1 w2")
    w = [w1, w2, 1 - w1 - w2]
    ms = [sp.Matrix(sp.symbols(f"a{k}0 a{k}1")) for k in range(3)]
    m = sum((wk * mk for wk, mk in zip(w, ms)), sp.zeros(2, 1))
    lhs = sum(wk * ((mk - m).T * (mk - m))[0, 0] for wk, mk in zip(w, ms))
    rhs = sum(w[a] * w[b] * ((ms[a] - ms[b]).T * (ms[a] - ms[b]))[0, 0] for a in range(3) for b in range(a + 1, 3))
    print(f"(d) P2: sum_k w_k||m_k-m||^2 - sum_(k<j) w_k w_j||m_k-m_j||^2 = {sp.simplify(sp.expand(lhs - rhs))}")


def part_e():
    mp.mp.dps = 50
    sv = np.load(ROOT / "original/artifacts/trained_model.npz")
    lin = sv["linear"]
    mix = c.Mix(c.all_sigmas())
    _, Cb, Bb, Db = mix.mixture_moments()
    Cm, Bm, Dm = mp.matrix(Cb.tolist()), mp.matrix(Bb.tolist()), mp.matrix(Db.tolist())
    A = Bm * mp.inverse(Cm)
    Rlin = sum((Dm - A * Bm.T)[i, i] for i in range(8)) / 8
    Ah = mp.matrix(lin[1:].T.tolist())
    bh = mp.matrix(lin[0].tolist())
    dA = Ah - A
    slope = sum((dA * Cm * dA.T)[i, i] for i in range(8)) / 8
    icpt = sum(bh[i] ** 2 for i in range(8)) / 8
    R = Rlin + slope + icpt
    print(f"(e) trained linear (saved coefficients, float64 moments, 50-digit algebra): R(g_hat) = {mp.nstr(R, 20)} "
          f"(reported 0.7746082813085876); excess {mp.nstr(slope + icpt, 15)} = intercept {mp.nstr(icpt, 4)} + slope {mp.nstr(slope, 4)};"
          f" gain 1 - R/R_0 = {mp.nstr(1 - R / (mp.mpf(787) / 750 + mp.mpf('1e-10')), 12)}")


def part_f():
    mix = c.Mix(c.all_sigmas())
    D = np.diag((-1.0) ** np.arange(24))
    Sp, Sn = mix.Sig[1], mix.Sig[2]
    Dx, Dy = D[:16, :16], D[16:, 16:]
    print(f"(f) max|Sigma_AR- - D Sigma_AR+ D| = {np.abs(Sn - D @ Sp @ D).max():.1e}; "
          f"max|A_AR- - Dy A_AR+ Dx| = {np.abs(mix.A[2] - Dy @ mix.A[1] @ Dx).max():.1e}; "
          f"max|P_AR- - Dx P_AR+ Dx| = {np.abs(mix.P[2] - Dx @ mix.P[1] @ Dx).max():.1e}; |dlogdet| = {abs(mix.logdet[2] - mix.logdet[1]):.1e}")
    print("    -> the AR- gate (137) and expert (23) are fixed by the AR+ ones: 1004 is sufficient, not necessary (<= 844).")


if __name__ == "__main__":
    part_a()
    part_b()
    part_c()
    part_d()
    part_e()
    part_f()
