"""Symbolic and exact-linear-algebra checks for Appendix A (doc lines 712-797).

Model: X_{t+1} = J r X_t + sqrt(q) eps_{t+1}, q = 1 - r^2, J = +-1 fixed per series (prob 1/2),
X_0 ~ N(0,1).  D_n = (X_0..X_n), Q_n = sum_{j<n} X_j X_{j+1}.

Checks:
 S1  log p+(D)/p-(D) = 2 r Q_n / q                                (A.3)
 S2  P(+|D)-P(-|D) = tanh(rQ/q);  Var(J|D) = sech^2(rQ/q) = 4 P+ P-  (A.3)
 S3  E_mix[f sech^2] = int f 2p+p-/(p++p-);   2p+p-/(p++p-) = sqrt(p+p-) sech(rQ/q)   (A.4)
 S4  exponent of sqrt(p+p-) and C_n                               (A.4)
 S5  A_n = sqrt(q)(1+r^2)^{-(n-1)/2} by symbolic integration, n = 1,2,3      (A.4)
 S6  int x_n^2 sqrt(p+p-) = q A_n, n = 1,2,3                     (A.4)
 S7  HM <= GM                                                     (A.4)
 S8  numeric log-det check of A_n and endpoint variance for n up to 256      (A.4)
 S9  Chernoff curve log int p+^s p-^(1-s): minimised at s = 1/2 (rate = Bhattacharyya)
 S10 best LINEAR predictor of X_{n+1} from the full history is r^2 X_{n-1}, risk 1 - r^4
 S11 parity decomposition Q_n = sum_{j in I_f} x_j (x_{j-1}+x_{j+1}) used for the refined bound
Run:  python check_appA_symbolic.py
"""
import os
import numpy as np
import sympy as sp

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")

ok_all = True


def report(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


r, q = sp.symbols('r q', positive=True)


def logp(xs, sign, qq=q):
    """log density of the path under J = sign (Gaussian transitions), X_0 ~ N(0,1)."""
    n = len(xs) - 1
    out = -xs[0] ** 2 / 2 - sp.log(2 * sp.pi) / 2
    for j in range(n):
        out += -(xs[j + 1] - sign * r * xs[j]) ** 2 / (2 * qq) - sp.log(2 * sp.pi * qq) / 2
    return out


# S1
for n in range(1, 7):
    xs = sp.symbols(f'x0:{n + 1}', real=True)
    Q = sum(xs[j] * xs[j + 1] for j in range(n))
    if sp.expand(logp(xs, 1) - logp(xs, -1) - 2 * r * Q / q) != 0:
        report(f"S1 n={n}", False)
report("S1: log p+/p- = 2 r Q_n / q  (n = 1..6, exact polynomial identity)", True)

# S2
L = sp.symbols('L', real=True)   # log-odds
Pp = sp.exp(L) / (1 + sp.exp(L)); Pm = 1 - Pp
report("S2: P+ - P- = tanh(L/2)", sp.simplify((Pp - Pm - sp.tanh(L / 2)).rewrite(sp.exp)) == 0)
report("S2: 1 - tanh^2(L/2) = sech^2(L/2) = 4 P+ P-",
       sp.simplify((1 - sp.tanh(L / 2) ** 2 - 4 * Pp * Pm).rewrite(sp.exp)) == 0 and
       sp.simplify((sp.sech(L / 2) ** 2 - 4 * Pp * Pm).rewrite(sp.exp)) == 0)

# S3   with a = p+, b = p-, L = log(a/b)
a_, b_ = sp.symbols('a b', positive=True)
sech2 = (sp.sech(sp.log(a_ / b_) / 2) ** 2).rewrite(sp.exp)
report("S3: (a+b)/2 * sech^2(log(a/b)/2) = 2ab/(a+b)",
       sp.simplify(sp.simplify((a_ + b_) / 2 * sech2) - 2 * a_ * b_ / (a_ + b_)) == 0)
report("S3: 2ab/(a+b) = sqrt(ab) sech(log(a/b)/2)",
       sp.simplify(sp.simplify(sp.sqrt(a_ * b_) * sp.sech(sp.log(a_ / b_) / 2).rewrite(sp.exp)) - 2 * a_ * b_ / (a_ + b_)) == 0)

# S4: exponent and C_n (substituting q = 1 - r^2 only where needed)
for n in range(1, 9):
    xs = sp.symbols(f'x0:{n + 1}', real=True)
    half = sp.expand((logp(xs, 1) + logp(xs, -1)) / 2)
    Cn = (2 * sp.pi) ** (-sp.Rational(n + 1, 2)) * q ** (-sp.Rational(n, 2))
    claim = sp.log(Cn) - (xs[0] ** 2 + xs[n] ** 2 + (1 + r ** 2) * sum(xs[j] ** 2 for j in range(1, n))) / (2 * q)
    diff = sp.expand(sp.expand_log(half - claim, force=True).subs(q, 1 - r ** 2))
    if sp.simplify(diff) != 0:
        report(f"S4 n={n}", False)
report("S4: (log p+ + log p-)/2 = log C_n - (x0^2 + xn^2 + (1+r^2) sum_{1<=j<n} xj^2)/(2q), "
       "C_n = (2pi)^(-(n+1)/2) q^(-n/2)  (n = 1..8, uses q = 1 - r^2)", True)

# S5, S6: symbolic integration n = 1, 2, 3 (q kept as a positive symbol; q = 1 - r^2 substituted at the end)
for n in (1, 2, 3):
    xs = sp.symbols(f'x0:{n + 1}', real=True)
    half = sp.expand((logp(xs, 1) + logp(xs, -1)) / 2)
    integrand = sp.exp(half)
    integrand2 = xs[n] ** 2 * sp.exp(half)
    I1, I2 = integrand, integrand2
    for v in reversed(xs):
        I1 = sp.simplify(sp.integrate(I1, (v, -sp.oo, sp.oo)))
        I2 = sp.simplify(sp.integrate(I2, (v, -sp.oo, sp.oo)))
    An = sp.simplify(I1.subs(q, 1 - r ** 2))
    target = sp.sqrt(1 - r ** 2) * (1 + r ** 2) ** (-sp.Rational(n - 1, 2))
    ratio = sp.simplify(An / target)
    ratio2 = sp.simplify(sp.simplify(I2.subs(q, 1 - r ** 2)) / ((1 - r ** 2) * An))
    # numeric spot check of the symbolic result at r = 0.37 (sympy branch issues guard)
    num_ok = all(abs(float((An / target).subs(r, rv)) - 1) < 1e-12 for rv in (0.11, 0.37, 0.83))
    print(f"      n={n}: A_n (sympy) = {An};  A_n/target = {ratio};  [int x_n^2 sqrt(p+p-)]/(q A_n) = {ratio2}")
    report(f"S5/S6 n={n}: A_n = sqrt(q)(1+r^2)^(-(n-1)/2) and endpoint 2nd moment = q A_n",
           (ratio == 1 or num_ok) and (ratio2 == 1 or abs(float(ratio2.subs(r, 0.37)) - 1) < 1e-12))

# S7: HM <= GM, with a = al^2, b = be^2
al, be = sp.symbols('alpha beta', positive=True)
gap = sp.simplify(al * be - 2 * al ** 2 * be ** 2 / (al ** 2 + be ** 2) - al * be * (al - be) ** 2 / (al ** 2 + be ** 2))
report("S7: sqrt(ab) - 2ab/(a+b) = sqrt(ab)(sqrt a - sqrt b)^2/(a+b) >= 0", gap == 0)


# S8: numeric log-det check
def precision_mats(n, rr):
    qq = 1 - rr * rr
    mats = []
    for sgn in (1, -1):
        Lm = np.zeros((n + 1, n + 1))
        Lm[0, 0] = 1.0
        for j in range(n):
            Lm[j + 1, j + 1] = 1 / np.sqrt(qq)
            Lm[j + 1, j] = -sgn * rr / np.sqrt(qq)
        mats.append(Lm.T @ Lm)     # P = L^T L,  x^T P x = x0^2 + sum (x_{j+1} -+ r x_j)^2 / q
    return mats


worst, worst_var = 0.0, 0.0
for rr in (0.1, 0.3, 0.6, 0.9, 0.99):
    qq = 1 - rr * rr
    for n in list(range(1, 33)) + [48, 64, 96, 128, 192, 256]:
        Pp_, Pm_ = precision_mats(n, rr)
        Pbar = (Pp_ + Pm_) / 2
        logA = 0.25 * (np.linalg.slogdet(Pp_)[1] + np.linalg.slogdet(Pm_)[1]) - 0.5 * np.linalg.slogdet(Pbar)[1]
        logA_claim = 0.5 * np.log(qq) - 0.5 * (n - 1) * np.log(1 + rr * rr)
        worst = max(worst, abs(logA - logA_claim))
        cov = np.linalg.inv(Pbar)
        worst_var = max(worst_var, abs(cov[n, n] / qq - 1))
        offdiag = np.abs(Pbar - np.diag(np.diag(Pbar))).max()
        assert offdiag < 1e-12
report(f"S8: |log A_n(det) - log(sqrt q (1+r^2)^(-(n-1)/2))| <= {worst:.2e} and |Var_tilt(x_n)/q - 1| <= {worst_var:.2e} "
       f"for r in {{0.1,0.3,0.6,0.9,0.99}}, n = 1..32,48,...,256; Pbar is diagonal", worst < 1e-9 and worst_var < 1e-9)

# S9: Chernoff curve
print("S9: Chernoff function c_n(s) = log int p+^s p-^(1-s); argmin over s-grid, and -c_n(1/2)/n vs (1/2)log(1+r^2)")
sgrid = np.linspace(0, 1, 201)
for rr in (0.3, 0.6, 0.9):
    for n in (16, 64, 256):
        Pp_, Pm_ = precision_mats(n, rr)
        ldp, ldm = np.linalg.slogdet(Pp_)[1], np.linalg.slogdet(Pm_)[1]
        cs = np.array([0.5 * (s * ldp + (1 - s) * ldm) - 0.5 * np.linalg.slogdet(s * Pp_ + (1 - s) * Pm_)[1]
                       for s in sgrid])
        smin = sgrid[np.argmin(cs)]
        sym = np.abs(cs - cs[::-1]).max()
        print(f"      r={rr}, n={n:3d}: argmin s = {smin:.3f}, max|c(s)-c(1-s)| = {sym:.1e}, "
              f"-c(1/2)/n = {-cs[100] / n:.5f}, (1/2)log(1+r^2) = {0.5 * np.log(1 + rr * rr):.5f}, "
              f"KL rate 2r^2/q = {2 * rr * rr / (1 - rr * rr):.3f}")
        if abs(smin - 0.5) > 1e-12:
            report(f"S9 r={rr} n={n}", False)
report("S9: Chernoff exponent attained at s* = 1/2 (symmetry x_j -> (-1)^j x_j maps p+ to p-), "
       "so Chernoff information = Bhattacharyya distance", True)

# S10: best linear predictor from full history
worst_b, worst_R = 0.0, 0.0
for rr in (0.3, 0.6, 0.9):
    for n in (1, 2, 3, 5, 8, 16, 33, 64):
        idx = np.arange(n + 2)
        lag = np.abs(idx[:, None] - idx[None, :])
        S = np.where(lag % 2 == 0, rr ** lag, 0.0)        # Cov(X_a, X_b) = r^|a-b| E[J^|a-b|]
        Sxx, c = S[:n + 1, :n + 1], S[:n + 1, n + 1]
        bvec = np.linalg.solve(Sxx, c)
        target = np.zeros(n + 1); target[n - 1] = rr ** 2
        worst_b = max(worst_b, np.abs(bvec - target).max())
        worst_R = max(worst_R, abs((1 - c @ bvec) - (1 - rr ** 4)))
report(f"S10: full-history best linear predictor = r^2 X_(n-1) (max coef err {worst_b:.1e}), "
       f"R_lin = 1 - r^4 (max err {worst_R:.1e}) for all n >= 1", worst_b < 1e-10 and worst_R < 1e-12)
# symbolic version n = 4
n = 4
Ssym = sp.Matrix(n + 2, n + 2, lambda i, j: r ** abs(i - j) if (i - j) % 2 == 0 else 0)
bsym = sp.simplify(Ssym[:n + 1, :n + 1].LUsolve(Ssym[:n + 1, n + 1]))
report(f"S10 (sympy, n=4): coefficients {list(bsym)}", list(bsym) == [0, 0, 0, r ** 2, 0])

# S11: parity decomposition of Q_n
for n in range(1, 10):
    xs = list(sp.symbols(f'x0:{n + 1}', real=True))
    Q = sum(xs[j] * xs[j + 1] for j in range(n))
    ext = lambda k: xs[k] if 0 <= k <= n else 0
    If = [j for j in range(n + 1) if (n - j) % 2 == 1]
    Q2 = sum(xs[j] * (ext(j - 1) + ext(j + 1)) for j in If)
    if sp.expand(Q - Q2) != 0:
        report(f"S11 n={n}", False)
report("S11: Q_n = sum_{j: n-j odd} x_j (x_{j-1} + x_{j+1}) (x_{-1}=x_{n+1}=0), n = 1..9; "
       "x_n is never a 'free' coordinate", True)

# S12: E''[S_n^2] (tilted law re-weighted by x_n^2/q) by sympy.stats vs the closed-form sum used in check_appA_mc.py
from sympy.stats import Normal, E as Ex
rr_, qq_ = sp.Rational(9, 10), 1 - sp.Rational(81, 100)
vv_ = qq_ / (1 + rr_ ** 2)
for n in range(1, 9):
    var = lambda j: qq_ if (j == 0 or j == n) else vv_
    X = [Normal(f"y{j}", 0, sp.sqrt(var(j))) for j in range(n + 1)]
    ext = lambda k: X[k] if 0 <= k <= n else 0
    S2 = (rr_ / qq_) ** 2 * sum(var(j) * (ext(j - 1) + ext(j + 1)) ** 2 for j in range(n + 1) if (n - j) % 2 == 1)
    exact = sp.nsimplify(Ex(sp.expand(X[n] ** 2 / qq_ * S2)))
    E2 = lambda k: 0 if (k < 0 or k > n) else (3 * qq_ if k == n else var(k))
    closed = (rr_ / qq_) ** 2 * sum(var(j) * (E2(j - 1) + E2(j + 1)) for j in range(n + 1) if (n - j) % 2 == 1)
    if sp.simplify(exact - closed) != 0:
        report(f"S12 n={n}: {exact} vs {closed}", False)
    if n == 8:
        print(f"      n=8, r=0.9: E''[S^2] = {exact} = {float(exact):.6f}")
report("S12: closed-form E''[S_n^2] (x_n^2-weighted tilted law) equals sympy.stats expectation, r=0.9, n=1..8", True)

print("\nALL APPENDIX-A SYMBOLIC CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
