"""Part A: symbolic (sympy) verification of the algebraic identities used in Part 2.

Each check prints PASS/FAIL; a check passes only if sympy reduces the difference to 0.
Run:  python a_symbolic_checks.py   (~1 min)
"""
import sympy as sp
from sympy import (MatrixSymbol, BlockMatrix, Identity, ZeroMatrix, block_collapse,
                   Matrix, symbols, simplify, exp, cos, sin, pi as PI, sqrt, oo, integrate,
                   Rational, log)

results = []


def report(name, ok, extra=""):
    results.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {extra}")


def sym_matrix(prefix, n, m=None, symmetric=False):
    m = n if m is None else m
    if symmetric:
        assert n == m
        S = sp.zeros(n, n)
        for i in range(n):
            for j in range(i, n):
                s = sp.Symbol(f"{prefix}{i}{j}", real=True)
                S[i, j] = s
                S[j, i] = s
        return S
    return Matrix(n, m, lambda i, j: sp.Symbol(f"{prefix}{i}{j}", real=True))


# --------------------------------------------------------------------------------------
# S1 generic-dimension block LDU factorization (noncommutative MatrixSymbols):
#   Sigma = [[I,0],[B C^-1, I]] diag(C, S) [[I, C^-1 B^T],[0, I]],  S = D - B C^-1 B^T
# This single identity gives det(Sigma) = det(C) det(S) and the quadratic-form split
# (x,y)^T Sigma^-1 (x,y) = x^T C^-1 x + (y - B C^-1 x)^T S^-1 (y - B C^-1 x), i.e. section 3.
# --------------------------------------------------------------------------------------
Ls, Ms = sp.Symbol("L", integer=True, positive=True), sp.Symbol("M", integer=True, positive=True)
C = MatrixSymbol("C", Ls, Ls)
B = MatrixSymbol("B", Ms, Ls)
D = MatrixSymbol("D", Ms, Ms)
Cinv = C.I
S = D - B * Cinv * B.T
lower = BlockMatrix([[Identity(Ls), ZeroMatrix(Ls, Ms)], [B * Cinv, Identity(Ms)]])
middle = BlockMatrix([[C, ZeroMatrix(Ls, Ms)], [ZeroMatrix(Ms, Ls), S]])
upper = BlockMatrix([[Identity(Ls), Cinv.T * B.T], [ZeroMatrix(Ms, Ls), Identity(Ms)]])
prod = block_collapse(lower * middle * upper)
# with C symmetric, C^-T = C^-1; substitute and compare blocks
target = BlockMatrix([[C, B.T], [B, D]])
blocks_ok = True
for i in range(2):
    for j in range(2):
        diff = (prod.blocks[i, j] - target.blocks[i, j])
        diff = diff.subs(Cinv.T, Cinv).subs(C.T, C).doit()
        diff = sp.simplify(sp.expand(diff))
        blocks_ok &= (diff == ZeroMatrix(*target.blocks[i, j].shape)) or diff == 0
report("S1 generic block LDU factorization Sigma = L diag(C,S) L^T (C symmetric)", blocks_ok)

# --------------------------------------------------------------------------------------
# S2 explicit L=2, M=2: Cov(e,x)=0, Var(e)=S, joint quadratic form + determinant split
# --------------------------------------------------------------------------------------
L, M = 2, 2
Cm = sym_matrix("c", L, symmetric=True)
Dm = sym_matrix("d", M, symmetric=True)
Bm = sym_matrix("b", M, L)
Sigma = Matrix(sp.BlockMatrix([[Cm, Bm.T], [Bm, Dm]]).as_explicit())
Ci = Cm.inv()
Ak = Bm * Ci
Sk = Dm - Bm * Ci * Bm.T
# e = y - A x (centered).  Cov(e, x) = B - A C ; Var(e) = D - A B^T - B A^T + A C A^T
cov_ex = (Bm - Ak * Cm).applyfunc(sp.simplify)
report("S2a Cov(e_k, x | Z=k) = B - B C^-1 C = 0 (L=2,M=2)", cov_ex == sp.zeros(M, L))
var_e = (Dm - Ak * Bm.T - Bm * Ak.T + Ak * Cm * Ak.T - Sk).applyfunc(sp.simplify)
report("S2b Var(e_k | Z=k) = D - B C^-1 B^T = S_k (L=2,M=2)", var_e == sp.zeros(M, M))
xs = Matrix(sp.symbols("x0:2", real=True))
ys = Matrix(sp.symbols("y0:2", real=True))
mux = Matrix(sp.symbols("mx0:2", real=True))
muy = Matrix(sp.symbols("my0:2", real=True))
v = Matrix.vstack(xs - mux, ys - muy)
lhs = (v.T * Sigma.inv() * v)[0]
mk = muy + Ak * (xs - mux)
rhs = ((xs - mux).T * Ci * (xs - mux))[0] + ((ys - mk).T * Sk.inv() * (ys - mk))[0]
report("S2c quadratic form split  v^T Sigma^-1 v = x'C^-1x' + (y-m)^T S^-1 (y-m)  (L=2,M=2)",
       sp.simplify(sp.together(lhs - rhs)) == 0)
report("S2d det(Sigma) = det(C) det(S)  (L=2,M=2)", sp.simplify(Sigma.det() - Cm.det() * Sk.det()) == 0)
bk = muy - Ak * mux
report("S2e m_k(x) = A_k x + b_k with b_k = mu_y - A_k mu_x",
       (mk - (Ak * xs + bk)).applyfunc(sp.simplify) == sp.zeros(M, 1))

# --------------------------------------------------------------------------------------
# S3 posterior softmax: pi_k N_k / sum_j pi_j N_j == softmax(log pi_k - 1/2 log|C_k| - 1/2 Q_k)
#    (L=2, K=2 explicit; the -(L/2) log 2 pi constant cancels)
# --------------------------------------------------------------------------------------
x2 = Matrix(sp.symbols("u0:2", real=True))
p1 = sp.Symbol("p1", positive=True)
Cs = [sym_matrix(f"C{k}_", 2, symmetric=True) for k in range(2)]
ms = [Matrix(sp.symbols(f"m{k}_0:2", real=True)) for k in range(2)]
pis = [p1, 1 - p1]


def npdf(x, m, Cc):
    q = ((x - m).T * Cc.inv() * (x - m))[0]
    return (2 * PI) ** (-1) * Cc.det() ** Rational(-1, 2) * exp(-q / 2)


num = [pis[k] * npdf(x2, ms[k], Cs[k]) for k in range(2)]
w0_bayes = num[0] / (num[0] + num[1])
lg = [log(pis[k]) - Rational(1, 2) * log(Cs[k].det()) - ((x2 - ms[k]).T * Cs[k].inv() * (x2 - ms[k]))[0] / 2
      for k in range(2)]
w0_soft = 1 / (1 + exp(lg[1] - lg[0]))
# compare via ratio w0/w1 (both sides): log-ratio difference must vanish
lr_bayes = sp.log(num[0]) - sp.log(num[1])
lr_soft = lg[0] - lg[1]
diff = sp.simplify(sp.expand_log(lr_bayes - lr_soft, force=True))
report("S3 posterior = softmax(log pi_k - 1/2 log|C_k| - 1/2 Mahalanobis) (L=2,K=2)", diff == 0)

# --------------------------------------------------------------------------------------
# S4 section 6 quadratic expansion with nonzero mean, P symmetric 3x3
# --------------------------------------------------------------------------------------
P = sym_matrix("P", 3, symmetric=True)
xv = Matrix(sp.symbols("z0:3", real=True))
mv = Matrix(sp.symbols("n0:3", real=True))
full = -((xv - mv).T * P * (xv - mv))[0] / 2
Q = -P / 2
q = P * mv
c = -(mv.T * P * mv)[0] / 2
expansion = (xv.T * Q * xv)[0] + (q.T * xv)[0] + c
report("S4a -1/2 (x-mu)^T P (x-mu) = x^T Q x + q^T x + c'  with Q=-P/2, q=P mu, c'=-1/2 mu^T P mu",
       sp.expand(full - expansion) == 0)
# feature-coefficient map: x_i^2 -> -P_ii/2 ; x_i x_j (i<j) -> -P_ij ; x_i -> (P mu)_i
poly = sp.Poly(sp.expand(full), *xv)
ok = True
for i in range(3):
    ok &= sp.simplify(poly.coeff_monomial(xv[i] ** 2) + P[i, i] / 2) == 0
    ok &= sp.simplify(poly.coeff_monomial(xv[i]) - q[i]) == 0
    for j in range(i + 1, 3):
        ok &= sp.simplify(poly.coeff_monomial(xv[i] * xv[j]) + P[i, j]) == 0
ok &= sp.simplify(poly.coeff_monomial(1) - c) == 0
report("S4b feature coefficients [1, x_i, x_i x_j (i<=j)] incl. linear term (P mu)_i", ok)

# --------------------------------------------------------------------------------------
# S5 law of total covariance for the mixture moments (K=3, 2-dim)
# --------------------------------------------------------------------------------------
a1, a2 = sp.symbols("a1 a2", positive=True)
pk = [a1, a2, 1 - a1 - a2]
mus = [Matrix(sp.symbols(f"v{k}_0:2", real=True)) for k in range(3)]
Covs = [sym_matrix(f"S{k}_", 2, symmetric=True) for k in range(3)]
mbar = sum((pk[k] * mus[k] for k in range(3)), sp.zeros(2, 1))
second = sum((pk[k] * (Covs[k] + mus[k] * mus[k].T) for k in range(3)), sp.zeros(2, 2))
formula = sum((pk[k] * (Covs[k] + (mus[k] - mbar) * (mus[k] - mbar).T) for k in range(3)), sp.zeros(2, 2))
report("S5 Cov_mix = sum_k pi_k [C_k + (mu_k - mubar)(mu_k - mubar)^T] (K=3)",
       (second - mbar * mbar.T - formula).applyfunc(sp.expand) == sp.zeros(2, 2))

# --------------------------------------------------------------------------------------
# S6 pairwise identity: sum_k w_k ||m_k - m||^2 = sum_{k<j} w_k w_j ||m_k - m_j||^2, sum w = 1
# --------------------------------------------------------------------------------------
w1, w2 = sp.symbols("w1 w2", real=True)
wk = [w1, w2, 1 - w1 - w2]
mk_ = [Matrix(sp.symbols(f"e{k}_0:2", real=True)) for k in range(3)]
mm = sum((wk[k] * mk_[k] for k in range(3)), sp.zeros(2, 1))
lhs = sum(wk[k] * ((mk_[k] - mm).T * (mk_[k] - mm))[0] for k in range(3))
rhs = sum(wk[k] * wk[j] * ((mk_[k] - mk_[j]).T * (mk_[k] - mk_[j]))[0] for k in range(3) for j in range(k + 1, 3))
report("S6 sum_k w_k||m_k-m||^2 = sum_{k<j} w_k w_j||m_k-m_j||^2 (K=3, dim 2)", sp.expand(lhs - rhs) == 0)

# --------------------------------------------------------------------------------------
# S7 section 7.1 excess-risk identity (L=2, M=2), any distribution with these moments
# --------------------------------------------------------------------------------------
Cb = sym_matrix("cb", 2, symmetric=True)
Bb = sym_matrix("bb", 2, 2)
Db = sym_matrix("db", 2, symmetric=True)
mxb = Matrix(sp.symbols("px0:2", real=True))
myb = Matrix(sp.symbols("py0:2", real=True))
Ah = sym_matrix("ah", 2, 2)
bh = Matrix(sp.symbols("bh0:2", real=True))
# E||y - Ah x - bh||^2 from first two moments
risk = ((Db + myb * myb.T).trace() - 2 * (Ah * (Bb.T + mxb * myb.T)).trace() - 2 * (bh.T * myb)[0]
        + (Ah * (Cb + mxb * mxb.T) * Ah.T).trace() + 2 * (bh.T * Ah * mxb)[0] + (bh.T * bh)[0])
Alin = Bb * Cb.inv()
dvec = bh + Ah * mxb - myb
formula = ((Db - Bb * Cb.inv() * Bb.T).trace() + (dvec.T * dvec)[0]
           + ((Ah - Alin) * Cb * (Ah - Alin).T).trace())
report("S7 E||y-Ahat x-bhat||^2 = tr(Dbar - Bbar Cbar^-1 Bbar^T) + ||d||^2 + tr[(Ahat-A)Cbar(Ahat-A)^T]",
       sp.simplify(sp.together(risk - formula)) == 0)
# prototype version (d = bhat) equals the general one when mxb = myb = 0
report("S7b prototype d = bhat coincides when mubar_x = mubar_y = 0",
       sp.simplify((dvec - bh).subs({**{s: 0 for s in mxb}, **{s: 0 for s in myb}})) == sp.zeros(2, 1))

# --------------------------------------------------------------------------------------
# S8 cross-entropy minus conditional entropy = KL (K=3)
# --------------------------------------------------------------------------------------
q1, q2 = sp.symbols("q1 q2", positive=True)
qk = [q1, q2, 1 - q1 - q2]
w1p, w2p = sp.symbols("r1 r2", positive=True)
wp = [w1p, w2p, 1 - w1p - w2p]
ce = -sum(wp[k] * log(qk[k]) for k in range(3))
H = -sum(wp[k] * log(wp[k]) for k in range(3))
KL = sum(wp[k] * log(wp[k] / qk[k]) for k in range(3))
report("S8 E_{Z|x}[-log q(Z|x)] - H(Z|x) = KL(w(x)||q(x)) (K=3)",
       sp.simplify(sp.expand_log(ce - H - KL, force=True)) == 0)

# --------------------------------------------------------------------------------------
# S9 generative definitions used in Part B
# --------------------------------------------------------------------------------------
phi = sp.Symbol("phi", real=True)
eta = sp.symbols("eta0:5", real=True)
s_ = [eta[0]]
for t in range(1, 5):
    s_.append(phi * s_[-1] + sqrt(1 - phi ** 2) * eta[t])
# Cov(s_i, s_j) with eta iid N(0,1): coefficient inner products
ok = True
for i in range(5):
    for j in range(i, 5):
        ci = [sp.diff(s_[i], e) for e in eta]
        cj = [sp.diff(s_[j], e) for e in eta]
        ok &= sp.simplify(sum(a * b for a, b in zip(ci, cj)) - phi ** (j - i)) == 0
report("S9a AR(1) recursion with stationary init: Cov(s_i, s_j) = phi^|i-j| (unit variance)", ok)
t, s, w0 = sp.symbols("t s omega", real=True)
report("S9b a cos(wt)+b sin(wt), a,b~N(0,1): Cov = cos(w(t-s))",
       sp.simplify(sp.expand_trig(cos(w0 * t) * cos(w0 * s) + sin(w0 * t) * sin(w0 * s) - cos(w0 * (t - s)))) == 0)
ell, u = sp.symbols("ell u", positive=True)
c2 = sqrt(2 / PI) / ell
integral = integrate(c2 * exp(-((t - u) ** 2 + (s - u) ** 2) / ell ** 2), (u, -oo, oo))
report("S9c process convolution: int g(t-u)g(s-u)du = exp(-(t-s)^2/(2 ell^2)), g=c exp(-u^2/ell^2), c^2=sqrt(2/pi)/ell",
       sp.simplify(integral - exp(-(t - s) ** 2 / (2 * ell ** 2))) == 0)
# a(t), b(t) independent zero-mean GPs with the same kernel k:  E[a(t)a(s)] = E[b(t)b(s)] = kts,
# E[a(t)b(s)] = 0.  Expand E[f(t) f(s)] term by term.
kts = sp.Symbol("k_ts", real=True)
Eab = {("a", "a"): kts, ("b", "b"): kts, ("a", "b"): 0, ("b", "a"): 0}
ft = {"a": cos(w0 * t), "b": sin(w0 * t)}
fs = {"a": cos(w0 * s), "b": sin(w0 * s)}
cov_lp = sum(ft[i] * fs[j] * Eab[(i, j)] for i in "ab" for j in "ab")
report("S9d amplitude-modulated carrier a(t)cos(wt)+b(t)sin(wt), a,b iid GP(k): Cov = k(t-s) cos(w(t-s))",
       sp.simplify(sp.expand_trig(cov_lp - kts * cos(w0 * (t - s)))) == 0)

# --------------------------------------------------------------------------------------
# S10 prototype R_0 as an exact rational (+ jitter)
# --------------------------------------------------------------------------------------
tt = range(1, 9)
trend_var = [Rational(6, 10) + Rational(4, 10) * Rational(ti, 15) ** 2 for ti in tt]
R0 = (6 * Rational(11, 10) + sum(v_ + Rational(1, 10) for v_ in trend_var) / 8) / 7
print(f"     R_0 (no jitter) = {R0} = {sp.N(R0, 20)};  + 1e-10 jitter -> {sp.N(R0 + Rational(1, 10**10), 20)}")
report("S10 R_0 = 787/750 (= 5509/5250) + 1e-10 exactly", R0 == Rational(787, 750))

print(f"\n{sum(ok for _, ok in results)}/{len(results)} symbolic checks passed")
