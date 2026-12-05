"""Symbolic (sympy) checks for Part 1, A4, A5, A6.

A4 (doc lines 91-117): polynomial non-identifiability q(n+1)-p(n+1)=c(n+1)!,
    linear-trend recursion X_{t+1}=2X_t-X_{t-1}, general degree-d annihilator,
    fixed-frequency recursion X_{t+1}=2cos(w)X_t-X_{t-1}.
A5 (doc lines 119-145): skill formula incl. heteroscedastic noise (exact, on a finite law),
    gamma-threshold inequality, iterated-f bias for multi-step means.
A6 (doc lines 147-161): AR(1) h-step risk and skill; linear expanding map error growth.

Run:  python check_A4_A5_A6_symbolic.py
"""
import sympy as sp

ok_all = True


def report(name, cond):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")


t, c, w, A, B = sp.symbols('t c omega A B', real=True)

# ---------------- A4: q(t) = p(t) + c prod_{i=0}^n (t-i)
for n in range(0, 11):
    coeffs = sp.symbols(f'a0:{n + 3}')
    p = sum(coeffs[k] * t ** k for k in range(n + 3))      # arbitrary polynomial (deg n+2)
    qpoly = p + c * sp.prod([t - i for i in range(n + 1)])
    agree = all(sp.expand(qpoly.subs(t, i) - p.subs(t, i)) == 0 for i in range(n + 1))
    gap = sp.expand(qpoly.subs(t, n + 1) - p.subs(t, n + 1) - c * sp.factorial(n + 1))
    if not (agree and gap == 0):
        report(f"A4 polynomial gap n={n}", False)
report("A4: q(i)=p(i) for i=0..n and q(n+1)-p(n+1)=c(n+1)! for n=0..10", True)

# uniqueness for degree <= d from d+1 distinct nodes: Vandermonde determinant
for d in range(1, 6):
    ts = sp.symbols(f't0:{d + 1}')
    V = sp.Matrix(d + 1, d + 1, lambda i, j: ts[i] ** j)
    detV = V.det(method='berkowitz')
    target = sp.prod([ts[j] - ts[i] for i in range(d + 1) for j in range(i + 1, d + 1)])
    if sp.expand(detV - target) != 0:
        report(f"Vandermonde d={d}", False)
report("A4: Vandermonde det = prod_{i<j}(t_j-t_i) != 0 for distinct nodes (d=1..5)", True)

# linear trend and general degree-d annihilator Delta^{d+1}
a, b = sp.symbols('a b')
X = a + b * t
report("A4: (a+b t) satisfies X_{t+1} = 2X_t - X_{t-1}",
       sp.simplify(X.subs(t, t + 1) - (2 * X - X.subs(t, t - 1))) == 0)
for d in range(0, 7):
    cs = sp.symbols(f'c0:{d + 1}')
    P = sum(cs[k] * t ** k for k in range(d + 1))
    rec = sum((-1) ** k * sp.binomial(d + 1, k) * P.subs(t, t + 1 - k) for k in range(d + 2))
    if sp.expand(rec) != 0:
        report(f"annihilator d={d}", False)
report("A4: deg<=d polynomials satisfy sum_k (-1)^k C(d+1,k) X_{t+1-k} = 0 (d=0..6)", True)

# fixed frequency
Xf = A * sp.cos(w * t) + B * sp.sin(w * t)
resid = Xf.subs(t, t + 1) - (2 * sp.cos(w) * Xf - Xf.subs(t, t - 1))
report("A4: A cos(wt)+B sin(wt) satisfies X_{t+1} = 2cos(w) X_t - X_{t-1}",
       sp.simplify(sp.expand_trig(resid)) == 0)
z = sp.symbols('z')
report("A4: char. poly z^2-2cos(w)z+1 has roots exp(+-i w)",
       sp.simplify(sp.expand((z - sp.exp(sp.I * w)) * (z - sp.exp(-sp.I * w))).rewrite(sp.cos)
                   - (z ** 2 - 2 * sp.cos(w) * z + 1)) == 0)

# ---------------- A5: exact heteroscedastic check on a finite law
# Z takes 3 values with probs; given Z=z_i, eps = +-s_i with prob 1/2 each (E[eps|Z]=0, heteroscedastic).
pz = [sp.Rational(1, 5), sp.Rational(1, 2), sp.Rational(3, 10)]
zv = [sp.Integer(-1), sp.Integer(0), sp.Integer(2)]
s = [sp.Rational(1, 2), sp.Integer(1), sp.Rational(3, 2)]
f = lambda zz: zz ** 3 - zz          # nonlinear f
EX = sum(pz[i] * f(zv[i]) for i in range(3))
VarX = sum(pz[i] * sp.Rational(1, 2) * ((f(zv[i]) + e - EX) ** 2)
           for i in range(3) for e in (s[i], -s[i]))
Varf = sum(pz[i] * (f(zv[i]) - EX) ** 2 for i in range(3))
sig2 = sum(pz[i] * s[i] ** 2 for i in range(3))
Rstar = sum(pz[i] * sp.Rational(1, 2) * (e ** 2) for i in range(3) for e in (s[i], -s[i]))
report(f"A5: Var(X)={VarX} equals Var(f)+sigma^2={Varf + sig2} (heteroscedastic, exact)",
       sp.simplify(VarX - Varf - sig2) == 0)
skill = 1 - Rstar / VarX
report(f"A5: skill = 1-R*/Var(X) = {skill} equals Var(f)/(Var(f)+sigma^2) = {Varf / (Varf + sig2)}",
       sp.simplify(skill - Varf / (Varf + sig2)) == 0)

# gamma threshold: for V>=0, s2>0, 0<=g<1:  V/(V+s2) >= g  <=>  V >= g/(1-g) s2
V, s2, g = sp.symbols('V s2 gamma', positive=True)
expr = sp.simplify((V / (V + s2) - g) * (V + s2) / (1 - g) - (V - g / (1 - g) * s2))
report("A5: (Skill-g)*(V+s2)/(1-g) == V - g/(1-g) s2  (so the two inequalities are equivalent for g<1)",
       expr == 0)

# multi-step: E[sin(a+eps)] = sin(a) exp(-sigma^2/2) != sin(a)
aa = sp.symbols('alpha', real=True)
sg = sp.symbols('sigma', positive=True)
e = sp.symbols('e', real=True)
dens = sp.exp(-e ** 2 / (2 * sg ** 2)) / sp.sqrt(2 * sp.pi * sg ** 2)
Esin = sp.simplify(sp.integrate(sp.expand_trig(sp.sin(aa + e)) * dens, (e, -sp.oo, sp.oo)))
report(f"A5: E[sin(alpha+eps)] = {Esin}  (= sin(alpha) e^(-sigma^2/2), not sin(alpha))",
       sp.simplify(Esin - sp.sin(aa) * sp.exp(-sg ** 2 / 2)) == 0)
Esq = sp.simplify(sp.integrate((aa ** 2 + e) ** 2 * dens, (e, -sp.oo, sp.oo)))
report(f"A5: f(x)=x^2: E[f(f(z)+eps)] = {Esq} vs f(f(z)) = alpha**4",
       sp.simplify(Esq - aa ** 4 - sg ** 2) == 0)

# ---------------- A6: AR(1)
aR, qv = sp.symbols('a q', positive=True)
h, j = sp.symbols('h j', integer=True, positive=True)
Rh = sp.summation(qv * aR ** (2 * j), (j, 0, h - 1))
target = qv / (1 - aR ** 2) * (1 - aR ** (2 * h))
# sympy returns q*Piecewise((h, a^2=1), ((1-a^{2h})/(1-a^2), True)); take the |a|<1 branch
Rh_gen = Rh.replace(lambda e: isinstance(e, sp.Piecewise), lambda e: e.args[-1][0])
print("      sympy sum:", Rh)
report("A6: q*sum_{j<h} a^{2j} = q(1-a^{2h})/(1-a^2)  (|a|<1 branch)", sp.simplify(Rh_gen - target) == 0)
# independent induction check: closed(1) = q and closed(h+1)-closed(h) = q a^{2h}
report("A6: induction: closed(1)=q and closed(h+1)-closed(h)=q a^{2h}",
       sp.simplify(target.subs(h, 1) - qv) == 0 and
       sp.simplify(target.subs(h, h + 1) - target - qv * aR ** (2 * h)) == 0)
skill_h = sp.simplify(1 - target / (qv / (1 - aR ** 2)))
report(f"A6: Skill_h = 1 - R*_h / (q/(1-a^2)) = {skill_h}", sp.simplify(skill_h - aR ** (2 * h)) == 0)
# negative a: a -> -a leaves a^{2h} unchanged
report("A6: Skill_h is even in a ((-a)^{2h}=a^{2h})", sp.simplify((-aR) ** (2 * h) - aR ** (2 * h)) == 0)

# linear expanding map X_{t+h} = 2^h X_t: Var = 4^h delta^2; horizon
dl, ep = sp.symbols('delta epsilon', positive=True)
report("A6: Var(2^h X) = 4^h Var(X)", sp.simplify((2 ** h) ** 2 - 4 ** h) == 0)
hs = sp.solve(sp.Eq(2 ** h * dl, ep), h)
print("      2^h delta = eps  <=>  h =", hs)
report("A6: horizon h* = log(eps/delta)/log 2", any(sp.simplify(sol - sp.log(ep / dl) / sp.log(2)) == 0 for sol in hs))

print("\nALL SYMBOLIC CHECKS PASSED" if ok_all else "\nSOME CHECKS FAILED")
