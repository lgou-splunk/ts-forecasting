"""Exact (rational-arithmetic) checks for Part 1, A2 and A3.

A2 claims (doc lines 47-73):
  (i)   E[(Y-g(H))^2] = E[Var(Y|H)] + E[(g(H)-m(H))^2],  m(H)=E[Y|H]
  (ii)  R*_H = E[Var(Y|H)]
  (iii) R_0 - R*_H = Var(E[Y|H])          (R_0 = risk of predicting E[Y])
  (iv)  R*_G - R*_H = E[(E[Y|H]-E[Y|G])^2]  for G "contained in" H.
We check (i)-(iv) EXACTLY (fractions.Fraction) on random finite joint laws, with
G = phi(H) a coarsening (sigma(G) subset of sigma(H)).  We also exhibit the failure
of (iv) when G is NOT nested in H.

A3 (doc lines 75-89): a finite illustration of the all-omega vs almost-sure versions.
The measurability (Doob-Dynkin / Blackwell) part is proof-only; see REPORT.md.

Run:  python check_A2_A3.py      (deterministic: fixed seed)
"""
from fractions import Fraction as F
import random

SEED = 20261205
rng = random.Random(SEED)


def random_law(nh=6, ny=5):
    """Random finite joint pmf of (H, Y) with rational probabilities and values."""
    yvals = [F(rng.randint(-9, 9), rng.randint(1, 4)) for _ in range(ny)]
    w = [[rng.randint(0, 6) for _ in range(ny)] for _ in range(nh)]
    tot = sum(sum(row) for row in w)
    if tot == 0:
        return random_law(nh, ny)
    p = {(h, y): F(w[h][j], tot) for h in range(nh) for j, y in enumerate(yvals) if w[h][j] > 0}
    return p


def cond_mean(p, key):
    """E[Y | key(H)] as dict over key values; also P(key)."""
    num, den = {}, {}
    for (h, y), pr in p.items():
        k = key(h)
        num[k] = num.get(k, 0) + pr * y
        den[k] = den.get(k, 0) + pr
    return {k: num[k] / den[k] for k in num}, den


def E(p, fn):
    return sum(pr * fn(h, y) for (h, y), pr in p.items())


n_ok = 0
N_LAWS = 300
for trial in range(N_LAWS):
    p = random_law()
    EY = E(p, lambda h, y: y)
    R0 = E(p, lambda h, y: (y - EY) ** 2)                    # risk of marginal mean
    mH, _ = cond_mean(p, lambda h: h)
    RH = E(p, lambda h, y: (y - mH[h]) ** 2)                  # risk of E[Y|H]
    VarCondH = E(p, lambda h, y: (y - mH[h]) ** 2)            # E[Var(Y|H)] (same sum, by def.)
    VarEH = E(p, lambda h, y: (mH[h] - EY) ** 2)              # Var(E[Y|H])
    # (i) for a random predictor g(H)
    g = {h: F(rng.randint(-20, 20), rng.randint(1, 5)) for h in range(6)}
    lhs = E(p, lambda h, y: (y - g[h]) ** 2)
    rhs = VarCondH + E(p, lambda h, y: (g[h] - mH[h]) ** 2)
    # (iv) nested coarsening G = phi(H)
    phi_map = {h: rng.randint(0, 2) for h in range(6)}
    mG, _ = cond_mean(p, lambda h: phi_map[h])
    RG = E(p, lambda h, y: (y - mG[phi_map[h]]) ** 2)
    nested_rhs = E(p, lambda h, y: (mH[h] - mG[phi_map[h]]) ** 2)
    ok = (lhs == rhs) and (RH == VarCondH) and (R0 - RH == VarEH) and (RG - RH == nested_rhs)
    # optimality: no g beats m (lhs >= RH), exactly
    ok = ok and (lhs >= RH)
    n_ok += ok
print(f"[A2] exact identities (i)-(iv) hold on {n_ok}/{N_LAWS} random rational laws "
      f"(seed {SEED}); G = phi(H) nested coarsening")

# ---- (iv) fails without nesting: Y = U + V, H = U, G = V, U,V independent
# U uniform on {-1, +1} (Var 1), V uniform on {-2, +2} (Var 4)
pts = [(u, v) for u in (-1, 1) for v in (-2, 2)]
pr = F(1, 4)
RH = sum(pr * (u + v - u) ** 2 for u, v in pts)           # E[Y|U] = U  -> residual V
RG = sum(pr * (u + v - v) ** 2 for u, v in pts)           # E[Y|V] = V  -> residual U
formula = sum(pr * (u - v) ** 2 for u, v in pts)          # E[(E[Y|H]-E[Y|G])^2]
print(f"[A2] non-nested counterexample Y=U+V, H=U, G=V: R*_G - R*_H = {RG - RH} "
      f"but E[(E[Y|H]-E[Y|G])^2] = {formula}  -> nesting sigma(G) in sigma(H) is required")

# ---- A3: all-omega vs almost-sure (finite illustration)
# Omega = {w1, w2, w3}, P = (1/2, 1/2, 0); H constant; Y = (0, 0, 1).
P = [F(1, 2), F(1, 2), F(0)]
Hm = [0, 0, 0]
Ym = [0, 0, 1]
fiber_ok = all(Ym[i] == Ym[j] for i in range(3) for j in range(3) if Hm[i] == Hm[j])
risk_g0 = sum(P[i] * (Ym[i] - 0) ** 2 for i in range(3))
print(f"[A3] finite example: fiber condition H(w1)=H(w2)=>Y(w1)=Y(w2) holds for all w? {fiber_ok}; "
      f"yet predictor g=0 has Bayes risk {risk_g0} (zero risk only needs the a.s. version)")
