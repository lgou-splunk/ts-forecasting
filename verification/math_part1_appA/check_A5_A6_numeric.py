"""Monte Carlo / quadrature checks for Part 1, A5 and A6.

A5: one-step skill = Var(f(Z))/(Var(f(Z))+sigma^2) with heteroscedastic additive noise,
    and a counterexample showing E[eps|H_t]=0 (not merely E[eps|Z_t]=0) is load-bearing.
A6: stationary AR(1) h-step risk R*_h = q(1-a^{2h})/(1-a^2), Skill_h = a^{2h};
    linear expanding map error growth 4^h delta^2; contrast with the mod-1 doubling map.

All runs use fixed seeds; SE = Monte Carlo standard error (batch-means or iid formula).
Run:  python check_A5_A6_numeric.py
"""
import os
import numpy as np
from scipy import integrate, stats

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")

SEED = 20261205
ss = np.random.SeedSequence(SEED)
rng_a5, rng_a5b, rng_a6, rng_dbl, rng_a5poly = [np.random.default_rng(s) for s in ss.spawn(5)]


def batch_se(x, nb=200):
    """SE of mean(x) by batch means (x is 1-D, iid -> equals iid SE in expectation)."""
    b = np.array_split(x, nb)
    m = np.array([bb.mean() for bb in b])
    return m.std(ddof=1) / np.sqrt(nb)


# ---------------------------------------------------------------- A5
f = lambda x: 0.8 * np.sin(2 * x) + 0.3 * x
s = lambda x: 0.3 + 0.4 * np.abs(x)
phi = stats.norm.pdf
Ef2 = integrate.quad(lambda x: f(x) ** 2 * phi(x), -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
Ef = integrate.quad(lambda x: f(x) * phi(x), -np.inf, np.inf, epsabs=1e-13)[0]
Varf = Ef2 - Ef ** 2
sig2 = integrate.quad(lambda x: s(x) ** 2 * phi(x), -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13)[0]
sig2_closed = 0.09 + 0.24 * np.sqrt(2 / np.pi) + 0.16
skill_formula = Varf / (Varf + sig2)
print("=== A5: heteroscedastic additive noise, X_t~N(0,1), f(x)=0.8 sin 2x + 0.3x, s(x)=0.3+0.4|x|")
print(f"quadrature: Var f(X) = {Varf:.10f}, sigma^2 = E[s^2] = {sig2:.10f} (closed form {sig2_closed:.10f})")
print(f"formula skill = Var f/(Var f + sigma^2) = {skill_formula:.6f}")

N = 4_000_000
x = rng_a5.standard_normal(N)
xn = f(x) + s(x) * rng_a5.standard_normal(N)
e2 = (xn - f(x)) ** 2
mse = e2.mean()
var_x = xn.var()
# skill SE via batch means of the ratio estimator
nb = 200
xb, eb = np.array_split(xn, nb), np.array_split(e2, nb)
skill_b = np.array([1 - e.mean() / xx.var() for e, xx in zip(eb, xb)])
skill_hat = 1 - mse / var_x
print(f"MC N={N:,}: MSE[f(X_t)] = {mse:.6f} +- {batch_se(e2):.6f} (target sigma^2 {sig2:.6f}); "
      f"Var(X_t+1) = {var_x:.6f} (target {Varf + sig2:.6f})")
print(f"MC skill = {skill_hat:.6f} +- {skill_b.std(ddof=1) / np.sqrt(nb):.6f}   (formula {skill_formula:.6f}, "
      f"z = {(skill_hat - skill_formula) / (skill_b.std(ddof=1) / np.sqrt(nb)):+.2f})")

# a flexible regression cannot beat f (it is the conditional mean): degree-11 Legendre fit
Ntr = 1_000_000
xtr = rng_a5poly.standard_normal(Ntr)
ytr = f(xtr) + s(xtr) * rng_a5poly.standard_normal(Ntr)
basis = lambda u: np.polynomial.legendre.legvander(np.clip(u, -6, 6) / 6, 11)
coef, *_ = np.linalg.lstsq(basis(xtr), ytr, rcond=None)
mse_poly = ((xn - basis(x) @ coef) ** 2)
print(f"independent degree-11 polynomial regression test MSE = {mse_poly.mean():.6f} +- {batch_se(mse_poly):.6f} "
      f"(>= sigma^2 = {sig2:.6f} up to estimation error; difference to f: "
      f"{(mse_poly - e2).mean():+.6f} +- {batch_se(mse_poly - e2):.6f})")

# counterexample: E[eps|Z_t]=0 but E[eps|H_t] != 0  (H_t = (X_t, U_t), U_t observed, independent)
beta = 0.7
u = rng_a5b.standard_normal(N)
x = rng_a5b.standard_normal(N)
eta = rng_a5b.standard_normal(N)
eps = eta + beta * u                  # E[eps | X_t] = 0, but E[eps | X_t, U_t] = beta U_t
xn = f(x) + eps
e_f = (xn - f(x)) ** 2
e_b = (xn - f(x) - beta * u) ** 2
print(f"\nA5 counterexample (H_t=(X_t,U_t), eps=eta+{beta}U_t): MSE[f(X_t)] = {e_f.mean():.4f} +- {batch_se(e_f):.4f} "
      f"(= sigma^2 = {1 + beta ** 2:.2f}), Bayes MSE = {e_b.mean():.4f} +- {batch_se(e_b):.4f} (= 1): "
      f"'R* = sigma^2' needs E[eps|H_t]=0, not just E[eps|Z_t]=0")

# multi-step: E[X_{t+2}|X_t] vs iterated f for f = sin, eps ~ N(0, s2)
s2 = 0.5
z0 = 1.1
eps1 = rng_a5b.standard_normal(N) * np.sqrt(s2)
x2_mean = np.sin(np.sin(z0) + eps1)      # E[X_{t+2}|X_t=z0] = E[sin(sin z0 + eps)]
print(f"A5 multi-step (f=sin, z0={z0}, s2={s2}): MC E[X_t+2|X_t] = {x2_mean.mean():.5f} +- {batch_se(x2_mean):.5f}; "
      f"exact sin(sin z0) e^(-s2/2) = {np.sin(np.sin(z0)) * np.exp(-s2 / 2):.5f}; iterated f = {np.sin(np.sin(z0)):.5f}")

# ---------------------------------------------------------------- A6: AR(1)
print("\n=== A6: stationary AR(1), q = 1, N = 1,000,000 paths per a")
N6 = 1_000_000
hs = [1, 2, 4, 8]
for a in (0.85, -0.85, 0.5):
    q = 1.0
    sd0 = np.sqrt(q / (1 - a * a))
    x0 = rng_a6.standard_normal(N6) * sd0
    xt = x0.copy()
    out = []
    for h in range(1, max(hs) + 1):
        xt = a * xt + np.sqrt(q) * rng_a6.standard_normal(N6)
        if h in hs:
            err = (xt - a ** h * x0) ** 2
            Rh = q * (1 - a ** (2 * h)) / (1 - a * a)
            skill_hat = 1 - err.mean() / (xt ** 2).mean()      # marginal mean is 0 and known
            # SE of skill via batch means
            eb, xb = np.array_split(err, 200), np.array_split(xt ** 2, 200)
            sk_b = np.array([1 - e.mean() / v.mean() for e, v in zip(eb, xb)])
            out.append(f"h={h}: MSE {err.mean():.4f}+-{batch_se(err):.4f} (R*_h {Rh:.4f}); "
                       f"skill {skill_hat:.4f}+-{sk_b.std(ddof=1) / np.sqrt(200):.4f} (a^2h {a ** (2 * h):.4f})")
    print(f"a={a:+.2f}: " + " | ".join(out))

# Markov check: extra lags carry no linear information (weak numeric evidence; proof is standard)
a = 0.85
T = 2_000_000
x = np.empty(T)
x[0] = rng_a6.standard_normal() / np.sqrt(1 - a * a)
innov = rng_a6.standard_normal(T)
for t_ in range(1, T):
    x[t_] = a * x[t_ - 1] + innov[t_]
Xlag = np.column_stack([x[3:-1], x[2:-2], x[1:-3]])   # X_t, X_{t-1}, X_{t-2}
y = x[4:]
beta_hat, *_ = np.linalg.lstsq(Xlag, y, rcond=None)
print(f"AR(1) a=0.85: OLS of X_t+1 on (X_t, X_t-1, X_t-2) over {T:,} steps: coefficients {np.round(beta_hat, 4)} "
      f"(theory: 0.85, 0, 0)")

# start not stationary: skill differs from a^{2h}
a, q, v0, h = 0.85, 1.0, 1.0, 4
var_h = a ** (2 * h) * v0 + q * (1 - a ** (2 * h)) / (1 - a * a)
print(f"Non-stationary start (Var X_0 = {v0}, a={a}, h={h}): skill = a^2h v0 / Var(X_h) = "
      f"{a ** (2 * h) * v0 / var_h:.4f} vs a^2h = {a ** (2 * h):.4f} -> 'Skill_h = a^2h' needs stationarity")

# ---------------------------------------------------------------- A6: error growth
print("\n=== A6: error growth. Linear map X_{t+h} = 2^h X_t vs mod-1 doubling map")
delta = 1e-3
Mc, K = 4000, 400      # centers x_hat ~ U(0,1), K draws per center
centers = rng_dbl.random(Mc)
gauss = centers[:, None] + delta * rng_dbl.standard_normal((Mc, K))   # X_t | obs ~ N(x_hat, delta^2)
print(" h | linear map: E[Var(X_t+h|obs)]/(4^h d^2) | mod-1 doubling: E[d^2], d = circular deviation"
      " from T^h(x_hat) | 4^h d^2 | 1/12")
for h in range(0, 15, 1):
    lin = (2.0 ** h * gauss).var(axis=1, ddof=1).mean() / (4.0 ** h * delta ** 2)
    xm, cm = np.mod(gauss, 1.0), centers.copy()
    for _ in range(h):
        xm, cm = np.mod(2.0 * xm, 1.0), np.mod(2.0 * cm, 1.0)
    d = np.mod(xm - cm[:, None] + 0.5, 1.0) - 0.5
    dbl = (d ** 2).mean()
    print(f"{h:2d} | {lin:8.4f} | {dbl:.6e} | {4.0 ** h * delta ** 2:.6e} | {1 / 12:.6e}")
print(f"horizon log2(eps/delta) for eps=0.05, delta=1e-3: {np.log(0.05 / delta) / np.log(2):.3f} steps")
