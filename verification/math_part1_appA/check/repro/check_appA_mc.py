"""Monte Carlo study of the Appendix A bound  0 <= R*_n - q <= B_n := r^2 q^{3/2} (1+r^2)^{-(n-1)/2}.

Model: X_{t+1} = J r X_t + sqrt(q) eps, q = 1-r^2, J=+-1 (prob 1/2, fixed per series), X_0~N(0,1).
Target: Delta_n := R*_n - q = r^2 E[X_n^2 sech^2(r Q_n / q)],  Q_n = sum_{j<n} X_j X_{j+1}.

Three estimators of Delta_n (all with fixed seeds, SE = iid standard error):
 (D)  direct: simulate the true mixture law, average r^2 X_n^2 sech^2(r Q_n/q).
      Becomes a rare-event estimator for large n r^2 (reported with its effective sample size).
 (IS) exact change of measure to the normalised geometric mean ("tilted" law)
      p_t = sqrt(p+ p-)/A_n, under which x_0, x_n ~ N(0,q), x_j ~ N(0, q/(1+r^2)) (1<=j<n), independent:
          Delta_n = r^2 q A_n * E_t[(x_n^2/q) sech(r Q_n/q)]        (identity: 2ab/(a+b) = sqrt(ab) sech(log(a/b)/2))
      so the doc's bound is exactly the statement E_t[(x_n^2/q) sech(.)] <= 1 and
          ratio_n := Delta_n / B_n = E_t[(x_n^2/q) sech(r Q_n/q)].
 (RB) Rao-Blackwellised IS: given the coordinates j with n-j even (which include x_n), r Q_n/q is
      N(0, S_n^2) with S_n^2 = (r/q)^2 sum_{n-j odd} Var_t(x_j) (x_{j-1}+x_{j+1})^2, hence
          ratio_n = E_t[(x_n^2/q) psi(S_n)],  psi(s) := E[sech(s Z)], Z ~ N(0,1).
Also: brute-force MSE of m_n, r^2 X_{n-1}, 0 and the J-oracle; orthogonality tests of the residual;
posterior formula vs direct log-likelihood; n=1 quadrature; Bayes error P_e(n) for J; rate analysis.
Run:  python check_appA_mc.py          (~1-2 min on 2 threads)
"""
import os
import time
import numpy as np
from scipy import integrate, stats, special

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")

SEED = 20261205
R_LIST = (0.3, 0.6, 0.9)
N_LIST = (1, 2, 4, 8, 16, 32, 64)
N_EXT = (128, 256, 512, 1024)
ND = 1_000_000          # direct paths per r (all n from the same paths)
NIS = 1_000_000         # tilted-law paths per (r, n) cell
NIS_EXT = 200_000       # tilted-law paths per extended cell
CH = 250_000
t0 = time.time()
root = np.random.SeedSequence(SEED)
ss_direct, ss_is, ss_ext, ss_misc = root.spawn(4)


def sech(u):
    e = np.exp(-np.abs(u))
    return 2 * e / (1 + e * e)


def sech2(u):
    e = np.exp(-2 * np.abs(u))
    return 4 * e / (1 + e) ** 2


def bound(r, n):
    q = 1 - r * r
    return r * r * q ** 1.5 * (1 + r * r) ** (-(n - 1) / 2)


def A_n(r, n):
    q = 1 - r * r
    return np.sqrt(q) * (1 + r * r) ** (-(n - 1) / 2)


# ---------------- psi(s) = E[sech(s Z)] table
phi0 = 1 / np.sqrt(2 * np.pi)


def psi_quad(s):
    if s < 1:
        return 2 * integrate.quad(lambda z: sech(s * z) * stats.norm.pdf(z), 0, np.inf, epsabs=1e-14, epsrel=1e-12, limit=400)[0]
    return (2 / s) * integrate.quad(lambda u: sech(u) * stats.norm.pdf(u / s), 0, np.inf, epsabs=1e-14, epsrel=1e-12, limit=400)[0]


LOGS = np.linspace(np.log(1e-4), np.log(1e5), 3001)
PSI = np.array([psi_quad(np.exp(v)) for v in LOGS])
LOGPSI = np.log(PSI)


def psi(s):
    s = np.asarray(s, dtype=float)
    out = np.empty_like(s)
    lo, hi = s < 1e-4, s > 1e5
    mid = ~(lo | hi)
    out[lo] = 1 - s[lo] ** 2 / 2
    out[hi] = np.sqrt(np.pi / 2) / s[hi]
    out[mid] = np.exp(np.interp(np.log(s[mid]), LOGS, LOGPSI))
    return out


# sanity of the psi table: small/large-s expansions and an off-grid quad value
chk = [(s, psi(np.array([s]))[0], psi_quad(s)) for s in (3.3e-3, 0.77, 4.2, 123.4, 9.9e3)]
print("psi table check (interp vs quad):", ", ".join(f"s={s:g}: {a:.10f}/{b:.10f}" for s, a, b in chk))
print(f"psi(1e5)*1e5 = {PSI[-1] * 1e5:.6f} vs sqrt(pi/2) = {np.sqrt(np.pi / 2):.6f}")
_s = np.exp(LOGS)
_lbc = 2 * stats.norm.pdf(1.0) * 2 * np.arctan(np.tanh(0.5))
print(f"psi bounds on the 3001-point grid s in [1e-4, 1e5]: min psi(s)*max(1,s)/{_lbc:.5f} = {np.min(PSI * np.maximum(1, _s) / _lbc):.4f} (>=1), "
      f"max psi(s)/min(1, sqrt(pi/2)/s) = {np.max(PSI / np.minimum(1, np.sqrt(np.pi / 2) / _s)):.6f} (<=1), "
      f"psi decreasing: {bool(np.all(np.diff(PSI) < 0))}")


# ---------------- direct simulation (true mixture law)
def direct(r, rng):
    q = 1 - r * r
    sq = np.sqrt(q)
    nmax = max(N_LIST)
    acc = {n: {k: [] for k in ("rb", "mse_m", "mse_lin", "mse0", "mse_or", "res", "Xn", "Xn1", "Xn2", "Q", "w")}
           for n in N_LIST}
    for _ in range(ND // CH):
        J = np.where(rng.random(CH) < 0.5, 1.0, -1.0)
        x_prev2 = np.zeros(CH)
        x_prev = np.zeros(CH)
        x = rng.standard_normal(CH)
        Q = np.zeros(CH)
        for j in range(0, nmax + 1):
            if j in acc:
                u = r * Q / q
                m = r * x * np.tanh(u)
                val = r * r * x * x * sech2(u)
                x_next = J * r * x + sq * rng.standard_normal(CH)
                d = acc[j]
                d["rb"].append(val)
                d["mse_m"].append((x_next - m) ** 2)
                d["mse_lin"].append((x_next - r * r * x_prev) ** 2 if j >= 1 else x_next ** 2)
                d["mse0"].append(x_next ** 2)
                d["mse_or"].append((x_next - J * r * x) ** 2)
                if j == 4:
                    d["res"].append(x_next - m); d["Xn"].append(x.copy()); d["Xn1"].append(x_prev.copy())
                    d["Xn2"].append(x_prev2.copy()); d["Q"].append(Q.copy())
            else:
                x_next = J * r * x + sq * rng.standard_normal(CH)
            Q = Q + x * x_next
            x_prev2, x_prev, x = x_prev, x, x_next
    return {n: {k: np.concatenate(v) for k, v in d.items() if v} for n, d in acc.items()}


# ---------------- tilted-law sampler (sequential, O(chunk) memory)
def tilted(r, n, N, rng, chunk=CH):
    """Returns arrays over N tilted-law samples: ratio_IS = (x_n^2/q) sech(rQ/q), ratio_RB = (x_n^2/q) psi(S),
    pe_IS = exp(-|rQ/q|), pe_RB = erfcx(S/sqrt2), upper_RB = (x_n^2/q) min(1, sqrt(pi/2)/S)."""
    q = 1 - r * r
    v = q / (1 + r * r)
    out = {k: [] for k in ("ratio_IS", "ratio_RB", "pe_IS", "pe_RB", "upper_RB", "S2", "w")}
    for start in range(0, N, chunk):
        c = min(chunk, N - start)
        var = lambda j: q if (j == 0 or j == n) else v
        xm2 = np.zeros(c)                         # x_{j-2}
        xm1 = np.zeros(c)                         # x_{j-1}
        Q = np.zeros(c)
        S2 = np.zeros(c)
        for j in range(0, n + 1):
            xj = np.sqrt(var(j)) * rng.standard_normal(c)
            if j >= 1:
                Q += xm1 * xj
                if (n - (j - 1)) % 2 == 1:           # j-1 is a free index: add its conditional variance term
                    S2 += var(j - 1) * (xm2 + xj) ** 2   # xm2 = x_{j-2} (0 if j-2 < 0)
            xm2, xm1 = (xm1 if j >= 1 else np.zeros(c)), xj
        xn = xm1
        S2 *= (r / q) ** 2
        S = np.sqrt(S2)
        W = r * Q / q
        w = xn * xn / q
        out["ratio_IS"].append(w * sech(W))
        out["ratio_RB"].append(w * psi(S))
        out["pe_IS"].append(np.exp(-np.abs(W)))
        out["pe_RB"].append(special.erfcx(S / np.sqrt(2)))
        out["upper_RB"].append(w * np.minimum(1.0, np.sqrt(np.pi / 2) / np.maximum(S, 1e-300)))
        out["S2"].append(S2)
        out["w"].append(w)
    return {k: np.concatenate(v) for k, v in out.items()}


def ES2_weighted(r, n):
    """E''[S_n^2] under the tilted law re-weighted by x_n^2/q (exact)."""
    q = 1 - r * r
    v = q / (1 + r * r)
    var = lambda j: q if (j == 0 or j == n) else v
    E2 = lambda k: 0.0 if (k < 0 or k > n) else (3 * q if k == n else var(k))
    tot = sum(var(j) * (E2(j - 1) + E2(j + 1)) for j in range(n + 1) if (n - j) % 2 == 1)
    return (r / q) ** 2 * tot


def m_pairs(n):
    """number m_n of free indices j in [1, n-2] (n-j odd), spaced by 4, so that the pairs (j-1, j+1)
    are disjoint and avoid x_n."""
    free = [j for j in range(1, n - 1) if (n - j) % 2 == 1]
    chosen = free[::2]
    used = [k for j in chosen for k in (j - 1, j + 1)]
    assert len(used) == len(set(used)) and n not in used
    return len(chosen)


def ub_explicit(r, n):
    """closed-form refined upper bound on ratio_n:  min{1, sqrt(pi/2) (1+r^2)/(2r) Gamma((m-1)/2)/Gamma(m/2)}."""
    m = m_pairs(n)
    if m < 2:
        return 1.0
    val = np.sqrt(np.pi / 2) * (1 + r * r) / (2 * r) * np.exp(special.gammaln((m - 1) / 2) - special.gammaln(m / 2))
    return min(1.0, val)


se = lambda a: a.std(ddof=1) / np.sqrt(a.size)
ess = lambda a: a.sum() ** 2 / np.sum(a * a) if np.any(a > 0) else 0.0
LB_CONST = 2 * stats.norm.pdf(1.0) * 2 * np.arctan(np.tanh(0.5))     # 2 phi(1) gd(1) = 0.41892

# ================================================================== main table
results = {}
print("\n=== Table 1: Delta_n = R*_n - q.  D = direct (true law), IS / RB = exact tilted-law estimators."
      f"  N_D = {ND:,} paths per r (shared across n), N_IS = {NIS:,} per cell.")
print(" r    n | B_n (doc bound)  | D: estimate +- SE      (ESS)    | IS: estimate +- SE      | RB: estimate +- SE      "
      "| ratio=RB/B_n +- SE | z(D-RB)")
rng_d = [np.random.default_rng(s) for s in ss_direct.spawn(len(R_LIST))]
rng_i = [np.random.default_rng(s) for s in ss_is.spawn(len(R_LIST) * len(N_LIST))]
direct_out = {}
for ir, r in enumerate(R_LIST):
    q = 1 - r * r
    direct_out[r] = direct(r, rng_d[ir])
    for jn, n in enumerate(N_LIST):
        Bn = bound(r, n)
        dvals = direct_out[r][n]["rb"]
        tv = tilted(r, n, NIS, rng_i[ir * len(N_LIST) + jn])
        is_vals = Bn * tv["ratio_IS"]
        rb_vals = Bn * tv["ratio_RB"]
        D, Dse, Dess = dvals.mean(), se(dvals), ess(dvals)
        I, Ise = is_vals.mean(), se(is_vals)
        Rb, Rbse = rb_vals.mean(), se(rb_vals)
        results[(r, n)] = dict(B=Bn, D=D, Dse=Dse, Dess=Dess, IS=I, ISse=Ise, RB=Rb, RBse=Rbse,
                               ratio=Rb / Bn, ratio_se=Rbse / Bn, upper=tv["upper_RB"].mean(),
                               upper_se=se(tv["upper_RB"]), pe=0.5 * A_n(r, n) * tv["pe_RB"].mean(),
                               pe_se=0.5 * A_n(r, n) * se(tv["pe_RB"]), S2=tv["S2"].mean(),
                               ES2w_mc=(tv["w"] * tv["S2"]).mean(), ES2w_se=se(tv["w"] * tv["S2"]))
        zz = (D - Rb) / np.sqrt(Dse ** 2 + Rbse ** 2) if Dse > 0 else np.nan
        flag = "" if Dess > 1000 else "  <- direct MC unreliable (rare event)"
        print(f"{r:.1f} {n:4d} | {Bn:.6e} | {D:.6e} +- {Dse:.1e} ({Dess:9.0f}) | {I:.6e} +- {Ise:.1e} | "
              f"{Rb:.6e} +- {Rbse:.1e} | {Rb / Bn:.4f} +- {Rbse / Bn:.4f} | {zz:+.2f}{flag}")
print(f"[elapsed {time.time() - t0:.1f}s]")

# ================================================================== brute-force MSE checks
print("\n=== Table 2: brute-force one-step MSEs from the direct simulation (X_{n+1} simulated), N = 1e6 per r")
print(" r    n | MSE(m_n)-q +- SE  vs RB Delta_n | MSE(r^2 X_n-1) (1-r^4) | MSE(0) (1) | MSE(J r X_n) (q)")
for r in R_LIST:
    q = 1 - r * r
    for n in (1, 2, 4, 8):
        d = direct_out[r][n]
        e_m = d["mse_m"] - q
        print(f"{r:.1f} {n:4d} | {e_m.mean():+.5f} +- {se(e_m):.5f} vs {results[(r, n)]['RB']:.5f} | "
              f"{d['mse_lin'].mean():.5f}+-{se(d['mse_lin']):.5f} ({1 - r ** 4:.5f}) | "
              f"{d['mse0'].mean():.4f}+-{se(d['mse0']):.4f} | {d['mse_or'].mean():.5f}+-{se(d['mse_or']):.5f} ({q:.5f})")

# ================================================================== orthogonality and posterior checks
print("\n=== Orthogonality of the residual X_{n+1} - m_n (n = 4) against test functions of D_n (z-scores)")
for r in R_LIST:
    q = 1 - r * r
    d = direct_out[r][4]
    res, Xn, Xn1, Xn2, Q = d["res"], d["Xn"], d["Xn1"], d["Xn2"], d["Q"]
    tests = {"X_n": Xn, "X_n-1": Xn1, "X_n^3": Xn ** 3, "X_n Q_n": Xn * Q, "X_n sign(Q)": Xn * np.sign(Q),
             "X_n tanh(rQ/q)": Xn * np.tanh(r * Q / q), "X_n X_n-1 X_n-2": Xn * Xn1 * Xn2}
    zs = {k: (res * f).mean() / se(res * f) for k, f in tests.items()}
    wrong = (Xn * r * np.tanh(r * Q / q) - r * Xn * np.sign(Q))   # m_n - m_wrong for m_wrong = r X_n sign(Q)
    res_w = res + wrong
    zw = {k: (res_w * f).mean() / se(res_w * f) for k, f in tests.items()}
    print(f"r={r}: m_n residual z: " + ", ".join(f"{k}: {v:+.2f}" for k, v in zs.items()))
    print(f"       wrong predictor r X_n sign(Q_n) residual z: " + ", ".join(f"{k}: {v:+.1f}" for k, v in zw.items()))

rng = np.random.default_rng(ss_misc.spawn(1)[0])
worst_lo, worst_m = 0.0, 0.0
for r in R_LIST:
    q = 1 - r * r
    n = 8
    for _ in range(3):
        J = rng.choice([-1.0, 1.0], size=2000)
        X = np.zeros((2000, n + 1)); X[:, 0] = rng.standard_normal(2000)
        for j in range(n):
            X[:, j + 1] = J * r * X[:, j] + np.sqrt(q) * rng.standard_normal(2000)
        lp = stats.norm.logpdf(X[:, 0]) + stats.norm.logpdf(X[:, 1:], loc=r * X[:, :-1], scale=np.sqrt(q)).sum(1)
        lm = stats.norm.logpdf(X[:, 0]) + stats.norm.logpdf(X[:, 1:], loc=-r * X[:, :-1], scale=np.sqrt(q)).sum(1)
        Qn = (X[:, :-1] * X[:, 1:]).sum(1)
        worst_lo = max(worst_lo, np.abs((lp - lm) - 2 * r * Qn / q).max())
        Pp = 1 / (1 + np.exp(-(lp - lm)))
        m_direct = r * X[:, n] * (2 * Pp - 1)
        worst_m = max(worst_m, np.abs(m_direct - r * X[:, n] * np.tanh(r * Qn / q)).max())
print(f"\nposterior check (n=8, 18,000 paths): max |log p+/p- (scipy logpdf) - 2rQ/q| = {worst_lo:.2e}; "
      f"max |m_n(direct posterior) - r X_n tanh(rQ/q)| = {worst_m:.2e}")

# ================================================================== n = 1 quadrature
print("\n=== n = 1 cross-check by 2-D quadrature: Delta_1 = r^2 int int x1^2 sech^2(r x0 x1/q) p_mix dx0 dx1"
      " = r^2 q^1.5 E[U^2 sech(r U V)]")
for r in R_LIST:
    q = 1 - r * r
    pmix = lambda x1, x0: stats.norm.pdf(x0) * 0.5 * (stats.norm.pdf(x1, r * x0, np.sqrt(q)) + stats.norm.pdf(x1, -r * x0, np.sqrt(q)))
    v1 = integrate.dblquad(lambda x1, x0: r * r * x1 * x1 * sech2(r * x0 * x1 / q) * pmix(x1, x0), -12, 12, -12, 12,
                           epsabs=1e-12, epsrel=1e-10)[0]
    v2 = integrate.dblquad(lambda v, u: r * r * q ** 1.5 * u * u * sech(r * u * v) * stats.norm.pdf(u) * stats.norm.pdf(v),
                           -12, 12, -12, 12, epsabs=1e-12, epsrel=1e-10)[0]
    res1 = results[(r, 1)]
    print(f"r={r}: quad (true law) {v1:.8f}, quad (tilted form) {v2:.8f}, RB MC {res1['RB']:.8f} +- {res1['RBse']:.1e}, "
          f"bound {bound(r, 1):.8f}, ratio {v1 / bound(r, 1):.6f}")

# ================================================================== extended n, rates
print(f"\n=== Table 3: extended n with RB estimator (N = {NIS_EXT:,} per cell)")
rng_e = [np.random.default_rng(s) for s in ss_ext.spawn(len(R_LIST) * len(N_EXT))]
for ir, r in enumerate(R_LIST):
    for jn, n in enumerate(N_EXT):
        tv = tilted(r, n, NIS_EXT, rng_e[ir * len(N_EXT) + jn], chunk=50_000)
        Bn = bound(r, n)
        rbv = tv["ratio_RB"]
        results[(r, n)] = dict(B=Bn, RB=Bn * rbv.mean(), RBse=Bn * se(rbv), ratio=rbv.mean(), ratio_se=se(rbv),
                               upper=tv["upper_RB"].mean(), upper_se=se(tv["upper_RB"]),
                               pe=0.5 * A_n(r, n) * tv["pe_RB"].mean(), pe_se=0.5 * A_n(r, n) * se(tv["pe_RB"]),
                               S2=tv["S2"].mean())
print(f"[elapsed {time.time() - t0:.1f}s]")

ALL_N = N_LIST + N_EXT
print("\n=== Table 4: ratio_n = Delta_n / B_n, sqrt(n)*ratio_n, rigorous refined bounds, Gaussian/asymptotic predictions")
print(f"LB constant 2 phi(1) gd(1) = {LB_CONST:.5f}")
print(" r    n | ratio +- SE        | sqrt(n)*ratio | LB_n (explicit) | UB_n MC-evaluated +- SE | UB_n explicit | asympt sqrt(pi/2)(1+r^2)/(r sqrt n)")
viol = 0
for r in R_LIST:
    cst = np.sqrt(np.pi / 2) * (1 + r * r) / r
    for n in ALL_N:
        d = results[(r, n)]
        lb = LB_CONST / (1 + np.sqrt(ES2_weighted(r, n)))
        ubx = ub_explicit(r, n)
        viol += (d['ratio'] < lb) + (d['ratio'] > ubx + 3 * d['ratio_se']) + (d['ratio'] > d['upper'] + 3 * d['upper_se'])
        print(f"{r:.1f} {n:4d} | {d['ratio']:.5f} +- {d['ratio_se']:.5f} | {np.sqrt(n) * d['ratio']:.4f} | "
              f"{lb:.5f} | {min(1.0, d['upper']):.5f} +- {d['upper_se']:.5f} | {ubx:.5f} | {cst / np.sqrt(n):.5f}")
    print(f"      limit of sqrt(n)*ratio predicted: sqrt(pi/2)(1+r^2)/r = {cst:.4f};  explicit-UB limit sqrt(pi)(1+r^2)/r = "
          f"{np.sqrt(np.pi) * (1 + r * r) / r:.4f};  explicit-LB limit {LB_CONST:.4f}(1+r^2)/r = {LB_CONST * (1 + r * r) / r:.4f}")
print(f"cells where LB_n <= ratio_n <= UB_n is violated (beyond 3 SE): {viol}")
print("check of the exact E''[S_n^2] (x_n^2-weighted tilted law) used in LB_n against Monte Carlo:")
for r in R_LIST:
    print("   r=%.1f: " % r + ", ".join(f"n={n}: {ES2_weighted(r, n):.4f} vs {results[(r, n)]['ES2w_mc']:.4f}+-{results[(r, n)]['ES2w_se']:.4f}"
                                  for n in (1, 2, 8, 64)))

print("\n=== Table 5: local log-slopes of Delta_n per step vs the bound's rate -(1/2)log(1+r^2)")
print(" r   n1->n2  | slope +- SE          | bound rate | bound rate - log(n2/n1)/(2(n2-n1)) [sqrt(n) correction]")
for r in R_LIST:
    br = -0.5 * np.log(1 + r * r)
    for n1, n2 in zip(ALL_N[:-1], ALL_N[1:]):
        d1, d2 = results[(r, n1)], results[(r, n2)]
        sl = (np.log(d2["RB"]) - np.log(d1["RB"])) / (n2 - n1)
        slse = np.sqrt((d1["RBse"] / d1["RB"]) ** 2 + (d2["RBse"] / d2["RB"]) ** 2) / (n2 - n1)
        corr = br - np.log(n2 / n1) / (2 * (n2 - n1))
        print(f"{r:.1f} {n1:4d}->{n2:4d} | {sl:+.6f} +- {slse:.6f} | {br:+.6f} | {corr:+.6f}")

print("\n=== Table 6: Bayes misclassification probability of J, P_e(n) = (1/2) A_n E_t[exp(-|rQ/q|)] (RB form)")
print(" r    n | P_e(n) +- SE       | (1/2)A_n (Bhattacharyya bound) | ratio")
for r in R_LIST:
    for n in ALL_N:
        d = results[(r, n)]
        print(f"{r:.1f} {n:4d} | {d['pe']:.6e} +- {d['pe_se']:.1e} | {0.5 * A_n(r, n):.6e} | {d['pe'] / (0.5 * A_n(r, n)):.5f}")

import json
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_appA_mc.json"), "w") as fh:
    json.dump({f"r={r},n={n}": {k: float(v) for k, v in d.items()} for (r, n), d in results.items()}, fh, indent=1)
print("wrote results_appA_mc.json")
print(f"\n[total elapsed {time.time() - t0:.1f}s]")
