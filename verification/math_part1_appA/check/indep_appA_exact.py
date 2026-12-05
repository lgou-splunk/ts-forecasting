"""Adversarial check (math_part1_appA): MC-free evaluation of the Appendix A quantities.

Model (doc lines 712-797): X_{t+1} = J r X_t + sqrt(q) eps_{t+1}, q = 1 - r^2, J = +-1 w.p. 1/2 fixed,
X_0 ~ N(0,1).  Delta_n := R*_n - q = r^2 E[X_n^2 sech^2(W)],  W := r Q_n / q,  Q_n = sum_{j<n} X_j X_{j+1}.
Doc bound: Delta_n <= B_n := r^2 q^{3/2} (1+r^2)^{-(n-1)/2}.

Two independent deterministic (quadrature-only) formulas, derived here, NOT taken from the verifier:

(F2) TRUE-LAW Fourier formula (no tilted law, no HM<=GM).  sech^2(w) = int k(t) e^{iwt} dt with
     k(t) = t / (2 sinh(pi t/2)).  Under p+ the path is Gaussian with tridiagonal precision P+, and W = x^T A x,
     A = (r/q) * (1/2 on the first off-diagonals).  For z-Gaussian quadratic forms
         E_{p+}[x_n^2 e^{itW}] = det(P+)^{1/2} det(P+ - 2itA)^{-1/2} [(P+ - 2itA)^{-1}]_{nn}.
     p- is the image of p+ under x_j -> (-1)^j x_j, which flips W, so E_mix[x_n^2 e^{itW}] = Re E_{p+}[...].
     Pivots of the complex-symmetric tridiagonal matrix (P+ - 2itA) (Hermitian part P+ > 0, so every pivot
     has positive real part and the principal-branch sum of logs is the continuous branch).
         Delta_n = 2 r^2 int_0^inf k(t) Re E_{p+}[x_n^2 e^{itW}] dt.

(F1) TILTED-LAW formula (uses the verifier's identity 2ab/(a+b) = sqrt(ab) sech(log(a/b)/2), i.e.
     Delta_n = B_n * E_t[(x_n^2/q) sech(W)] with x ~ N(0, diag(q, v, ..., v, q)), v = q/(1+r^2)).
     sech(w) = int (1/2) sech(pi t/2) e^{iwt} dt.  With c_j = (r/q)^2 d_{j-1} d_j the pivots of I - 2itS are REAL:
         theta_0 = 1,  theta_j = 1 + c_j t^2 / theta_{j-1}  (>= 1),
         E_t[(x_n^2/q) e^{itW}] = theta_n^{-1} prod_j theta_j^{-1/2} =: g_n(t) in (0, 1],
     hence  ratio_n := Delta_n / B_n = int_0^inf sech(pi t/2) g_n(t) dt  (<= int_0^inf sech(pi t/2) dt = 1: the doc's bound).
     Also P_e(n) (Bayes error for J) = (1/2) A_n E_t[exp(-|W|)] = (1/2) A_n (2/pi) int_0^inf prod_j theta_j^{-1/2} /(1+t^2) dt.

Agreement F1 == F2 (to quadrature accuracy) checks the verifier's exact representation (NP1) and the doc's
constants independently; F1 then gives exact ratio_n for n up to 65536 to test the claimed sqrt(n) law.

Consequences of F1 (proof sketches, ours):
  * Doc bound in two lines: theta_j >= 1 => 0 < g_n(t) <= 1 (strict for t > 0), and int_0^inf sech(pi t/2) dt = 1,
    hence 0 < ratio_n < 1, i.e. 0 < R*_n - q < B_n.
  * Asymptotics (verifier's NP3, labelled 'heuristic' there): for interior j the pivots converge geometrically to
    theta*(t) = (1 + sqrt(1 + 4 c t^2))/2, c = r^2/(1+r^2)^2, so g_n(t) = K_n(t) theta*(t)^{-n/2} with K_n bounded and
    log theta*(t) = c t^2 + O(t^4); Laplace's method gives ratio_n ~ int_0^inf exp(-n c t^2/2) dt = sqrt(pi/(2 n c))
    = sqrt(pi/2)(1+r^2)/(r sqrt n).  (Alternative proof: LLN for S_n/sqrt(n) under E'' plus uniform integrability of
    sqrt(n)/S_n from the chi^2_m lower bound used in the verifier's NP2.)  Numerically the relative gap of
    sqrt(n) ratio_n to the limit decays like 1/n (printed below up to n = 65536).
Run:  python indep_appA_exact.py      (deterministic; no random numbers)
"""
import json
import os
import time

import numpy as np
from scipy import integrate

for k_ in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k_, "2")
HERE = os.path.dirname(os.path.abspath(__file__))
VER = os.path.join(os.path.dirname(HERE), "results_appA_mc.json")
T0 = time.time()

R_LIST = (0.3, 0.6, 0.9)
N_MAIN = (1, 2, 4, 8, 16, 32, 64)
N_EXT = (128, 256, 512, 1024)
N_BIG = (2048, 4096, 16384, 65536)

GL_X, GL_W = np.polynomial.legendre.leggauss(24)


def composite_nodes(breaks):
    """Composite 24-point Gauss-Legendre nodes/weights on consecutive panels given by `breaks`."""
    a, b = breaks[:-1], breaks[1:]
    mid, half = (a + b) / 2, (b - a) / 2
    t = (mid[:, None] + half[:, None] * GL_X[None, :]).ravel()
    w = (half[:, None] * GL_W[None, :]).ravel()
    return t, w


def bound(r, n):
    q = 1 - r * r
    return r * r * q ** 1.5 * (1 + r * r) ** (-(n - 1) / 2)


def A_n(r, n):
    q = 1 - r * r
    return np.sqrt(q) * (1 + r * r) ** (-(n - 1) / 2)


def tilted_d(r, n):
    q = 1 - r * r
    v = q / (1 + r * r)
    d = np.full(n + 1, v)
    d[0] = d[n] = q
    return d


def f1_parts(r, n, t):
    """Return (g_n(t), phi(t)) for the tilted law: g = E_t[(x_n^2/q) e^{itW}], phi = E_t[e^{itW}] (both real)."""
    q = 1 - r * r
    d = tilted_d(r, n)
    c = (r / q) ** 2 * d[:-1] * d[1:]
    t2 = t * t
    theta = np.ones_like(t)
    logsum = np.zeros_like(t)          # sum_j log theta_j  (theta_0 = 1 -> 0)
    for j in range(1, n + 1):
        theta = 1.0 + c[j - 1] * t2 / theta
        logsum += np.log(theta)
    phi = np.exp(-0.5 * logsum)
    return phi / theta, phi


def sech(u):
    e = np.exp(-np.abs(u))
    return 2 * e / (1 + e * e)


def f1_ratio(r, n, npanel=400):
    q = 1 - r * r
    d = tilted_d(r, n)
    sig = np.sqrt(np.sum((r / q) ** 2 * d[:-1] * d[1:]))          # sd of W under the tilted law
    br = np.unique(np.concatenate([[0.0], np.geomspace(1e-4 / sig, 60.0, npanel)]))
    t, w = composite_nodes(br)
    g, _ = f1_parts(r, n, t)
    return np.sum(w * sech(np.pi * t / 2) * g)


def f1_pe_ratio(r, n, npanel=600):
    """E_t[exp(-|W|)] = (2/pi) int_0^inf phi(t)/(1+t^2) dt."""
    q = 1 - r * r
    d = tilted_d(r, n)
    sig = np.sqrt(np.sum((r / q) ** 2 * d[:-1] * d[1:]))
    br = np.unique(np.concatenate([[0.0], np.geomspace(1e-4 / sig, 1e8, npanel)]))
    t, w = composite_nodes(br)
    _, phi = f1_parts(r, n, t)
    return (2 / np.pi) * np.sum(w * phi / (1 + t * t))


def f2_delta(r, n, npanel=800):
    """TRUE-law Fourier formula for Delta_n (independent of the tilted-law identity)."""
    q = 1 - r * r
    diag = np.full(n + 1, (1 + r * r) / q)
    diag[0] = diag[n] = 1 / q                      # x_0 ~ N(0,1): 1 + r^2/q = 1/q
    logdetP = -n * np.log(q)                       # det P+ = q^{-n}
    # integrand scale: W under p+ has mean ~ n r^2/q and sd ~ sqrt(n) r/q
    br = np.unique(np.concatenate([[0.0], np.geomspace(1e-5, 60.0, npanel)]))
    t, w = composite_nodes(br)
    off2 = ((r / q) * (1 + 1j * t)) ** 2              # (offdiag of P+ - 2itA)^2,  offdiag = -(r/q)(1+it)
    theta = np.full(t.shape, diag[0], dtype=complex)
    logsum = np.log(theta)
    min_re = theta.real.min()
    for j in range(1, n + 1):
        theta = diag[j] - off2 / theta
        min_re = min(min_re, theta.real.min())
        logsum += np.log(theta)
    val = np.exp(0.5 * logdetP - 0.5 * logsum) / theta     # E_{p+}[x_n^2 e^{itW}]
    kt = np.where(t > 0, t / (2 * np.sinh(np.pi * t / 2) + (t == 0)), 1 / np.pi)
    return 2 * r * r * np.sum(w * kt * val.real), min_re


out = {}
print("=== Sanity: Fourier pairs used")
uu = np.array([0.0, 0.7, 2.5, 6.0])
tt, ww = composite_nodes(np.unique(np.concatenate([[0.0], np.geomspace(1e-6, 80, 300)])))
s1 = [2 * np.sum(ww * 0.5 * sech(np.pi * tt / 2) * np.cos(u * tt)) for u in uu]
kt = np.where(tt > 0, tt / (2 * np.sinh(np.pi * tt / 2) + (tt == 0)), 1 / np.pi)
s2 = [2 * np.sum(ww * kt * np.cos(u * tt)) for u in uu]
print("  int (1/2)sech(pi t/2) e^{iut} dt vs sech(u):   " + ", ".join(f"u={u}: {a:.15f}/{float(sech(u)):.15f}" for u, a in zip(uu, s1)))
print("  int t/(2 sinh(pi t/2)) e^{iut} dt vs sech^2(u): " + ", ".join(f"u={u}: {a:.15f}/{float(sech(u)) ** 2:.15f}" for u, a in zip(uu, s2)))

print("\n=== n = 1 closed form: ratio_1 = int_0^inf sech(pi t/2) (1 + r^2 t^2)^(-3/2) dt  (scipy.quad)")
for r in R_LIST:
    rq = integrate.quad(lambda t: sech(np.pi * t / 2) * (1 + r * r * t * t) ** -1.5, 0, np.inf, epsabs=1e-15, epsrel=1e-13, limit=500)[0]
    print(f"  r={r}: ratio_1 = {rq:.12f}, Delta_1 = {rq * bound(r, 1):.10f}   (F1 composite: {f1_ratio(r, 1):.12f})")

print("\n=== F1 vs F2 (independent deterministic formulas) and vs the verifier's RB Monte Carlo")
try:
    with open(VER) as fh:
        verj = json.load(fh)
except OSError:
    verj = {}
print(" r    n | F1: Delta_n (tilted)  | F2: Delta_n (true law) | rel.diff F1-F2 | min Re pivot | ratio_n (F1) | verifier RB ratio +- SE | z")
zs = []
for r in R_LIST:
    for n in N_MAIN + N_EXT:
        rat = f1_ratio(r, n)
        rat_hi = f1_ratio(r, n, npanel=1200)
        D1 = rat * bound(r, n)
        if n <= 64:
            D2, mre = f2_delta(r, n)
            D2hi, _ = f2_delta(r, n, npanel=2400)
            rel = (D1 - D2) / D1
            f2s = f"{D2:.10e}"
        else:
            D2, mre, rel, D2hi, f2s = np.nan, np.nan, np.nan, np.nan, "      (skipped)    "
        vj = verj.get(f"r={r},n={n}", {})
        vr, vse = vj.get("ratio", np.nan), vj.get("ratio_se", np.nan)
        z = (vr - rat) / vse if vse == vse and vse > 0 else np.nan
        if z == z:
            zs.append(z)
        out[f"r={r},n={n}"] = dict(ratio_F1=rat, ratio_F1_refined=rat_hi, Delta_F1=D1, Delta_F2=D2, Delta_F2_refined=D2hi,
                                   B=bound(r, n), verifier_ratio=vr, verifier_ratio_se=vse, z_verifier=z)
        print(f"{r:.1f} {n:4d} | {D1:.12e} | {f2s:>22s} | {rel:+.2e} | {mre:10.3e} | {rat:.8f} | {vr:.5f} +- {vse:.5f} | {z:+.2f}"
              f"   (F1 refine diff {rat_hi - rat:+.1e}; F2 refine diff {(D2hi - D2) / D1 if n <= 64 else np.nan:+.1e})")
zs = np.array(zs)
print(f"verifier RB ratios vs exact F1: {zs.size} cells, max|z| = {np.abs(zs).max():.2f}, sum z^2 = {np.sum(zs ** 2):.1f} "
      f"(chi2 df {zs.size}), mean z = {zs.mean():+.2f}")

print("\n=== Rate: exact local log-slopes of Delta_n (per step) vs bound rate -(1/2)log(1+r^2); sqrt(n)*ratio_n vs limit")
ALL = N_MAIN + N_EXT + N_BIG
for r in R_LIST:
    br_ = -0.5 * np.log(1 + r * r)
    lim = np.sqrt(np.pi / 2) * (1 + r * r) / r
    rats = {}
    for n in ALL:
        key = f"r={r},n={n}"
        if key in out:
            rats[n] = out[key]["ratio_F1"]
        else:
            rats[n] = f1_ratio(r, n)
            out[key] = dict(ratio_F1=rats[n], Delta_F1=rats[n] * bound(r, n), B=bound(r, n))
    print(f" r={r}: bound rate {br_:+.6f}/step, predicted limit sqrt(pi/2)(1+r^2)/r = {lim:.5f}")
    for n1, n2 in zip(ALL[:-1], ALL[1:]):
        sl = br_ + (np.log(rats[n2]) - np.log(rats[n1])) / (n2 - n1)
        print(f"   {n1:5d}->{n2:5d}: slope {sl:+.7f}  (bound rate + sqrt(n) correction: {br_ - np.log(n2 / n1) / (2 * (n2 - n1)):+.7f});"
              f"  sqrt(n2)*ratio = {np.sqrt(n2) * rats[n2]:.5f}  (limit {lim:.5f}, rel.gap {np.sqrt(n2) * rats[n2] / lim - 1:+.2e})")

print("\n=== Bayes error for J: exact P_e(n)/((1/2)A_n) = E_t[exp(-|W|)] (F1 Fourier) vs verifier Table 6 (MC)")
zpe = []
for r in R_LIST:
    line = []
    for n in N_MAIN + N_EXT:
        pe = f1_pe_ratio(r, n)
        vj = verj.get(f"r={r},n={n}", {})
        vpe = vj.get("pe", np.nan) / (0.5 * A_n(r, n))
        vse = vj.get("pe_se", np.nan) / (0.5 * A_n(r, n))
        out[f"r={r},n={n}"]["pe_ratio_F1"] = pe
        out[f"r={r},n={n}"]["pe_F1"] = 0.5 * A_n(r, n) * pe
        zz = (vpe - pe) / vse if vse == vse and vse > 0 else np.nan
        if zz == zz:
            zpe.append(zz)
        line.append(f"n={n}: {pe:.6f} vs {vpe:.6f}+-{vse:.6f} (z={zz:+.2f})")
    print(f" r={r}: " + "; ".join(line))
zpe = np.array(zpe)
print(f"verifier P_e (RB) vs exact: {zpe.size} cells, max|z| = {np.abs(zpe).max():.2f}, sum z^2 = {np.sum(zpe ** 2):.1f} (chi2 df {zpe.size}), "
      f"mean z = {zpe.mean():+.2f}")

print("\n=== Requested grid (r, n): exact Delta_n = R*_n - q, doc bound B_n, ratio_n")
for r in R_LIST:
    print(" r=%.1f: " % r + "; ".join(f"n={n}: {out[f'r={r},n={n}']['Delta_F1']:.6e} / {bound(r, n):.6e} = {out[f'r={r},n={n}']['ratio_F1']:.5f}"
                                   for n in N_MAIN))
with open(os.path.join(HERE, "results_indep_appA_exact.json"), "w") as fh:
    json.dump(out, fh, indent=1, default=float)
print(f"\nwrote results_indep_appA_exact.json   [elapsed {time.time() - T0:.1f}s]")
