"""Verifier: P1(e) reduction to Appendix A.4 / A.3 (sympy + own numerics), and P1(d) closed forms by
2-D quadrature with nonzero means (own code).

(e) sign-flip AR(1): C_pm = ((pm r)^|s-t|), n+1 points (L = n+1), M = 1, h_pm = pm r x_n, q = 1 - r^2.
    Own sympy derivation for n = 1..6: precision tridiagonal, Pbar diagonal, det C = q^n, BC = sqrt(q)(1+r^2)^(-(n-1)/2),
    (Pbar^-1)_nn = q, hence upper bound = q + r^2 q^(3/2) (1+r^2)^(-(n-1)/2).
    A.3: log-odds = 2 r Q_n / q  (Q_n = sum_j x_j x_{j+1}) checked symbolically.
"""
import os, sys, json
import numpy as np
import sympy as sp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vlib import Mix, seed_bounds

out = {"symbolic": {}}
r = sp.symbols("r", positive=True)
q = 1 - r ** 2
for n in range(1, 7):
    N = n + 1
    Cp = sp.Matrix(N, N, lambda s, t: r ** abs(s - t))
    Cm = sp.Matrix(N, N, lambda s, t: (-r) ** abs(s - t))
    Pp, Pm = sp.simplify(Cp.inv()), sp.simplify(Cm.inv())
    Pb = sp.simplify((Pp + Pm) / 2)
    diag_target = sp.diag(*([1] + [1 + r ** 2] * (n - 1) + [1])) / q
    ok_diag = sp.simplify(Pb - diag_target) == sp.zeros(N, N)
    ok_det = sp.simplify(Cp.det() - q ** n) == 0 and sp.simplify(Cm.det() - q ** n) == 0
    # rational identity |Pbar| = q^-(n+1) (1+r^2)^(n-1); with |C_pm| = q^n and 0<r<1 this gives
    # BC = |Pbar|^-1/2 (|C+||C-|)^-1/4 = sqrt(q) (1+r^2)^(-(n-1)/2)  (no branch ambiguity for 0<q<1)
    ok_BC = sp.simplify(Pb.det() - q ** (-(n + 1)) * (1 + r ** 2) ** (n - 1)) == 0
    BC = sp.sqrt(q) * (1 + r ** 2) ** sp.Rational(-(n - 1), 2)
    Sig_nn = sp.simplify(Pb.inv()[N - 1, N - 1])
    ok_Snn = sp.simplify(Sig_nn - q) == 0
    # experts: E[X_{n+1} | D_n, J] = J r x_n
    # upper bound: q + (1/2) sqrt(1/4) * BC * (2r)^2 * Sig_nn
    ub = sp.simplify(q + sp.Rational(1, 2) * sp.Rational(1, 2) * BC * 4 * r ** 2 * Sig_nn)
    ok_ub = sp.simplify(ub - (q + r ** 2 * q ** sp.Rational(3, 2) * (1 + r ** 2) ** sp.Rational(-(n - 1), 2))) == 0
    # A.3: log p_+ - log p_- = -1/2 x'(P_+ - P_-) x ; should equal 2 r Q_n / q
    xs = sp.symbols(f"x0:{N}")
    xv = sp.Matrix(xs)
    llr = sp.expand(sp.simplify(-(xv.T * (Pp - Pm) * xv)[0] / 2))
    Qn = sum(xs[j] * xs[j + 1] for j in range(n))
    ok_llr = sp.simplify(llr - 2 * r * Qn / q) == 0
    out["symbolic"][n] = dict(Pbar_diag=bool(ok_diag), det=bool(ok_det), BC=bool(ok_BC), Sigma_nn_eq_q=bool(ok_Snn),
                              upper_eq_A4=bool(ok_ub), A3_logodds=bool(ok_llr))
    print(n, out["symbolic"][n], flush=True)

# numeric: own Mix + seed_bounds vs A.4 formula
rows = []
for n in (1, 2, 3, 5, 8, 15, 30):
    for rr in (0.3, 0.6, 0.9):
        N = n + 1
        tt = np.arange(N + 1)
        lag = np.abs(tt[:, None] - tt[None, :])
        covs = np.array([rr ** lag, (-rr) ** lag])
        mix = Mix.from_joint([0.5, 0.5], np.zeros((2, N + 1)), covs, N)
        lo, up, _ = seed_bounds(mix)
        qq = 1 - rr ** 2
        a4 = rr ** 2 * qq ** 1.5 * (1 + rr ** 2) ** (-(n - 1) / 2)
        rows.append(dict(n=n, r=rr, upper_minus_oracle=up, A4=a4, rel=abs(up - a4) / a4, R_oracle_minus_q=mix.R_oracle - qq))
out["numeric_A4"] = dict(max_rel=float(max(x["rel"] for x in rows)), max_abs_oracle_err=float(max(abs(x["R_oracle_minus_q"]) for x in rows)))
print(out["numeric_A4"], flush=True)

# (d) closed forms by brute-force 2-D quadrature, random nonzero means (own grid code)
from vlib import pair_terms
rng = np.random.default_rng(31337)
errs = []
for trial in range(12):
    L, Mo, K = 2, 2, 3
    means = rng.normal(scale=1.5, size=(K, L + Mo))
    covs = []
    for k in range(K):
        Bm = rng.normal(size=(L + Mo, L + Mo))
        covs.append(Bm @ Bm.T + 0.3 * np.eye(L + Mo))
    pi = rng.dirichlet(np.ones(K))
    mix = Mix.from_joint(pi, means, np.array(covs), L)
    # grid wide enough for all components
    sd = np.sqrt(np.max([np.linalg.eigvalsh(c).max() for c in mix.C]))
    c0 = mix.mu.mean(0)
    span = 14 * sd + np.max(np.abs(mix.mu - c0))
    g1 = np.linspace(-span, span, 3001)
    hstep = g1[1] - g1[0]
    G1, G2 = np.meshgrid(g1 + c0[0], g1 + c0[1], indexing="ij")
    Xg = np.column_stack([G1.ravel(), G2.ravel()])
    la = mix.log_a(Xg)
    lp = la - np.log(mix.pi)[None]               # log p_k
    for k in range(K):
        for j in range(k + 1, K):
            pt = pair_terms(mix, k, j)
            dA = mix.A[k] - mix.A[j]; db = mix.b[k] - mix.b[j]
            gg = np.sum((Xg @ dA.T + db) ** 2, axis=1)
            sq = np.exp(0.5 * (lp[:, k] + lp[:, j]))
            BCq = hstep ** 2 * sq.sum()
            Iq = hstep ** 2 * np.sum(sq * gg)
            Gq = hstep ** 2 * np.sum(np.exp(np.logaddexp.reduce(la, axis=1)) * gg)
            errs.append(dict(BC=abs(BCq - pt["BC"]) / pt["BC"], I=abs(Iq - pt["I"]) / pt["I"], G=abs(Gq - pt["G"]) / pt["G"]))
out["closed_forms_quadrature"] = {k: float(max(e[k] for e in errs)) for k in ("BC", "I", "G")}
out["closed_forms_quadrature"]["n_pairs"] = len(errs)
print(out["closed_forms_quadrature"], flush=True)
json.dump(out, open(os.path.join(HERE, "out_v4_p1e_symbolic.json"), "w"), indent=1)
