"""C05: independent check of redteam-12 (seed proposition P3 is not the MRE rule).

Model (P3): window = c*1 + s*Z, Z|k ~ N(0, Sigma_k), generalised prior pi_k dc ds/s (right Haar).
Invariant loss ||y - yhat||^2 / s^2.  Generalised-Bayes (= minimum-risk-equivariant) rule:
     yhat = E[y/s^2 | x] / E[1/s^2 | x].
(a) Brute-force 2-D quadrature over (c, s) for three windows and all 7 mechanisms (no Gaussian
    integral used): compare the quadrature MRE predictor and the quadrature posterior mean
    E[y|x] with the closed forms (gate exponent (L+1)/2 and (L-1)/2 respectively).
(b) Monte Carlo, seed 8642: in-prior windows given a random level c~N(0,10^2) and scale
    s~logU(0.1,10) (P3's own evaluation design), normalised loss ||y-yhat||^2/(M s^2);
    paired difference tilted - posterior-mean (N = 200000 in 4 chunks).
(c) The tilted rule is equivariant, hence of the form xbar + sd_x * g(x_normalised): it is a
    'RevIN + internal predictor' rule, so P3's corollary "no RevIN-type rule can beat P3"
    fails with the tilted rule as the counterexample.
Usage: python c05_mre_check.py
"""
import json

import numpy as np
from scipy.special import logsumexp

from ck_common import CHECK, L, M, bank_and_pi, sample, rowloss, mean_se

SEED = 8642
bank, pi = bank_and_pi()
ONE_L, ONE_M = np.ones(L), np.ones(M)


def ls_rule(X, extra):
    lw, ex = [], []
    for k, b in enumerate(bank):
        P, A = b["precision"], b["A"]
        n = ONE_L @ P @ ONE_L
        u = X @ (P @ ONE_L)
        chat = u / n
        Q = np.einsum("ni,ij,nj->n", X, P, X) - u ** 2 / n
        Q = np.maximum(Q, 1e-300)      # exactly-constant histories: Q=0, every expert returns the constant
        lw.append(np.log(pi[k]) - 0.5 * b["logdet"] - 0.5 * np.log(n) - (0.5 * (L - 1) + extra) * np.log(Q))
        ex.append(X @ A.T + chat[:, None] * (ONE_M - A @ ONE_L)[None, :])
    lw = np.stack(lw, 1)
    w = np.exp(lw - logsumexp(lw, 1, keepdims=True))
    return np.einsum("nk,nkh->nh", w, np.stack(ex, 1))


def quadrature(x):
    """Brute-force over a (c, log s) grid; returns (MRE predictor, posterior mean)."""
    xm, xs = x.mean(), x.std()
    cg = np.linspace(xm - 12 * xs, xm + 12 * xs, 2401)
    lsg = np.linspace(np.log(xs) - 7.0, np.log(xs) + 4.0, 2401)
    s = np.exp(lsg)
    dc, dls = cg[1] - cg[0], lsg[1] - lsg[0]
    num_mre, den_mre, num_pm, den_pm = 0.0, 0.0, 0.0, 0.0
    logs = []
    for k, b in enumerate(bank):
        P, A = b["precision"], b["A"]
        r = x[None, :] - cg[:, None]                                   # (nc, L) residual windows
        quad = np.einsum("ci,ij,cj->c", r, P, r)                       # (nc,)
        # log of p(x|k,c,s) * (1/s) * ds  with ds = s dlogs  ->  -L log s - quad/(2 s^2)
        lg = (np.log(pi[k]) - 0.5 * b["logdet"] - 0.5 * L * np.log(2 * np.pi)
              - L * lsg[None, :] - quad[:, None] / (2 * s[None, :] ** 2))
        logs.append(lg)
    mx = max(l.max() for l in logs)
    for k, b in enumerate(bank):
        A = b["A"]
        w = np.exp(logs[k] - mx) * dc * dls                             # (nc, ns)
        Ey_cs = (A @ x)[None, :] + cg[:, None] * (ONE_M - A @ ONE_L)[None, :]   # E[y|x,k,c] (nc, M)
        inv_s2 = 1.0 / s ** 2
        num_mre = num_mre + np.einsum("cs,s,ch->h", w, inv_s2, Ey_cs)
        den_mre = den_mre + np.einsum("cs,s->", w, inv_s2)
        num_pm = num_pm + np.einsum("cs,ch->h", w, Ey_cs)
        den_pm = den_pm + w.sum()
    return num_mre / den_mre, num_pm / den_pm


def main():
    rng = np.random.default_rng(SEED)
    Wf, _ = sample(bank, pi, 3, rng)
    Xq = Wf[:, :L] * np.array([[1.0], [3.0], [0.4]]) + np.array([[0.0], [5.0], [-2.0]])
    print("(a) quadrature vs closed forms (3 windows; max abs difference over the 8 horizons)")
    qa = []
    for x in Xq:
        mre_q, pm_q = quadrature(x)
        mre_c = ls_rule(x[None], 1.0)[0]
        pm_c = ls_rule(x[None], 0.0)[0]
        qa.append(dict(mre=float(np.abs(mre_q - mre_c).max()), pm=float(np.abs(pm_q - pm_c).max()),
                       mre_vs_pm=float(np.abs(mre_c - pm_c).max())))
        print(f"   |MRE_quad - tilted closed form| = {qa[-1]['mre']:.2e} ; |postmean_quad - P3 closed form| ="
              f" {qa[-1]['pm']:.2e} ; the two rules differ by {qa[-1]['mre_vs_pm']:.3e}")
    print("\n(b) Monte Carlo with random level/scale (P3 design), normalised loss, 4 x 50000 windows")
    d_all, lm_all, lt_all = [], [], []
    ss = np.random.SeedSequence(SEED + 1).spawn(4)
    for sq in ss:
        r = np.random.default_rng(sq)
        Wf, _ = sample(bank, pi, 50000, r)
        c = 10.0 * r.standard_normal(50000)[:, None]
        s = np.exp(r.uniform(np.log(0.1), np.log(10.0), 50000))[:, None]
        Wt = c + s * Wf
        X, Y = Wt[:, :L], Wt[:, L:]
        lm = rowloss(Y, ls_rule(X, 0.0)) / s[:, 0] ** 2
        lt = rowloss(Y, ls_rule(X, 1.0)) / s[:, 0] ** 2
        lm_all.append(lm)
        lt_all.append(lt)
        d_all.append(lt - lm)
    lm, lt, d = (np.concatenate(a) for a in (lm_all, lt_all, d_all))
    a, b, dd = mean_se(lm), mean_se(lt), mean_se(d)
    print(f"   posterior-mean rule (P3, exponent (L-1)/2): {a[0]:.5f}±{a[1]:.5f}")
    print(f"   1/Q-tilted rule (exponent (L+1)/2)        : {b[0]:.5f}±{b[1]:.5f}")
    print(f"   paired tilted - P3 = {dd[0]:+.5f} ± {dd[1]:.5f}  (z = {dd[0] / dd[1]:.1f})")
    print("\n(c) RevIN representation of the tilted rule: yhat(x) = xbar + sd(x) * yhat(x_norm)")
    X = Wf[:2000, :L] * 2.5 + 7.0
    xb, sd = X.mean(1, keepdims=True), X.std(1, keepdims=True)
    lhs = ls_rule(X, 1.0)
    rhs = xb + sd * ls_rule((X - xb) / sd, 1.0)
    print(f"   max |tilted(x) - [xbar + sd * tilted(x_norm)]| = {np.abs(lhs - rhs).max():.1e}")
    (CHECK / "results" / "c05_mre_check.json").write_text(json.dumps(dict(
        quadrature=qa, postmean=a, tilted=b, paired=dd, revin_repr_err=float(np.abs(lhs - rhs).max())), indent=1))


if __name__ == "__main__":
    main()
