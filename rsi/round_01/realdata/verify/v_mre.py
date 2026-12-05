"""Verifier check V-THEORY-1: is the right-Haar POSTERIOR-MEAN forecaster (seed P3 / implementer's f)
the minimum-risk equivariant (MRE) forecaster?

Derivation (verifier): for an equivariant rule the risk at (c, s) is s^2 * E||Z_y - f(Z_x)||^2, so the
MRE rule minimizes E||Z_y - f(Z_x)||^2 in-prior.  The generalized-Bayes rule under the right-Haar prior
for the INVARIANT loss ||y - f||^2 / s^2 is f*(x) = E[y s^-2 | x] / E[s^-2 | x].  With
E[s^-2 | x, k] = (L-1)/Q_k(x) and E[y s^-2 | x, k] = m_k(x) E[s^-2 | x, k] (GLS mean independent of s),
    f*(x) = sum_k w_k Q_k^-1 m_k / sum_k w_k Q_k^-1,
which differs from the posterior mean sum_k w_k m_k whenever the Q_k differ.  This script measures the
paired in-prior nMSE difference between the two on the seed benchmark (B-loc-scale) with two seeds,
and checks that the verifier's anchored-difference implementation reproduces the seed formula.
"""
import json
import sys
import time

sys.path.insert(0, "/home/user/ts-forecasting/original")
sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
import numpy as np
from scipy.special import logsumexp
from closed_form_pipeline import pattern_bank, sample
from v_common import AnchoredHaar, L, M, T

t0 = time.time()
bank = pattern_bank(L, M)
covs = np.stack([b["covariance"] for b in bank])
names = [b["name"] for b in bank]
K = len(bank)
pi = np.full(K, 1 / K)
ah = AnchoredHaar(covs)


def seed_formula(X):
    """Seed P3 formula, re-typed from its documented statement (gate and expert)."""
    one = np.ones(L)
    lg, mus = [], []
    for b in bank:
        P = b["precision"]; A = b["A"]; a = P @ one; den = one @ a
        Pt = P - np.outer(a, a) / den
        Q = np.einsum("ni,ij,nj->n", X, Pt, X)
        lg.append(np.log(1 / K) - 0.5 * b["logdet"] - 0.5 * np.log(den) - 0.5 * (L - 1) * np.log(Q))
        chat = X @ a / den
        mus.append(X @ A.T + chat[:, None] * (np.ones(M) - A @ one)[None, :])
    lg = np.stack(lg, 1)
    w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
    return np.einsum("nk,nkm->nm", w, np.stack(mus, 1)), w


out = {}
for seed, n in [(4242, 200_000), (20261205, 400_000)]:
    rng = np.random.default_rng(seed)
    Z, ids = sample(bank, pi, n, rng)
    c = rng.normal(0, 10, size=(n, 1))
    s = np.exp(rng.uniform(np.log(0.1), np.log(10), size=(n, 1)))
    W = c + s * Z
    X, Y = W[:, :L], W[:, L:]
    res = {}
    pm, w_pm, pm_seed = [], [], []
    mre = []
    for i in range(0, n, 50_000):
        m1, w1 = ah.mean(X[i:i + 50_000], np.log(pi))
        m2, _ = ah.mean(X[i:i + 50_000], np.log(pi), mre=True)
        pm.append(m1); mre.append(m2)
        if i == 0:
            ms, ws = seed_formula(X[:20_000])
            res["max_abs_diff_vs_seed_formula_mean"] = float(np.max(np.abs(ms - m1[:20_000]) / s[:20_000]))
            res["max_abs_diff_vs_seed_formula_weights"] = float(np.max(np.abs(ws - w1[:20_000])))
    pm = np.concatenate(pm); mre = np.concatenate(mre)
    l_pm = np.mean((Y - pm) ** 2, 1) / s[:, 0] ** 2
    l_mre = np.mean((Y - mre) ** 2, 1) / s[:, 0] ** 2
    d = l_mre - l_pm
    res.update(n=n, seed=seed, nMSE_posterior_mean=float(l_pm.mean()), se_pm=float(l_pm.std(ddof=1) / np.sqrt(n)),
               nMSE_MRE_wQinv=float(l_mre.mean()), se_mre=float(l_mre.std(ddof=1) / np.sqrt(n)),
               paired_diff_MRE_minus_PM=float(d.mean()), paired_se=float(d.std(ddof=1) / np.sqrt(n)),
               paired_t=float(d.mean() / (d.std(ddof=1) / np.sqrt(n))),
               by_mechanism={names[k]: dict(pm=float(l_pm[ids == k].mean()), mre=float(l_mre[ids == k].mean()))
                             for k in range(K)})
    # equivariance of the MRE rule
    a0, b0 = 3.7, 2.2
    e1 = ah.mean(a0 + b0 * X[:2000], np.log(pi), mre=True)[0]
    e2 = a0 + b0 * mre[:2000]
    res["mre_equivariance_max_rel_err"] = float(np.max(np.abs(e1 - e2)) / np.max(np.abs(e2)))
    # the in-prior optimal equivariant rule must also beat any OTHER equivariant mixture-weight
    # exponent; scan r in w_k Q_k^-r to show the minimum is at r = 1 (numerical sanity check)
    scan = {}
    ll, mu, Q, deg = ah.parts(X[:100_000])
    for r in (0.0, 0.5, 1.0, 1.5, 2.0):
        w = ah.weights(ll, deg, np.log(pi), r, Q)
        mm = np.einsum("nk,nkm->nm", w, mu)
        scan[str(r)] = float((np.mean((Y[:100_000] - mm) ** 2, 1) / s[:100_000, 0] ** 2).mean())
    res["exponent_scan_first100k"] = scan
    out[f"seed{seed}"] = res
    print(json.dumps(res, indent=1), flush=True)

out["seconds"] = time.time() - t0
json.dump(out, open("/home/user/ts-forecasting/rsi/round_01/realdata/verify/v_mre_results.json", "w"), indent=2)
