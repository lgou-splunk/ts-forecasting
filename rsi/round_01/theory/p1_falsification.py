"""Falsification test for Proposition P1 and its tightenings on random finite Gaussian-mechanism mixtures.

Families
  generic   : K in {2,3,5,8} x L in {2,4,8} x M in {1,3}, 13 instances per cell (312), random joint SPD covariances
              (log10 condition number ~ U[0,4]), similarity mixing rho ~ U[0.05,1] towards a shared base covariance,
              random nonzero joint means (scale tau ~ logU[0.05,2]), pi ~ Dirichlet(a), a in {0.3,1,3} (floored 1e-4).
  illcond   : as generic with log10 condition number ~ U[5,8] (24 instances).
  unident   : all components share the history law (mu_x, C) but have different experts -> w = pi exactly, so
              the identification cost is exactly sum_{k<j} pi_k pi_j G_kj / M and the seed LOWER bound is exact (24).
  coincide  : components 0 and 1 share (A, b) but not the history law -> pair (0,1) contributes 0 (24).

For each instance: R_oracle, R_lin, seed lower/upper, per-pair Chernoff-alpha upper, generalised Chernoff upper,
predictor-based (regression) upper, Gaussian-weighted Cauchy-Schwarz lower, dictionary-projection lower;
importance-sampling estimate of the identification cost (primary, with SE) and plain MC with scipy densities
(independent code path, with SE); identity (a) check with joint (X,Y) samples.

usage: python p1_falsification.py SHARD NSHARDS OUTFILE
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p1_lib import (Mixture, seed_sandwich, chernoff_upper, genchernoff_upper, gcs_optimize, dict_candidates,
                    dict_lower_pair_safe, regression_features, regression_upper, regression_predict, is_pair)

MASTER_SEED = 20261205


def rand_spd(D, log10cond, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    lam = 10.0 ** (-np.linspace(0, log10cond, D))
    rng.shuffle(lam)
    return Q @ np.diag(lam) @ Q.T


def make_instance(spec, rng):
    fam, K, L, M = spec["family"], spec["K"], spec["L"], spec["M"]
    D = L + M
    lc_lo, lc_hi = (5.0, 8.0) if fam == "illcond" else (0.0, 4.0)
    base = rand_spd(D, rng.uniform(lc_lo, lc_hi), rng) * np.exp(rng.uniform(-1, 1))
    rho = rng.uniform(0.05, 1.0)
    tau = np.exp(rng.uniform(np.log(0.05), np.log(2.0)))
    covs, means = [], []
    for k in range(K):
        Ck = (1 - rho) * base + rho * rand_spd(D, rng.uniform(lc_lo, lc_hi), rng) * np.exp(rng.uniform(-1, 1))
        Ck = 0.5 * (Ck + Ck.T)
        covs.append(Ck)
        means.append(tau * rng.standard_normal(D))
    covs, means = np.array(covs), np.array(means)
    if fam == "unident":
        # common history law; different conditional laws of Y given X
        Cx = covs[0][:L, :L].copy()
        mx = means[0][:L].copy()
        for k in range(K):
            A = rng.standard_normal((M, L)) * rng.uniform(0.2, 1.5) / np.sqrt(L)
            S = rand_spd(M, rng.uniform(0, 2), rng) * np.exp(rng.uniform(-1, 1))
            b = tau * rng.standard_normal(M)
            covs[k][:L, :L] = Cx
            covs[k][L:, :L] = A @ Cx
            covs[k][:L, L:] = (A @ Cx).T
            covs[k][L:, L:] = S + A @ Cx @ A.T
            means[k][:L] = mx
            means[k][L:] = A @ mx + b
    if fam == "coincide":
        # component 1 gets the conditional law (A_0, b_0) of component 0, its own history law
        C0 = covs[0]
        A0 = np.linalg.solve(C0[:L, :L], C0[:L, L:]).T
        S0 = C0[L:, L:] - A0 @ C0[:L, L:]
        b0 = means[0][L:] - A0 @ means[0][:L]
        C1x = covs[1][:L, :L]
        covs[1][L:, :L] = A0 @ C1x
        covs[1][:L, L:] = (A0 @ C1x).T
        covs[1][L:, L:] = S0 + A0 @ C1x @ A0.T
        means[1][L:] = A0 @ means[1][:L] + b0
    a = rng.choice([0.3, 1.0, 3.0])
    pi = rng.dirichlet(np.full(K, a))
    pi = np.maximum(pi, 1e-4)
    pi /= pi.sum()
    return Mixture.from_joint(pi, means, covs, L), dict(rho=float(rho), tau=float(tau), dirichlet=float(a))


def plain_mc(mix, n, rng, chunk=50_000):
    """Independent code path: scipy multivariate_normal densities; joint (X,Y) samples for the identity check."""
    K, L, M = mix.K, mix.L, mix.M
    V_all, D_all = [], []
    done = 0
    while done < n:
        m_ = min(chunk, n - done)
        ids = rng.choice(K, size=m_, p=mix.pi)
        X = np.empty((m_, L))
        Y = np.empty((m_, M))
        for k in range(K):
            r = np.flatnonzero(ids == k)
            Z = rng.multivariate_normal(mix.mean_joint[k], mix.cov_joint[k], size=len(r), method="eigh")
            X[r], Y[r] = Z[:, :L], Z[:, L:]
        la = np.column_stack([np.log(mix.pi[k]) + multivariate_normal(mix.mu[k], mix.C[k], allow_singular=False).logpdf(X)
                              for k in range(K)])
        if la.ndim == 1:
            la = la[:, None]
        w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
        h = np.einsum("kml,nl->nkm", mix.A, X) + mix.b[None]
        m = np.einsum("nk,nkm->nm", w, h)
        V = np.einsum("nk,nk->n", w, np.sum((h - m[:, None, :]) ** 2, axis=2)) / M
        sq = np.sum((Y - m) ** 2, axis=1) / M
        trS = np.trace(mix.S, axis1=1, axis2=2)[ids] / M
        V_all.append(V)
        D_all.append(sq - trS - V)            # identity (a): E[...] = 0
        done += m_
    V = np.concatenate(V_all)
    Dd = np.concatenate(D_all)
    return (float(V.mean()), float(V.std(ddof=1) / np.sqrt(len(V))),
            float(Dd.mean()), float(Dd.std(ddof=1) / np.sqrt(len(Dd))))


def run_instance(spec, n_mc=200_000, n_is=40_000):
    rng = np.random.default_rng([MASTER_SEED, spec["index"]])
    mix, meta = make_instance(spec, rng)
    K, M = mix.K, mix.M
    t0 = time.time()
    out = dict(spec=spec, meta=meta)
    out["R_oracle"] = mix.R_oracle
    out["R_lin"] = mix.R_lin()[0]
    ro, lo, up, pairs = seed_sandwich(mix)
    out["seed_lower"], out["seed_upper"] = lo, up
    # identification-cost scale (sum of pair terms) - avoids losing tiny values when added to R_oracle ~ 1
    out["ID_seed_lower"] = float(sum(v["lower"] for v in pairs.values()))
    out["ID_seed_upper"] = float(sum(v["upper"] for v in pairs.values()))
    out["minBC"] = min(v["BC"] for v in pairs.values())
    out["maxBC"] = max(v["BC"] for v in pairs.values())
    cu, cp = chernoff_upper(mix)
    out["chernoff_upper"] = cu
    out["ID_chernoff_upper"] = float(sum(v["term"] for v in cp.values()))
    gu, gp = genchernoff_upper(mix, cp, n_starts=2, rng=np.random.default_rng([MASTER_SEED, spec["index"], 1]))
    out["genchernoff_upper"] = gu
    out["ID_genchernoff_upper"] = float(sum(v["term"] for v in gp.values()))
    feats = regression_features(mix)
    ru, rinfo = regression_upper(mix, feats)
    out["regression_upper"] = ru
    out["regression_cond"] = rinfo.get("cond")
    # lower bounds
    gcs_tot = 0.0
    dict_tot = 0.0
    amp_max = 0.0
    for k in range(K):
        for j in range(k + 1, K):
            F, Lam, eh, info = gcs_optimize(mix, k, j, maxiter=300)
            v = np.exp(F) if np.isfinite(F) else 0.0
            gcs_tot += v
            LBd, dinfo = dict_lower_pair_safe(mix, k, j, dict_candidates(mix, k, j, Lam, eh))
            dict_tot += max(LBd, v)
            amp_max = max(amp_max, dinfo.get("amp_G", 0.0))
    out["gcs_lower"] = mix.R_oracle + gcs_tot / M
    out["dict_lower"] = mix.R_oracle + dict_tot / M
    out["ID_gcs_lower"] = float(gcs_tot / M)
    out["ID_dict_lower"] = float(dict_tot / M)
    out["dict_amp_max"] = amp_max
    out["t_bounds"] = time.time() - t0
    # Monte Carlo
    t1 = time.time()
    rng_mc = np.random.default_rng([MASTER_SEED, spec["index"], 2])
    est = var = 0.0
    for k in range(K):
        for j in range(k + 1, K):
            e, s, _, _ = is_pair(mix, k, j, n_is, rng_mc)
            est += e
            var += s ** 2
    out["ID_IS"], out["ID_IS_se"] = est, float(np.sqrt(var))
    # adaptive refinement: if a non-regression bound is within 6 SE of the IS estimate, use 10x more IS samples
    ro = mix.R_oracle
    gaps = [est - out["ID_" + n] for n in ("seed_lower", "gcs_lower", "dict_lower")] + \
           [out["ID_" + n] - est for n in ("seed_upper", "chernoff_upper", "genchernoff_upper")]
    out["IS_refined"] = False
    if spec["family"] != "unident" and min(abs(g) for g in gaps) < 6 * out["ID_IS_se"]:
        est = var = 0.0
        for k in range(K):
            for j in range(k + 1, K):
                e, s, _, _ = is_pair(mix, k, j, 10 * n_is, rng_mc)
                est += e
                var += s ** 2
        out["ID_IS"], out["ID_IS_se"] = est, float(np.sqrt(var))
        out["IS_refined"] = True
    mcV, mcse, dmean, dse = plain_mc(mix, n_mc, rng_mc)
    out["ID_MC"], out["ID_MC_se"] = mcV, mcse
    out["identity_resid"], out["identity_resid_se"] = dmean, dse
    # regression predictor: independent MC check of its closed-form risk (noise-free form)
    X, ids = mix.sample_x(100_000, rng_mc)
    f = regression_predict(mix, feats, rinfo, X)
    h = mix.experts(X)
    a = np.sum((h[np.arange(len(X)), ids] - f) ** 2, axis=1) / M
    out["regression_upper_MC"] = mix.R_oracle + float(a.mean())
    out["regression_upper_MC_se"] = float(a.std(ddof=1) / np.sqrt(len(a)))
    w = mix.posterior(X)
    m = np.einsum("nk,nkm->nm", w, h)
    e2 = np.sum((f - m) ** 2, axis=1) / M          # R(f) - R_Bayes = E||f - m||^2 / M  (paired, >= 0)
    out["regression_excess_MC"] = float(e2.mean())
    out["regression_excess_MC_se"] = float(e2.std(ddof=1) / np.sqrt(len(e2)))
    if spec["family"] == "unident":
        G = sum(mix.pi[k] * mix.pi[j] * pairs[(k, j)]["G"] for k in range(K) for j in range(k + 1, K))
        out["ID_exact_unident"] = G / M
    if spec["family"] == "coincide":
        out["pair01_seed_upper"] = pairs[(0, 1)]["upper"]
        out["pair01_I"] = pairs[(0, 1)]["I"]
    out["t_mc"] = time.time() - t1
    return out


def all_specs():
    specs = []
    idx = 0
    for K in (2, 3, 5, 8):
        for L in (2, 4, 8):
            for M in (1, 3):
                for r in range(13):
                    specs.append(dict(index=idx, family="generic", K=K, L=L, M=M))
                    idx += 1
    rng = np.random.default_rng(MASTER_SEED)
    for fam in ("illcond", "unident", "coincide"):
        for r in range(24):
            specs.append(dict(index=idx, family=fam, K=int(rng.choice([2, 3, 5, 8])), L=int(rng.choice([2, 4, 8])),
                              M=int(rng.choice([1, 3]))))
            idx += 1
    return specs


if __name__ == "__main__":
    shard, nshards, outfile = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    specs = all_specs()
    # balance cost: sort by K*K*L descending and deal round-robin
    order = sorted(specs, key=lambda s: -(s["K"] ** 2) * s["L"])
    mine = [s for i, s in enumerate(order) if i % nshards == shard]
    results = []
    t0 = time.time()
    for n_, spec in enumerate(mine):
        try:
            res = run_instance(spec)
        except Exception as e:  # record and continue
            res = dict(spec=spec, error=repr(e))
        results.append(res)
        if n_ % 10 == 0:
            print(f"[shard {shard}] {n_ + 1}/{len(mine)} elapsed {time.time() - t0:.0f}s", flush=True)
            with open(outfile, "w") as fh:
                json.dump(results, fh)
    with open(outfile, "w") as fh:
        json.dump(results, fh)
    print(f"[shard {shard}] done {len(mine)} in {time.time() - t0:.0f}s", flush=True)
