"""Verifier falsification test of P1 + tightened bounds for L in {4, 8} with an independent IS reference.

Reference: own defensive-mixture IS per pair (proposal = equal mixture of the normalised Chernoff geometric means with
alpha in {0.25, 0.5, 0.75}; bounded weight), n_per_pair draws (seed SeedSequence(6660000+index)), plus own stratified
plain MC as a second estimator.  Bounds from the implementer's p1_lib.  Instances from the verifier's own generator
(v1_p1_quadrature.make with L overridden), families generic / separated / nested / coincide / unident.

usage: python v2_p1_highdim.py SHARD NSHARDS N
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
from vlib import Mix, seed_bounds, defensive_is_pair
import p1_lib as P1
from v1_p1_quadrature import rand_spd


def make(index):
    rng = np.random.default_rng(np.random.SeedSequence(6660000 + index))
    fam = ["generic", "generic", "separated", "nested", "unident", "coincide"][index % 6]
    L = [4, 8][(index // 6) % 2]
    K = [3, 5, 8][(index // 12) % 3]
    M = [1, 3][(index // 36) % 2]
    D = L + M
    base = rand_spd(D, rng.uniform(0, 3), rng)
    rho = rng.uniform(0.05, 1.0)
    tau = np.exp(rng.uniform(np.log(0.05), np.log(2.0))) if fam != "separated" else rng.uniform(1.5, 3.0)
    covs, means = [], []
    for k in range(K):
        sc = np.exp(rng.uniform(-1.5, 1.5)) if fam != "nested" else np.exp(rng.uniform(-4.0, 1.0))
        Ck = (1 - rho) * base + rho * rand_spd(D, rng.uniform(0, 3), rng) * sc
        covs.append(0.5 * (Ck + Ck.T)); means.append(tau * rng.standard_normal(D))
    covs, means = np.array(covs), np.array(means)
    if fam == "unident":
        Cx, mx = covs[0][:L, :L].copy(), means[0][:L].copy()
        for k in range(K):
            A = rng.standard_normal((M, L)) / np.sqrt(L)
            S = rand_spd(M, 1.0, rng) * np.exp(rng.uniform(-1, 1))
            covs[k][:L, :L] = Cx; covs[k][L:, :L] = A @ Cx; covs[k][:L, L:] = (A @ Cx).T
            covs[k][L:, L:] = S + A @ Cx @ A.T
            means[k][:L] = mx; means[k][L:] = A @ mx + rng.standard_normal(M)
    if fam == "coincide":
        C0 = covs[0]
        A0 = np.linalg.solve(C0[:L, :L], C0[:L, L:]).T
        S0 = C0[L:, L:] - A0 @ C0[:L, L:]
        b0 = means[0][L:] - A0 @ means[0][:L]
        C1x = covs[1][:L, :L]
        covs[1][L:, :L] = A0 @ C1x; covs[1][:L, L:] = (A0 @ C1x).T
        covs[1][L:, L:] = S0 + A0 @ C1x @ A0.T
        means[1][L:] = A0 @ means[1][:L] + b0
    pi = rng.dirichlet(np.full(K, rng.choice([0.3, 1.0, 3.0])))
    pi = np.maximum(pi, 1e-3); pi /= pi.sum()
    return fam, L, K, M, pi, means, covs


def run(index, n_is):
    t0 = time.time()
    fam, L, K, M, pi, means, covs = make(index)
    mine = Mix.from_joint(pi, means, covs, L)
    th = P1.Mixture.from_joint(pi, means, covs, L)
    out = dict(index=index, family=fam, L=L, K=K, M=M)
    rng = np.random.default_rng(np.random.SeedSequence(6660000 + index, spawn_key=(1,)))
    est = var = 0.0
    for k in range(K):
        for j in range(k + 1, K):
            e, s = defensive_is_pair(mine, k, j, n_is, rng)
            est += e / M; var += (s / M) ** 2
    out["ID_IS"], out["ID_IS_se"] = float(est), float(np.sqrt(var))
    if fam == "unident":
        ex = 0.0
        for k in range(K):
            for j in range(k + 1, K):
                dA = mine.A[k] - mine.A[j]; db = mine.b[k] - mine.b[j]
                G = sum(mine.pi[l] * (np.trace(dA @ mine.C[l] @ dA.T) + np.sum((dA @ mine.mu[l] + db) ** 2)) for l in range(K))
                ex += mine.pi[k] * mine.pi[j] * G
        out["ID_exact_unident"] = float(ex / M)
    lo, up, _ = seed_bounds(mine)
    out["own_seed_lower"], out["own_seed_upper"] = lo, up
    _, _, _, pp = P1.seed_sandwich(th)
    out["impl_seed_lower"] = float(sum(v["lower"] for v in pp.values()))
    out["impl_seed_upper"] = float(sum(v["upper"] for v in pp.values()))
    cu, cp = P1.chernoff_upper(th)
    out["impl_chernoff"] = float(sum(v["term"] for v in cp.values()))
    gu, gp = P1.genchernoff_upper(th, cp, n_starts=2, rng=np.random.default_rng(index))
    out["impl_genchernoff"] = float(sum(v["term"] for v in gp.values()))
    feats = P1.regression_features(th)
    ru, rinfo = P1.regression_upper(th, feats)
    out["impl_regression"] = float(ru - th.R_oracle)
    out["regression_cond"] = float(rinfo.get("cond", np.nan))
    gcs = dct = 0.0
    for k in range(K):
        for j in range(k + 1, K):
            F, Lam, eh, info = P1.gcs_optimize(th, k, j, maxiter=300)
            v = np.exp(F) if np.isfinite(F) else 0.0
            gcs += v
            LBd, _ = P1.dict_lower_pair_safe(th, k, j, P1.dict_candidates(th, k, j, Lam, eh))
            dct += max(LBd, v)
    out["impl_gcs_lower"], out["impl_dict_lower"] = gcs / M, dct / M
    # paired MC excess of the regression predictor (so that the regression bound is tested with a tight reference)
    Xs, ids = th.sample_x(200_000, rng)
    f = P1.regression_predict(th, feats, rinfo, Xs)
    la = mine.log_a(Xs)
    w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
    m = np.einsum("nk,nkm->nm", w, mine.h(Xs))
    e2 = np.sum((f - m) ** 2, axis=1) / M
    out["regression_excess_MC"], out["regression_excess_MC_se"] = float(e2.mean()), float(e2.std(ddof=1) / np.sqrt(len(e2)))
    se = max(out["ID_IS_se"], 1e-300)
    sl = {}
    for nm in ("own_seed_lower", "impl_seed_lower", "impl_gcs_lower", "impl_dict_lower"):
        sl[nm] = (out["ID_IS"] - out[nm]) / se
    for nm in ("own_seed_upper", "impl_seed_upper", "impl_chernoff", "impl_genchernoff", "impl_regression"):
        sl[nm] = (out[nm] - out["ID_IS"]) / se
    # regression: implied ID = (R(f)-R_oracle) - excess must equal ID -> z with both SEs
    out["regression_implied_ID_z"] = float((out["impl_regression"] - out["regression_excess_MC"] - out["ID_IS"]) /
                                           np.hypot(se, out["regression_excess_MC_se"]))
    out["slack_SE"] = sl
    out["ratio"] = {nm: (out[nm] / out["ID_IS"] if out["ID_IS"] > 0 else None) for nm in sl}
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    shard, nsh, N = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    n_is = int(sys.argv[4]) if len(sys.argv) > 4 else 200_000
    res = []
    for idx in range(N):
        if idx % nsh != shard:
            continue
        try:
            r = run(idx, n_is)
        except Exception as e:
            import traceback
            r = dict(index=idx, error=repr(e), tb=traceback.format_exc())
        res.append(r)
        print(json.dumps({k: r.get(k) for k in ("index", "family", "L", "K", "M", "ID_IS", "ID_IS_se", "seconds", "error")}),
              "minslack", None if "slack_SE" not in r else round(min(r["slack_SE"].values()), 2), flush=True)
        json.dump(res, open(os.path.join(HERE, f"out_v2_highdim_shard{shard}.json"), "w"), indent=1, default=float)
