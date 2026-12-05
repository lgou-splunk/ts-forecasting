"""Verifier falsification test of P1 and ALL tightened bounds against a DETERMINISTIC quadrature truth (L = 1, 2).

Truth: T_kj = E[w_k w_j g_kj] by trapezoidal quadrature (spectrally accurate for these analytic integrands):
  L = 1: direct integral of a_k a_j g / p on a uniform grid (two resolutions, must agree);
  L = 2: Rao-Blackwell form T_kj = pi_k int p_k w_j g, computed on a whitened grid of p_k, AND independently
         T_kj = pi_j int p_j w_k g on the whitened grid of p_j (two different grids/coordinates must agree).
Bounds: own implementation (seed lower/upper, Chernoff-alpha) and the implementer's p1_lib (seed, Chernoff,
generalised Chernoff, Gaussian-weighted C-S, dictionary projection, regression) -- all compared on the ID scale.
Instances: own generator and seeds (SeedSequence(5550000 + index)), families generic / separated / nested /
unident / coincide; nonzero means, random pi.

usage: python v1_p1_quadrature.py SHARD NSHARDS
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vlib import Mix, seed_bounds, chernoff_bound
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import p1_lib as P1


def rand_spd(D, lc, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((D, D)))
    lam = 10.0 ** rng.uniform(-lc, 0, size=D)
    lam[0], lam[-1] = 1.0, 10.0 ** (-lc)
    return Q @ np.diag(lam) @ Q.T


def make(index):
    rng = np.random.default_rng(np.random.SeedSequence(5550000 + index))
    fam = ["generic", "generic", "separated", "nested", "unident", "coincide"][index % 6]
    L = 1 + (index // 6) % 2
    K = [2, 3, 5, 8][(index // 12) % 4]
    M = [1, 3][(index // 48) % 2]
    D = L + M
    lc_max = 3.0 if L == 2 else 2.0
    base = rand_spd(D, rng.uniform(0, lc_max), rng)
    rho = rng.uniform(0.05, 1.0)
    tau = np.exp(rng.uniform(np.log(0.05), np.log(3.0))) if fam != "separated" else rng.uniform(3.0, 6.0)
    covs, means = [], []
    for k in range(K):
        sc = np.exp(rng.uniform(-1.5, 1.5)) if fam != "nested" else np.exp(rng.uniform(-4.0, 1.0))
        Ck = (1 - rho) * base + rho * rand_spd(D, rng.uniform(0, lc_max), rng) * sc
        covs.append(0.5 * (Ck + Ck.T))
        means.append(tau * rng.standard_normal(D))
    covs, means = np.array(covs), np.array(means)
    if fam == "unident":
        Cx, mx = covs[0][:L, :L].copy(), means[0][:L].copy()
        for k in range(K):
            A = rng.standard_normal((M, L))
            S = rand_spd(M, 1.0, rng) * np.exp(rng.uniform(-1, 1))
            covs[k][:L, :L] = Cx
            covs[k][L:, :L] = A @ Cx; covs[k][:L, L:] = (A @ Cx).T
            covs[k][L:, L:] = S + A @ Cx @ A.T
            means[k][:L] = mx
            means[k][L:] = A @ mx + rng.standard_normal(M)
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


def truth_L1(mix, n_pts):
    sd = np.sqrt(mix.C[:, 0, 0])
    lo = np.min(mix.mu[:, 0] - 40 * sd); hi = np.max(mix.mu[:, 0] + 40 * sd)
    x = np.linspace(lo, hi, n_pts)[:, None]
    h = x[1, 0] - x[0, 0]
    la = mix.log_a(x)
    lp = logsumexp(la, axis=1)
    H = mix.h(x)
    T = np.zeros((mix.K, mix.K))
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            g = np.sum((H[:, k] - H[:, j]) ** 2, axis=1)
            T[k, j] = h * np.sum(np.exp(la[:, k] + la[:, j] - lp) * g)
    return T


def truth_L2(mix, hstep=0.02, R=14.0, chunk=400_000):
    """returns two estimates of T (from stratum k and from stratum j)."""
    K = mix.K
    z1 = np.arange(-R, R + 1e-12, hstep)
    Z = np.stack(np.meshgrid(z1, z1, indexing="ij"), -1).reshape(-1, 2)
    phi = np.exp(-0.5 * np.sum(Z * Z, axis=1)) / (2 * np.pi) * hstep ** 2
    TA = np.zeros((K, K)); TB = np.zeros((K, K))
    for s in range(K):
        acc = np.zeros(K * K)
        for i0 in range(0, len(Z), chunk):
            zz = Z[i0:i0 + chunk]
            X = mix.mu[s] + zz @ mix.Lc[s].T
            la = mix.log_a(X)
            w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
            H = mix.h(X)
            ph = phi[i0:i0 + chunk]
            for j in range(K):
                if j == s:
                    continue
                g = np.sum((H[:, s] - H[:, j]) ** 2, axis=1)
                acc[s * K + j] += np.sum(ph * w[:, j] * g)
        for j in range(K):
            if j == s:
                continue
            val = mix.pi[s] * acc[s * K + j]
            if s < j:
                TA[s, j] = val            # from stratum k = s
            else:
                TB[j, s] = val            # from stratum j = s
    return TA, TB


def run(index):
    t0 = time.time()
    fam, L, K, M, pi, means, covs = make(index)
    mine = Mix.from_joint(pi, means, covs, L)
    theirs = P1.Mixture.from_joint(pi, means, covs, L)
    out = dict(index=index, family=fam, L=L, K=K, M=M)
    if L == 1:
        Ta = truth_L1(mine, 400_001)
        Tb = truth_L1(mine, 200_001)
    else:
        Ta, Tb = truth_L2(mine, 0.02)
    iu = np.triu_indices(K, 1)
    rel = np.abs(Ta[iu] - Tb[iu]) / np.maximum(np.abs(Ta[iu]), 1e-300)
    out["truth_pair_relerr_max"] = float(rel.max())
    if L == 2 and rel.max() > 1e-8:
        Ta2, Tb2 = truth_L2(mine, 0.01)
        rel2 = np.abs(Ta2[iu] - Tb2[iu]) / np.maximum(np.abs(Ta2[iu]), 1e-300)
        out["truth_pair_relerr_max_refined"] = float(rel2.max())
        Ta, Tb = Ta2, Tb2
    T = 0.5 * (Ta + Tb)
    ID = float(T[iu].sum() / M)
    ID_err = float(np.sum(np.abs(Ta[iu] - Tb[iu])) / M)       # crude error bar of the truth
    out["ID_true"], out["ID_true_err"] = ID, ID_err
    lo, up, per = seed_bounds(mine)
    out["own_seed_lower"], out["own_seed_upper"] = lo, up
    out["own_chernoff"] = chernoff_bound(mine)
    ro, plo, pup, ppairs = P1.seed_sandwich(theirs)
    out["impl_seed_lower"] = float(sum(v["lower"] for v in ppairs.values()))
    out["impl_seed_upper"] = float(sum(v["upper"] for v in ppairs.values()))
    cu, cp = P1.chernoff_upper(theirs)
    out["impl_chernoff"] = float(sum(v["term"] for v in cp.values()))
    gu, gp = P1.genchernoff_upper(theirs, cp, n_starts=2, rng=np.random.default_rng(index))
    out["impl_genchernoff"] = float(sum(v["term"] for v in gp.values()))
    feats = P1.regression_features(theirs)
    ru, rinfo = P1.regression_upper(theirs, feats)
    out["impl_regression"] = float(ru - theirs.R_oracle)
    out["regression_cond"] = float(rinfo.get("cond", np.nan))
    gcs = dct = 0.0
    for k in range(K):
        for j in range(k + 1, K):
            F, Lam, eh, info = P1.gcs_optimize(theirs, k, j, maxiter=300)
            v = np.exp(F) if np.isfinite(F) else 0.0
            gcs += v
            LBd, dinfo = P1.dict_lower_pair_safe(theirs, k, j, P1.dict_candidates(theirs, k, j, Lam, eh))
            dct += max(LBd, v)
    out["impl_gcs_lower"] = gcs / M
    out["impl_dict_lower"] = dct / M
    # R_Bayes <= R_lin
    out["R_lin_minus_oracle"] = float(theirs.R_lin()[0] - theirs.R_oracle)
    # validity checks with a tolerance for the truth error and floating point
    tol = 10 * ID_err + 1e-9 * ID + 1e-300
    viol = {}
    for nm in ("own_seed_lower", "impl_seed_lower", "impl_gcs_lower", "impl_dict_lower"):
        viol[nm] = float((out[nm] - ID) / max(ID, 1e-300))              # must be <= 0
    for nm in ("own_seed_upper", "impl_seed_upper", "own_chernoff", "impl_chernoff", "impl_genchernoff", "impl_regression"):
        viol[nm] = float((ID - out[nm]) / max(ID, 1e-300))              # must be <= 0
    out["rel_violation"] = viol
    out["violated"] = [nm for nm in viol if viol[nm] * max(ID, 1e-300) > tol]
    out["ratios"] = {nm: float(out[nm] / ID) if ID > 0 else None for nm in viol}
    out["seconds"] = time.time() - t0
    return out


if __name__ == "__main__":
    shard, nsh = int(sys.argv[1]), int(sys.argv[2])
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 192
    res = []
    for idx in range(N):
        if idx % nsh != shard:
            continue
        try:
            r = run(idx)
        except Exception as e:
            r = dict(index=idx, error=repr(e))
        res.append(r)
        print(json.dumps({k: r.get(k) for k in ("index", "family", "L", "K", "M", "ID_true", "truth_pair_relerr_max", "violated", "seconds", "error")}), flush=True)
        json.dump(res, open(os.path.join(HERE, f"out_v1_quadrature_shard{shard}.json"), "w"), indent=1, default=float)
