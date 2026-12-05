"""Tightened P1 bounds on the prototype bank (K=7, L=16, M=8, pi uniform).

Upper bounds: seed (Bhattacharyya, alpha=1/2) -> per-pair Chernoff-alpha -> generalised (multi-component) Chernoff
              -> [LP over positive combinations of exponential majorants: numerically equal to Chernoff, as the
                 minimax argument in theory_note.md predicts] -> predictor-based (regression) upper bounds.
Lower bounds: seed (Cauchy-Schwarz, h=1) -> Gaussian-weighted Cauchy-Schwarz (one optimised Gaussian per pair)
              -> dictionary projection (14 Gaussian functions per pair).
Reference: importance-sampling estimate of the identification cost per pair (and plain MC), with SEs.
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p1_lib import (prototype_mixture, seed_sandwich, chernoff_upper, genchernoff_upper, lp_upper, gcs_optimize,
                    dict_candidates, dict_lower_pair_safe, regression_upper, regression_predict, is_pair,
                    mc_identification, _pair_ints)

t0 = time.time()
mix, bank = prototype_mixture()
K, L, M = mix.K, mix.L, mix.M
names = mix.names
res = dict(R_oracle=mix.R_oracle, R_lin=mix.R_lin()[0], R0=mix.R_lin()[1])

ro, lo, up, pairs = seed_sandwich(mix)
res["seed_lower"], res["seed_upper"] = lo, up
cu, cp = chernoff_upper(mix)
res["chernoff_upper"] = cu
gu, gp = genchernoff_upper(mix, cp, n_starts=4, rng=np.random.default_rng(7))
res["genchernoff_upper"] = gu
lu, lp = lp_upper(mix, gp)
res["lp_majorant_upper"] = lu
print(f"[{time.time() - t0:.0f}s] upper bounds done", flush=True)

# regression (predictor-based) upper bounds, three dictionary sizes
z = (np.zeros((L, L)), np.zeros(L), 0.0)


def build(taus, pair_taus):
    feats = [z]
    for k in range(K):
        for t in taus:
            feats.append((t * mix.P[k], np.zeros(L), 0.0))
    for k in range(K):
        for j in range(k + 1, K):
            for t in pair_taus:
                feats.append((t * 0.5 * (mix.P[k] + mix.P[j]), np.zeros(L), 0.0))
    return feats


dicts = {"reg43": ([0.02, 0.05, 0.1, 0.2, 0.4, 0.8], []),
         "reg85": ([0.02, 0.05, 0.1, 0.2, 0.4, 0.8], [0.1, 0.4]),
         "reg127": ([0.02, 0.05, 0.1, 0.2, 0.4, 0.8], [0.05, 0.1, 0.2, 0.4])}
res["regression"] = {}
rng_v = np.random.default_rng(2026)
Xv, idv = mix.sample_x(300_000, rng_v)
hv = mix.experts(Xv)
wv = mix.posterior(Xv)
mv = np.einsum("nk,nkm->nm", wv, hv)
for name, (taus, ptaus) in dicts.items():
    feats = build(taus, ptaus)
    ru, info = regression_upper(mix, feats)
    f = regression_predict(mix, feats, info, Xv)
    a = np.sum((hv[np.arange(len(Xv)), idv] - f) ** 2, axis=1) / M
    e2 = np.sum((mv - f) ** 2, axis=1) / M
    res["regression"][name] = dict(n_features=len(feats), upper=ru, cond=info["cond"],
                                   MC_risk=float(mix.R_oracle + a.mean()), MC_risk_se=float(a.std(ddof=1) / np.sqrt(len(a))),
                                   MC_excess_over_Bayes=float(e2.mean()), MC_excess_se=float(e2.std(ddof=1) / np.sqrt(len(e2))))
print(f"[{time.time() - t0:.0f}s] regression bounds done", flush=True)

# lower bounds
gcs_pairs, dict_pairs = {}, {}
for k in range(K):
    for j in range(k + 1, K):
        F, Lam, eh, info = gcs_optimize(mix, k, j, maxiter=800)
        gcs_pairs[(k, j)] = float(np.exp(F) / M)
        LBd, dinfo = dict_lower_pair_safe(mix, k, j, dict_candidates(mix, k, j, Lam, eh))
        dict_pairs[(k, j)] = max(float(LBd / M), gcs_pairs[(k, j)])
        # independent MC check of the final dictionary function's two integrals (b and G) for the largest pairs
res["gcs_lower"] = mix.R_oracle + sum(gcs_pairs.values())
res["dict_lower"] = mix.R_oracle + sum(dict_pairs.values())
print(f"[{time.time() - t0:.0f}s] lower bounds done", flush=True)

# reference: importance sampling per pair (400k per pair) and plain MC (1e6)
rng = np.random.default_rng(31415)
ISp = {}
tot = var = two = var2 = 0.0
for k in range(K):
    for j in range(k + 1, K):
        e, s, e2c, s2c = is_pair(mix, k, j, 400_000, rng)
        ISp[(k, j)] = (e, s, e2c, s2c)
        tot += e; var += s ** 2; two += e2c; var2 += s2c ** 2
res["ID_IS"], res["ID_IS_se"] = tot, float(np.sqrt(var))
res["R_Bayes_IS"] = mix.R_oracle + tot
res["two_component_ID_IS"], res["two_component_ID_IS_se"] = two, float(np.sqrt(var2))
mcm, mcs, _ = mc_identification(mix, 1_000_000, np.random.default_rng(27182))
res["ID_MC"], res["ID_MC_se"] = mcm, mcs
res["R_Bayes_MC"] = mix.R_oracle + mcm
print(f"[{time.time() - t0:.0f}s] reference done", flush=True)

ID = res["ID_IS"]
summary = []
for nm in ("seed_lower", "gcs_lower", "dict_lower"):
    summary.append((nm, res[nm], (res[nm] - mix.R_oracle) / ID, (ID - (res[nm] - mix.R_oracle)) / res["ID_IS_se"]))
for nm in ("seed_upper", "chernoff_upper", "genchernoff_upper", "lp_majorant_upper"):
    summary.append((nm, res[nm], (res[nm] - mix.R_oracle) / ID, ((res[nm] - mix.R_oracle) - ID) / res["ID_IS_se"]))
for nm, v in res["regression"].items():
    summary.append(("regression_" + nm, v["upper"], (v["upper"] - mix.R_oracle) / ID, ((v["upper"] - mix.R_oracle) - ID) / res["ID_IS_se"]))
res["summary"] = [dict(bound=a, value=b, ID_ratio_to_truth=c, slack_in_IS_SE=d) for a, b, c, d in summary]

per_pair = []
for k in range(K):
    for j in range(k + 1, K):
        e, s, e2c, s2c = ISp[(k, j)]
        per_pair.append(dict(pair=f"{names[k]}-{names[j]}", truth_IS=e, truth_se=s, two_component=e2c,
                             seed_lower=pairs[(k, j)]["lower"], gcs_lower=gcs_pairs[(k, j)], dict_lower=dict_pairs[(k, j)],
                             seed_upper=pairs[(k, j)]["upper"], chernoff=cp[(k, j)]["term"], alpha=cp[(k, j)]["alpha"],
                             genchernoff=gp[(k, j)]["term"], lp=lp[(k, j)]["term"]))
per_pair.sort(key=lambda d: -d["truth_IS"])
res["per_pair"] = per_pair
res["elapsed_s"] = time.time() - t0

with open(os.path.join(HERE, "out", "p1_prototype_tighten.json"), "w") as fh:
    json.dump(res, fh, indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k not in ("per_pair",)}, indent=1, default=float))
print("per pair (x1e3, per step): truth | lowers seed gcs dict | uppers seed chern genchern lp")
for d in per_pair:
    print(f"{d['pair']:>30s} {1e3 * d['truth_IS']:7.3f}+-{1e3 * d['truth_se']:.3f} | {1e3 * d['seed_lower']:6.3f} {1e3 * d['gcs_lower']:6.3f} "
          f"{1e3 * d['dict_lower']:6.3f} | {1e3 * d['seed_upper']:6.3f} {1e3 * d['chernoff']:6.3f} {1e3 * d['genchernoff']:6.3f} {1e3 * d['lp']:6.3f}")
