"""Verifier: independent high-precision reference for the prototype identification cost and the simple bounds.

(1) stratified MC (by mechanism), 16e6 histories per mechanism (1.12e8 total), seeds SeedSequence(97000+l);
(2) own defensive-mixture IS per pair (proposal = mixture of Chernoff geometric means alpha in {.25,.5,.75}),
    1e6 draws per pair, seed 424242 -- a different estimator from the implementer's alpha=1/2 IS;
(3) own seed lower/upper bounds and own per-pair Chernoff-alpha (199-point grid).
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/user/ts-forecasting/original")
from vlib import Mix, seed_bounds, chernoff_bound, defensive_is_pair, stratified_mc
from closed_form_pipeline import pattern_bank

t0 = time.time()
L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
cov = np.stack([b["covariance"] for b in bank])
mix = Mix.from_joint(pi, np.zeros((K, L + M)), cov, L)
mixcov = np.einsum("k,kij->ij", pi, cov)
C, B, V = mixcov[:L, :L], mixcov[L:, :L], mixcov[L:, L:]
R_lin = float(np.trace(V - B @ np.linalg.solve(C, B.T)) / M)
out = dict(R_oracle=mix.R_oracle, R_lin=R_lin, R0=float(np.trace(V) / M))
lo, up, per = seed_bounds(mix)
out["seed_lower"] = mix.R_oracle + lo
out["seed_upper"] = mix.R_oracle + up
out["chernoff_upper_own_grid199"] = mix.R_oracle + chernoff_bound(mix)
out["BC_textbook_vs_algebra_maxrel"] = float(max(abs(t["BC"] - t["BC_alg"]) / t["BC"] for (_, _, t) in per.values()))
print(json.dumps(out), flush=True)

n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 16_000_000
# run strata with separate seeds, accumulate
res_list = []
V_mean = np.zeros(K); V_se = np.zeros(K)
Tacc = np.zeros((K, K)); Tvar = np.zeros((K, K))
for l in range(K):
    sub = Mix(pi, mix.mu, mix.C, mix.A, mix.b, mix.S)
    rng = np.random.default_rng(np.random.SeedSequence(97000 + l))
    # stratum l only: reuse stratified_mc logic inline for one stratum
    from scipy.special import logsumexp
    s1 = s2 = 0.0
    T_sum = np.zeros((K, K)); T_sq = np.zeros((K, K))
    done = 0
    chunk = 200_000
    while done < n_per:
        m_ = min(chunk, n_per - done)
        X = mix.sample_comp(l, m_, rng)
        la = mix.log_a(X)
        w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
        H = mix.h(X)
        m = np.einsum("nk,nkm->nm", w, H)
        Vv = np.einsum("nk,nk->n", w, np.sum((H - m[:, None, :]) ** 2, axis=2)) / M
        s1 += Vv.sum(); s2 += (Vv * Vv).sum()
        for k in range(K):
            for j in range(k + 1, K):
                t = w[:, k] * w[:, j] * np.sum((H[:, k] - H[:, j]) ** 2, axis=1) / M
                T_sum[k, j] += t.sum(); T_sq[k, j] += (t * t).sum()
        done += m_
    V_mean[l] = s1 / n_per
    V_se[l] = np.sqrt((s2 / n_per - V_mean[l] ** 2) / (n_per - 1))
    Tm = T_sum / n_per
    Tacc += pi[l] * Tm
    Tvar += pi[l] ** 2 * (T_sq / n_per - Tm ** 2) / (n_per - 1)
    print(f"[{time.time() - t0:.0f}s] stratum {l}: E_l[V]/M = {V_mean[l]:.6f} +- {V_se[l]:.6f}", flush=True)
ID = float(np.sum(pi * V_mean)); ID_se = float(np.sqrt(np.sum(pi ** 2 * V_se ** 2)))
out["stratified"] = dict(n_per_stratum=n_per, ID=ID, ID_se=ID_se, R_Bayes=mix.R_oracle + ID,
                         per_stratum_V=V_mean.tolist(), per_stratum_se=V_se.tolist(),
                         pairs={f"{bank[k]['name']}-{bank[j]['name']}": [float(Tacc[k, j]), float(np.sqrt(Tvar[k, j]))]
                                for k in range(K) for j in range(k + 1, K)})
print(json.dumps(out["stratified"]), flush=True)

# defensive IS, own estimator
rng = np.random.default_rng(424242)
n_is = int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000
tot = var = 0.0
pis = {}
for k in range(K):
    for j in range(k + 1, K):
        e, s = defensive_is_pair(mix, k, j, n_is, rng)
        tot += e / M; var += (s / M) ** 2
        pis[f"{bank[k]['name']}-{bank[j]['name']}"] = [e / M, s / M]
out["defensive_IS"] = dict(n_per_pair=n_is, ID=tot, ID_se=float(np.sqrt(var)), R_Bayes=mix.R_oracle + tot, pairs=pis)
impl = dict(ID_IS=0.020408417803954998, ID_IS_se=1.5823117887255314e-05, ID_MC=0.02040693993919218, ID_MC_se=4.519936723798178e-05)
out["comparison"] = dict(
    z_strat_vs_impl_IS=(ID - impl["ID_IS"]) / np.hypot(ID_se, impl["ID_IS_se"]),
    z_defIS_vs_impl_IS=(tot - impl["ID_IS"]) / np.hypot(np.sqrt(var), impl["ID_IS_se"]),
    z_strat_vs_defIS=(ID - tot) / np.hypot(ID_se, np.sqrt(var)),
    z_strat_vs_ledger_0p608656=((mix.R_oracle + ID) - 0.608656) / np.hypot(ID_se, 0.000021))
out["elapsed_s"] = time.time() - t0
json.dump(out, open(os.path.join(HERE, "out_v3_prototype_reference.json"), "w"), indent=1, default=float)
print(json.dumps(out["comparison"], indent=1), flush=True)
print(json.dumps({k: v for k, v in out.items() if k not in ("stratified", "defensive_IS")}, indent=1, default=float))
