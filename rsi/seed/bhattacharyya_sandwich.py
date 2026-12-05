"""Closed-form sandwich for the Bayes risk of a finite Gaussian-mechanism mixture.

Identity (law of total variance, exact):
  R_Bayes = R_oracle + (1/M) * sum_{k<j} E_x[ w_k(x) w_j(x) ||m_k(x) - m_j(x)||^2 ].
With a_k = pi_k p_k(x), p = sum_l a_l, g = ||m_k - m_j||^2:
  E_x[w_k w_j g] = int a_k a_j g / p dx.
Upper:  p >= a_k + a_j and ab/(a+b) <= sqrt(ab)/2  =>  <= (1/2) sqrt(pi_k pi_j) I_kj
Lower:  Cauchy-Schwarz with int p g = G_kj          =>  >= pi_k pi_j I_kj^2 / G_kj
where I_kj = int sqrt(p_k p_j) g dx = BC_kj [tr(dA S_kj dA^T) + ||dA mu_kj + db||^2]
is elementary (Bhattacharyya coefficient times a Gaussian quadratic moment), and
G_kj = E_mix ||m_k - m_j||^2 is elementary.  Everything is closed form.
"""
import os, sys, json
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "original"))
from closed_form_pipeline import pattern_bank, sample, bayes_prediction

def gaussian_bank_moments(bank, L):
    out = []
    for it in bank:
        S = it["covariance"]
        C = S[:L, :L]
        out.append(dict(C=C, P=np.linalg.inv(C), A=it["A"], mu=np.zeros(L), b=np.zeros(it["A"].shape[0]),
                        S=it["S"], logdet=np.linalg.slogdet(C)[1]))
    return out

def sandwich(mom, pi, M):
    K = len(mom)
    oracle = sum(p * np.trace(m["S"]) for p, m in zip(pi, mom)) / M
    # mixture second moment of x (zero means here, general formula kept)
    mubar = sum(p * m["mu"] for p, m in zip(pi, mom))
    Exx = sum(p * (m["C"] + np.outer(m["mu"], m["mu"])) for p, m in zip(pi, mom))
    up = lo = 0.0
    pairs = {}
    for k in range(K):
        for j in range(k + 1, K):
            mk, mj = mom[k], mom[j]
            Pkj = 0.5 * (mk["P"] + mj["P"])
            Skj = np.linalg.inv(Pkj)
            mukj = Skj @ (0.5 * (mk["P"] @ mk["mu"] + mj["P"] @ mj["mu"]))
            Cbar = 0.5 * (mk["C"] + mj["C"])
            dmu = mk["mu"] - mj["mu"]
            DB = dmu @ np.linalg.solve(Cbar, dmu) / 8 + 0.5 * (np.linalg.slogdet(Cbar)[1] - 0.5 * (mk["logdet"] + mj["logdet"]))
            BC = np.exp(-DB)
            dA = mk["A"] - mj["A"]; db = mk["b"] - mj["b"]
            I = BC * (np.trace(dA @ Skj @ dA.T) + np.sum((dA @ mukj + db) ** 2))
            G = np.trace(dA @ Exx @ dA.T) + 2 * db @ (dA @ mubar) + db @ db
            u = 0.5 * np.sqrt(pi[k] * pi[j]) * I / M
            l = pi[k] * pi[j] * I ** 2 / G / M if G > 0 else 0.0
            up += u; lo += l
            pairs[(k, j)] = dict(BC=float(BC), I=float(I), G=float(G), upper=float(u), lower=float(l))
    return oracle, oracle + lo, oracle + up, pairs

def mc_pairwise(bank, pi, n, seed, L):
    rng = np.random.default_rng(seed)
    X, ids = sample(bank, pi, n, rng)
    mean, var, w, ex = bayes_prediction(X[:, :L], bank, pi)
    M = ex.shape[2]
    K = len(bank)
    pair = np.zeros((K, K))
    for k in range(K):
        for j in range(k + 1, K):
            v = w[:, k] * w[:, j] * np.sum((ex[:, k] - ex[:, j]) ** 2, axis=1) / M
            pair[k, j] = v.mean()
    total = var.mean(axis=1)
    return total.mean(), total.std(ddof=1) / np.sqrt(n), pair

if __name__ == "__main__":
    L, M = 16, 8
    bank = pattern_bank(L, M)
    names = [b["name"] for b in bank]
    pi = np.full(len(bank), 1 / len(bank))
    mom = gaussian_bank_moments(bank, L)
    oracle, lower, upper, pairs = sandwich(mom, pi, M)
    mix = sum(p * it["covariance"] for p, it in zip(pi, bank))
    C, B = mix[:L, :L], mix[L:, :L]
    R0 = np.trace(mix[L:, L:]) / M
    Rlin = np.trace(mix[L:, L:] - B @ np.linalg.solve(C, B.T)) / M
    est, se, pair_mc = 0, 0, None
    ests = []
    for s in range(5):
        e, sd, pm = mc_pairwise(bank, pi, 200_000, 1000 + s, L)
        ests.append(e); pair_mc = pm if pair_mc is None else pair_mc + pm
    pair_mc /= 5
    est = float(np.mean(ests)); se = float(np.std(ests, ddof=1) / np.sqrt(len(ests)))
    print(json.dumps(dict(R0=R0, R_lin=Rlin, R_oracle=oracle, closed_form_lower=lower, closed_form_upper=upper,
                          upper_min_with_lin=min(upper, Rlin), R_Bayes_MC=est, R_Bayes_MC_se_between_batches=se,
                          id_cost_MC=est - oracle, id_cost_lower=lower - oracle, id_cost_upper=upper - oracle), indent=2))
    print("pair  BC  I  G  lower  MC  upper  (all per-step, x1e3)")
    for (k, j), d in sorted(pairs.items(), key=lambda kv: -pair_mc[kv[0]]):
        print(f"{names[k]:>15s}-{names[j]:<15s} BC={d['BC']:.3e}  lower={1e3*d['lower']:8.3f}  MC={1e3*pair_mc[k,j]:8.3f}  upper={1e3*d['upper']:8.3f}")
