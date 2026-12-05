"""Gate-error -> forecast-MSE bound (document risk R04), checked on the trained prototype.

g - m = E1 + E2,  E1 = sum_k q_k (hhat_k - h_k),  E2 = sum_k (q_k - w_k)(h_k - m)   [sum(q - w) = 0]
||E2|| <= sum_k |q_k - w_k| ||h_k - m|| <= 2 TV(q,w) * sqrt(G),  G = max_k ||h_k - m||^2
Pinsker: TV^2 <= KL(w||q)/2 ; TV <= 1  =>  TV^2 <= min(1, KL/2)
Holder (p >= 1): E[TV^2 G] <= (E min(1,KL/2))^{1/p} ||G||_{p'} <= (dCE/2)^{1/p} ||G||_{p'}
where dCE = E_x KL(w(x)||q(x)) = (gate cross-entropy) - H(Z|X)   [the gate's training excess]
Expert term: E||E1||^2 <= E sum_k q_k ||e_k||^2 = sum_k pi_k E_k||e_k||^2 + E sum_k (q_k - w_k)||e_k||^2
Total (L2 triangle inequality): E||g - m||^2 <= ( sqrt(E||E1||^2) + sqrt(E||E2||^2) )^2
"""
import os, sys, json
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "original"))
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features

L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
saved = np.load(os.path.join(HERE, "..", "..", "original", "artifacts", "trained_model.npz"))
W, experts = saved["gate"], saved["experts"]          # (153,K), (K,17,M)
rng = np.random.default_rng(777)
n = 200_000
Z, ids = sample(bank, pi, n, rng)
X = Z[:, :L]
m, V, w, h = bayes_prediction(X, bank, pi)            # w (n,K), h (n,K,M) true experts
F, _ = quadratic_features(X)
logits = F @ W
logq = logits - logsumexp(logits, axis=1, keepdims=True)
q = np.exp(logq)
aug = np.column_stack((np.ones(n), X))
hhat = np.einsum("ni,kih->nkh", aug, experts)
g = np.einsum("nk,nkh->nh", q, hhat)
e = hhat - h                                           # expert errors
E1 = np.einsum("nk,nkh->nh", q, e)
E2 = np.einsum("nk,nkh->nh", q - w, h - m[:, None, :])
assert np.allclose(g - m, E1 + E2)
logw = np.log(np.clip(w, 1e-300, None))
KL = np.sum(w * (logw - logq), axis=1)
TV = 0.5 * np.abs(q - w).sum(axis=1)
G = np.max(np.sum((h - m[:, None, :]) ** 2, axis=2), axis=1)
dCE = KL.mean()
a_true = np.sum(E1 ** 2, axis=1).mean()
b_true = np.sum(E2 ** 2, axis=1).mean()
total = np.sum((g - m) ** 2, axis=1).mean()
# expert-term pieces
ek2 = np.sum(e ** 2, axis=2)                           # (n,K)
jensen = np.sum(q * ek2, axis=1).mean()
# closed form sum_k pi_k E_k||e_k||^2 : e_k(x) = c_k + D_k x, x ~ N(0, C_k)
cf = 0.0
for k, it in enumerate(bank):
    c = experts[k][0]; D = experts[k][1:].T - it["A"]
    cf += pi[k] * (c @ c + np.trace(D @ it["C"] @ D.T))
corr = np.sum((q - w) * ek2, axis=1).mean()
# E2 bound chain
b_tv = np.mean(4 * TV ** 2 * G)
b_pinsker = np.mean(2 * np.minimum(1, KL / 2) * 2 * G)   # 4*min(1,KL/2)*G
best = None
for p in [1.0001, 1.01, 1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0]:
    pp = p / (p - 1)
    val = 4 * (dCE / 2) ** (1 / p) * np.mean(G ** pp) ** (1 / pp)
    if best is None or val < best[1]:
        best = (p, val)
res = dict(
    n_test=n, dCE_gate_excess_crossentropy=dCE, mean_TV=TV.mean(),
    actual_total_per_step=total / M,
    actual_E1_expert_term_per_step=a_true / M, actual_E2_gate_term_per_step=b_true / M,
    expert_bound_jensen_per_step=jensen / M, expert_closed_form_sum_pi_Ek_per_step=cf / M, expert_correction_per_step=corr / M,
    gate_bound_4TV2G_per_step=b_tv / M, gate_bound_pinsker_pointwise_per_step=b_pinsker / M,
    gate_bound_holder_in_dCE_per_step=best[1] / M, holder_best_p=best[0],
    total_bound_from_measured_parts_per_step=(np.sqrt(jensen) + np.sqrt(b_pinsker)) ** 2 / M,
    total_bound_dCE_only_per_step=(np.sqrt(cf + max(corr, 0)) + np.sqrt(best[1])) ** 2 / M,
)
print(json.dumps({k: (float(v) if not isinstance(v, int) else v) for k, v in res.items()}, indent=2))

# ---- sharper, local gate-term bounds -------------------------------------------------
a2 = np.sum((h - m[:, None, :]) ** 2, axis=2)            # ||h_k - m||^2, (n,K)
spread_w = np.sum(w * a2, axis=1)                        # identification-cost integrand
b_local = np.mean(2 * TV * np.sum((q + w) * a2, axis=1))   # (sum|q-w|a)^2 <= (sum|q-w|)(sum|q-w|a^2)
chi2 = np.sum((q - w) ** 2 / np.clip(w, 1e-300, None), axis=1)
b_chi2 = np.mean(np.minimum(chi2 * spread_w, 4 * TV ** 2 * G))
b_local_pinsker = np.mean(2 * np.sqrt(np.minimum(1, KL / 2)) * np.sum((q + w) * a2, axis=1))
cs = 2 * np.sqrt(dCE / 2) * np.sqrt(np.mean(np.sum((q + w) * a2, axis=1) ** 2))
print(json.dumps(dict(
    gate_bound_local_2TV_spread_per_step=float(b_local / M),
    gate_bound_min_chi2spread_4TV2G_per_step=float(b_chi2 / M),
    gate_bound_local_pinsker_per_step=float(b_local_pinsker / M),
    gate_bound_local_CS_in_dCE_per_step=float(cs / M),
    total_bound_local_measured_per_step=float((np.sqrt(jensen) + np.sqrt(b_local)) ** 2 / M),
    total_bound_local_dCE_only_per_step=float((np.sqrt(cf + max(corr, 0)) + np.sqrt(cs)) ** 2 / M),
    actual_total_per_step=float(total / M)), indent=2))
