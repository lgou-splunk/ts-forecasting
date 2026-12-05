"""Proposition P2 (gate/expert decomposition) on the trained prototype student, the dCE question, and
counterexample families.

Parts
  A. Decompositions on the trained student (2e5 fresh test histories):
       (I)  g - m = E1 + E2,   E1 = sum_k q_k (hh_k - h_k),  E2 = sum_k (q_k - w_k)(h_k - m)       [seed form]
       (II) g - m = E1' + E2', E1' = sum_k w_k (hh_k - h_k), E2' = sum_k (q_k - w_k) hh_k            [learned-expert gate term]
     pointwise bounds: chi2(q||w) V ; TV^2 diam{h}^2 ; 4 TV^2 max||h_k - m||^2 ; TV^2 diam{hh}^2 <= (KL/2) diam{hh}^2
     dCE bounds: Hoelder (seed), CVaR (bathtub; sharp given E u <= dCE/2 and the law of D), weighted-KL.
  B. Counterexample families
       C1  coinciding experts (two pure AR(1) mechanisms with the same phi and different scales): gate term == 0 for every
           gate while dCE is large / unbounded.
       C2  tail-localised gate errors on the prototype bank: dCE -> 0 while gate/dCE grows like t ~ log(1/dCE);
           C2' (reverse): errors where experts agree: large dCE, tiny gate term.
  C. Gate-training objectives on the prototype training set (24k, ID-supervised), learned experts fixed:
       plain CE (the prototype objective) vs disagreement-weighted CE  E[D_hat(X) (-log q_Z(X))].
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "original"))
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features

L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
saved = np.load(os.path.join(ROOT, "original", "artifacts", "trained_model.npz"))
W_proto, experts_proto = saved["gate"], saved["experts"]
OUT = {}
t0 = time.time()


def mean_se(v):
    v = np.asarray(v, float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def student_parts(X, W, experts):
    F, _ = quadratic_features(X)
    logits = F @ W
    logq = logits - logsumexp(logits, axis=1, keepdims=True)
    aug = np.column_stack((np.ones(len(X)), X))
    hh = np.einsum("ni,kih->nkh", aug, experts)
    return np.exp(logq), logq, hh


def diam2(h):
    """squared diameter of the point set {h_k}: max_{k<j} ||h_k - h_j||^2, shape (n,)."""
    best = np.zeros(h.shape[0])
    for k in range(h.shape[1]):
        for j in range(k + 1, h.shape[1]):
            best = np.maximum(best, np.sum((h[:, k] - h[:, j]) ** 2, axis=1))
    return best


def cvar_bound(D, eps):
    """eps * CVaR_eps(D) estimated from samples: mean of D over the top ceil(eps n) samples times eps
    (exactly the bathtub value for the empirical law)."""
    n = len(D)
    if eps >= 1:
        return float(D.mean())
    m = max(int(np.floor(eps * n)), 1)
    top = np.sort(D)[::-1]
    frac = eps * n - m
    val = (top[:m].sum() + frac * (top[m] if m < n else 0.0)) / n
    return float(val)


# ======================================================================================== Part A
rng = np.random.default_rng(777)            # same test stream as rsi/seed/gate_error_bound.py
n = 200_000
Zt, ids = sample(bank, pi, n, rng)
X = Zt[:, :L]
m, V_, w, h = bayes_prediction(X, bank, pi)
q, logq, hh = student_parts(X, W_proto, experts_proto)
g = np.einsum("nk,nkh->nh", q, hh)
e = hh - h
E1 = np.einsum("nk,nkh->nh", q, e)
E2 = np.einsum("nk,nkh->nh", q - w, h - m[:, None, :])
E1p = np.einsum("nk,nkh->nh", w, e)
E2p = np.einsum("nk,nkh->nh", q - w, hh)
assert np.allclose(g - m, E1 + E2) and np.allclose(g - m, E1p + E2p)
logw = np.log(np.clip(w, 1e-300, None))
KL = np.sum(w * (logw - logq), axis=1)
TV = 0.5 * np.abs(q - w).sum(axis=1)
chi2 = np.sum((q - w) ** 2 / np.clip(w, 1e-300, None), axis=1)
Vw = np.sum(w * np.sum((h - m[:, None, :]) ** 2, axis=2), axis=1)
Dh = diam2(h)
Dhh = diam2(hh)
maxdev = np.max(np.sum((h - m[:, None, :]) ** 2, axis=2), axis=1)
nE2 = np.sum(E2 ** 2, axis=1)
nE2p = np.sum(E2p ** 2, axis=1)
A = {}
A["actual_total"] = mean_se(np.sum((g - m) ** 2, axis=1) / M)
A["I_expert_E1"] = mean_se(np.sum(E1 ** 2, axis=1) / M)
A["I_gate_E2"] = mean_se(nE2 / M)
A["II_expert_E1p"] = mean_se(np.sum(E1p ** 2, axis=1) / M)
A["II_gate_E2p"] = mean_se(nE2p / M)
A["dCE"] = mean_se(KL)
A["mean_TV"] = mean_se(TV)
# pointwise bound checks (must hold for every sample)
A["pointwise_violations"] = dict(
    chi2V=int(np.sum(nE2 > chi2 * Vw * (1 + 1e-9) + 1e-12)),
    TVdiam=int(np.sum(nE2 > TV ** 2 * Dh * (1 + 1e-9) + 1e-12)),
    TVdiam_learned=int(np.sum(nE2p > TV ** 2 * Dhh * (1 + 1e-9) + 1e-12)),
    pinsker_learned=int(np.sum(nE2p > 0.5 * KL * Dhh * (1 + 1e-9) + 1e-12)))
A["gate_bound_chi2V"] = mean_se(np.minimum(chi2 * Vw, 4 * TV ** 2 * maxdev) / M)
A["gate_bound_TV2_diam2"] = mean_se(TV ** 2 * Dh / M)
A["gate_bound_4TV2_max"] = mean_se(4 * TV ** 2 * maxdev / M)
A["gateII_bound_TV2_diam2_learned"] = mean_se(TV ** 2 * Dhh / M)
A["gateII_bound_halfKL_diam2_learned"] = mean_se(0.5 * np.minimum(KL, 2.0) * Dhh / M)
# dCE-only bounds for the gate term (I): u = min(1, KL/2) <= ..., E u <= dCE/2
dCE = KL.mean()
eps = min(1.0, dCE / 2)
A["gate_bound_CVaR_in_dCE_diam_true"] = cvar_bound(Dh, eps) / M
A["gate_bound_CVaR_in_dCE_4max_true"] = cvar_bound(4 * maxdev, eps) / M
A["gateII_bound_CVaR_in_dCE_diam_learned"] = cvar_bound(Dhh, eps) / M
best = None
for p in [1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0]:
    pp = p / (p - 1)
    val = 4 * (dCE / 2) ** (1 / p) * np.mean(maxdev ** pp) ** (1 / pp)
    best = (p, val) if best is None or val < best[1] else best
A["gate_bound_Hoelder_in_dCE_seed"] = float(best[1] / M)
# expert term: closed form sum_k pi_k E_k||e_k||^2 (e_k(x) = c_k + D_k x, x ~ N(0, C_k))
cf = 0.0
for k, it in enumerate(bank):
    c = experts_proto[k][0]
    Dk = experts_proto[k][1:].T - it["A"]
    cf += pi[k] * (c @ c + np.trace(Dk @ it["C"] @ Dk.T))
A["expert_closed_form_sum_pi_Ek"] = float(cf / M)
A["expert_jensen_I_bound"] = mean_se(np.sum(q * np.sum(e ** 2, axis=2), axis=1) / M)
# combined (Minkowski) totals
ex = A["expert_closed_form_sum_pi_Ek"]
A["total_bound_II_measured_halfKL"] = float((np.sqrt(ex) + np.sqrt(A["gateII_bound_halfKL_diam2_learned"][0])) ** 2)
A["total_bound_II_dCE_only_CVaR"] = float((np.sqrt(ex) + np.sqrt(A["gateII_bound_CVaR_in_dCE_diam_learned"])) ** 2)
A["total_bound_I_chi2V"] = float((np.sqrt(A["expert_jensen_I_bound"][0]) + np.sqrt(A["gate_bound_chi2V"][0])) ** 2)
OUT["A_trained_student"] = A
print(f"[{time.time() - t0:.0f}s] part A done", flush=True)

# ======================================================================================== Part B, C1
# two pure AR(1) mechanisms (no observation noise), same phi, variances 1 and 4: identical experts A = phi^h e_L'
phi = 0.8
tt = np.arange(L + M)
lag = np.abs(tt[:, None] - tt[None, :])
base = phi ** lag
bankC1 = []
for s2 in (1.0, 4.0):
    cov = s2 * base
    C, B, Vv = cov[:L, :L], cov[L:, :L], cov[L:, L:]
    Ak = np.linalg.solve(C, B.T).T
    bankC1.append(dict(covariance=cov, chol=np.linalg.cholesky(cov), C=C, A=Ak, S=Vv - Ak @ B.T,
                       precision=np.linalg.inv(C), logdet=np.linalg.slogdet(C)[1]))
piC = np.array([0.5, 0.5])
Zc, idc = sample(bankC1, piC, 100_000, np.random.default_rng(11))
Xc = Zc[:, :L]
mc_, _, wc, hc = bayes_prediction(Xc, bankC1, piC)
C1 = dict(max_expert_difference=float(np.max(np.abs(bankC1[0]["A"] - bankC1[1]["A"]))),
          expert_rows_equal_phi_power=float(np.max(np.abs(bankC1[0]["A"] - np.outer(phi ** np.arange(1, M + 1), np.eye(L)[-1])))))
gates = {"uniform": np.full_like(wc, 0.5), "swapped": wc[:, ::-1],
         "swapped_eps1e-3": 0.999 * wc[:, ::-1] + 0.001 * 0.5, "one-hot-wrong": None}
for name, qg in gates.items():
    if qg is None:
        qg = np.where(wc[:, :1] > 0.5, np.array([[1e-12, 1 - 1e-12]]), np.array([[1 - 1e-12, 1e-12]]))
    KLc = np.sum(wc * (np.log(np.clip(wc, 1e-300, None)) - np.log(qg)), axis=1)
    gate = np.sum(np.einsum("nk,nkh->nh", qg - wc, hc - mc_[:, None, :]) ** 2, axis=1) / M
    C1[name] = dict(dCE=mean_se(KLc), gate_term=mean_se(gate), max_gate=float(gate.max()))
C1["H(Z|X)"] = mean_se(-np.sum(wc * np.log(np.clip(wc, 1e-300, None)), axis=1))
OUT["C1_coinciding_experts"] = C1
print(f"[{time.time() - t0:.0f}s] C1 done", flush=True)

# ======================================================================================== Part B, C2 / C2'
rng2 = np.random.default_rng(2024)
n2 = 600_000
Z2, _ = sample(bank, pi, n2, rng2)
X2 = Z2[:, :L]
m2, _, w2, h2 = bayes_prediction(X2, bank, pi)
dev2 = np.sum((h2 - m2[:, None, :]) ** 2, axis=2)          # ||h_k - m||^2
jstar = np.argmax(dev2, axis=1)
D2 = diam2(h2)
lam = 0.5
onehot = np.eye(K)[jstar]
q_alt = (1 - lam) * w2 + lam * onehot
wj = w2[np.arange(n2), jstar]
# exact: KL(w || (1-lam) w + lam e_j*) = (1 - w_j*) log(1/(1-lam)) + w_j* log(w_j* / ((1-lam) w_j* + lam))
KL_alt = (1 - wj) * np.log(1 / (1 - lam)) + np.where(wj > 0, wj * np.log(np.clip(wj, 1e-300, None) / ((1 - lam) * wj + lam)), 0.0)
assert np.all(np.isfinite(KL_alt)) and np.all(KL_alt <= np.log(1 / (1 - lam)) + 1e-12)
gate_alt = lam ** 2 * dev2[np.arange(n2), jstar]          # ||E2||^2 = lam^2 ||h_j* - m||^2
rows = []
for rho in [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]:
    t = np.quantile(D2, 1 - rho)
    T = D2 > t
    dce = float(np.mean(KL_alt * T))
    gate = float(np.mean(gate_alt * T))
    rows.append(dict(tail_fraction=rho, threshold_t=float(t), dCE=dce, gate=gate / M, ratio_gate_over_dCE=gate / dce,
                     log_1_over_dCE=float(np.log(1 / dce)), CVaR_bound=cvar_bound(D2, min(1, dce / 2)) / M,
                     n_in_tail=int(T.sum())))
C2 = dict(lambda_mix=lam, KL_cap=float(np.log(1 / (1 - lam))), rows=rows)
# reverse family C2': errors only where experts agree most (bottom rho of D)
rows_r = []
for rho in [0.5, 0.2, 0.1]:
    t = np.quantile(D2, rho)
    T = D2 <= t
    rows_r.append(dict(low_fraction=rho, dCE=float(np.mean(KL_alt * T)), gate=float(np.mean(gate_alt * T)) / M))
C2["reverse_rows"] = rows_r
OUT["C2_tail_localised"] = C2
del Z2, X2, m2, w2, h2, dev2, q_alt
print(f"[{time.time() - t0:.0f}s] C2 done", flush=True)

# ======================================================================================== Part C
seed_train, seed_test, _ = np.random.SeedSequence(20261204).spawn(3)
train, labels = sample(bank, pi, 24000, np.random.default_rng(seed_train))
Xtr = train[:, :L]
Ftr, _ = quadratic_features(Xtr)
aug = np.column_stack((np.ones(len(Xtr)), Xtr))
hh_tr = np.einsum("ni,kih->nkh", aug, experts_proto)
Dhat_tr = diam2(hh_tr)


def train_gate_weighted(features, labels, classes, weights, max_iter=800):
    """Same as closed_form_pipeline.train_gate but with per-sample weights (normalised to mean 1)."""
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = features / scale
    target = np.eye(classes)[labels]
    wts = weights / weights.mean()
    reg = 1e-5

    def objective(flat):
        Wm = flat.reshape(design.shape[1], classes)
        logits = design @ Wm
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(wts[:, None] * target * logp).sum() / len(design)
        residual = (np.exp(logp) - target) * wts[:, None]
        grad = design.T @ residual / len(design)
        pen = Wm.copy()
        pen[0] = 0.0
        return loss + reg * np.square(pen).sum() / 2, (grad + reg * pen).ravel()

    rng_ = np.random.default_rng(91)
    pt = rng_.normal(scale=0.005, size=design.shape[1] * classes)
    d = rng_.normal(size=pt.shape)
    d /= np.linalg.norm(d)
    fd = (objective(pt + 1e-5 * d)[0] - objective(pt - 1e-5 * d)[0]) / 2e-5
    fd_err = abs(fd - objective(pt)[1] @ d)
    res = minimize(objective, np.zeros_like(pt), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_iter, ftol=1e-8, gtol=1e-5))
    return res.x.reshape(design.shape[1], classes) / scale[:, None], dict(fd_err=float(fd_err), nit=int(res.nit),
                                                                           success=bool(res.success))


Wce, info_ce = train_gate_weighted(Ftr, labels, K, np.ones(len(Xtr)))
Wwt, info_wt = train_gate_weighted(Ftr, labels, K, Dhat_tr, max_iter=6000)
info_wt["ESS_fraction"] = float(Dhat_tr.sum() ** 2 / np.sum(Dhat_tr ** 2) / len(Dhat_tr))
Ytr = train[:, L:]


def train_gate_mse(features, hh_fixed, Y, W0, max_iter=6000):
    """Gate trained on the forecasting MSE with experts fixed: (1/n) sum ||y - sum_k q_k hh_k||^2 + same ridge."""
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = features / scale
    reg = 1e-5
    nn = len(design)

    def objective(flat):
        Wm = flat.reshape(design.shape[1], K)
        lg = design @ Wm
        qq = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
        gg = np.einsum("nk,nkh->nh", qq, hh_fixed)
        r = gg - Y
        loss = np.sum(r ** 2) / nn
        dl = 2 * qq * (np.einsum("nh,nkh->nk", r, hh_fixed) - np.sum(r * gg, axis=1, keepdims=True)) / nn
        grad = design.T @ dl
        pen = Wm.copy()
        pen[0] = 0.0
        return loss + reg * np.square(pen).sum() / 2, (grad + reg * pen).ravel()

    rng_ = np.random.default_rng(92)
    pt = rng_.normal(scale=0.05, size=design.shape[1] * K)
    d = rng_.normal(size=pt.shape)
    d /= np.linalg.norm(d)
    fd = (objective(pt + 1e-5 * d)[0] - objective(pt - 1e-5 * d)[0]) / 2e-5
    fd_err = abs(fd - objective(pt)[1] @ d)
    x0 = (W0 * scale[:, None]).ravel()
    res = minimize(objective, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=max_iter, ftol=1e-10, gtol=1e-6))
    return res.x.reshape(design.shape[1], K) / scale[:, None], dict(fd_err=float(fd_err), nit=int(res.nit),
                                                                     success=bool(res.success), train_mse=float(res.fun))


Wmse0, info_mse0 = train_gate_mse(Ftr, hh_tr, Ytr, np.zeros_like(Wce))
Wmse1, info_mse1 = train_gate_mse(Ftr, hh_tr, Ytr, Wce)
# common fresh test set (same stream as part A) -> paired comparison
res_C = dict(info_ce=info_ce, info_weighted=info_wt, info_mse_zero_init=info_mse0, info_mse_ce_init=info_mse1,
             reproduces_prototype_gate_maxabs=float(np.max(np.abs(Wce - W_proto))))
Dm = {}
for name, Wg in (("CE", Wce), ("weighted_CE", Wwt), ("MSE_zero_init", Wmse0), ("MSE_CE_init", Wmse1)):
    qg, logqg, hhg = student_parts(X, Wg, experts_proto)
    gg = np.einsum("nk,nkh->nh", qg, hhg)
    tot = np.sum((gg - m) ** 2, axis=1) / M
    gate = np.sum(np.einsum("nk,nkh->nh", qg - w, hhg) ** 2, axis=1) / M
    KLg = np.sum(w * (logw - logqg), axis=1)
    Dm[name] = dict(tot=tot, gate=gate, KL=KLg)
    res_C[name] = dict(excess_total=mean_se(tot), gate_term_II=mean_se(gate), dCE=mean_se(KLg),
                       weighted_dCE=mean_se(KLg * Dhh / M))
for nm in ("weighted_CE", "MSE_zero_init", "MSE_CE_init"):
    res_C[f"paired_diff_total_{nm}_minus_CE"] = mean_se(Dm[nm]["tot"] - Dm["CE"]["tot"])
    res_C[f"paired_diff_gate_{nm}_minus_CE"] = mean_se(Dm[nm]["gate"] - Dm["CE"]["gate"])
    res_C[f"paired_diff_dCE_{nm}_minus_CE"] = mean_se(Dm[nm]["KL"] - Dm["CE"]["KL"])
OUT["C_gate_objectives"] = res_C
OUT["elapsed_s"] = time.time() - t0
with open(os.path.join(HERE, "out", "p2_gate.json"), "w") as fh:
    json.dump(OUT, fh, indent=1)
print(json.dumps(OUT, indent=1))
