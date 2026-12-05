"""Model-level RSI step 2 (added after seeing VALIDATION results of a-h; test untouched):
learn the mechanism covariances themselves by maximum right-Haar marginal likelihood.

Under W = c1 + sZ, Z|k ~ N(0, Sigma_k), dc ds/s, the full-window contrasts v = H'w (H: orthonormal
basis of 1-perp, d = T-1) satisfy v = s H'z, so u = v/||v|| follows the angular central Gaussian
ACG(Sigma_c,k = H' Sigma_k H) and the Haar marginal likelihood of a window equals the ACG likelihood
of u (up to a k-independent factor). Hence maximum Haar marginal likelihood for a K-mechanism bank =
EM for a mixture of ACGs, whose M-step is the weighted Tyler fixed point
    Sigma_k <- d / sum_i r_ik * sum_i r_ik u_i u_i' / (u_i' Sigma_k^{-1} u_i)
(an MM step, Kent & Tyler 1988). The fitted Sigma_k are mapped back to T x T as H Sigma_c,k H' + 11'
(the 11' part is irrelevant under the flat level prior) and used in the closed-form forecaster.

Candidates: pooled per dataset K in {1, 2, 4, 8}; per-series K = 1 (first declaration);
per-series K in {2, 4} and the per-series OLS baseline d3 were added after the first validation
run of this script (still before any test evaluation), to separate "per-series flexibility" from
"Haar marginal-likelihood fitting" (see DECISION_LOG in the output).
Selection: lowest validation MSE averaged over the 4 datasets. Writes frozen_learned.pkl.
"""
import json
import os
import pickle
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
from scipy.special import logsumexp

from rd_common import DATASETS, L, M, batch_mean_se, load_standardized, split_windows, window_losses
from rd_banks import HaarBank, T, sample_bank, library_covariances
from rd_models import fit_ols_lastdiff, predict_ols_lastdiff

t_start = time.time()


def log(*a):
    print(f"[{time.time() - t_start:7.1f}s]", *a, flush=True)


def helmert(n):
    H = np.zeros((n, n - 1))
    for j in range(1, n):
        H[:j, j - 1] = 1 / np.sqrt(j * (j + 1))
        H[j, j - 1] = -j / np.sqrt(j * (j + 1))
    return H


HB = helmert(T)
D = T - 1
assert np.allclose(HB.T @ HB, np.eye(D)) and np.allclose(HB.T @ np.ones(T), 0)


def contrasts(Wfull):
    V = Wfull @ HB
    r = np.linalg.norm(V, axis=1)
    keep = r > 1e-12
    return V[keep] / r[keep, None], keep


def acg_logdens(U, Sig):
    P = np.linalg.inv(Sig)
    q = np.einsum("ni,ni->n", U @ P, U)
    return -0.5 * np.linalg.slogdet(Sig)[1] - 0.5 * D * np.log(q), q


def fit_acg_mixture(U, K, iters=400, restarts=3, seed=0, tol=1e-9, ridge=1e-6, min_iter=25):
    n = len(U)
    best = None
    for rs in range(restarts if K > 1 else 1):
        rng = np.random.default_rng(seed + 1000 * rs + K)
        if K == 1:
            R = np.ones((n, 1))
        else:   # axial k-means++-style seeding on |u'c|^2, softened
            cen = [U[rng.integers(n)]]
            for _ in range(K - 1):
                dist = np.clip(1 - np.max((U @ np.array(cen).T) ** 2, axis=1), 0, None) + 1e-12
                cen.append(U[rng.choice(n, p=dist / dist.sum())])
            lab = np.argmax((U @ np.array(cen).T) ** 2, axis=1)
            R = 0.8 * np.eye(K)[lab] + 0.2 / K
        Sig = np.stack([np.eye(D)] * K)
        prev, f = -np.inf, -np.inf
        for it in range(iters):
            for k in range(K):                                  # M-step: one weighted Tyler (MM) step
                _, q = acg_logdens(U, Sig[k])
                wts = R[:, k] / q
                S = (U * wts[:, None]).T @ U * D / R[:, k].sum()
                S = 0.5 * (S + S.T)
                S = S / np.trace(S) * D + ridge * np.eye(D)
                Sig[k] = S
            pi = R.mean(axis=0)
            logp = np.stack([np.log(pi[k]) + acg_logdens(U, Sig[k])[0] for k in range(K)], axis=1)
            lse = logsumexp(logp, axis=1)
            f = float(lse.mean())
            R = np.exp(logp - lse[:, None])
            if it >= min_iter and f - prev < tol:
                break
            prev = f
        if best is None or f > best[0]:
            best = (f, Sig.copy(), pi.copy(), it + 1)
    return best


def to_bank(Sig_c, pi):
    covs = np.stack([HB @ S @ HB.T + np.ones((T, T)) for S in Sig_c])
    return HaarBank(covs, [f"learned{k}" for k in range(len(Sig_c))]), np.log(np.maximum(pi, 1e-300))


def predict(bank, logpi, X, chunk=20000):
    return np.concatenate([bank.forecast(X[i:i + chunk], logpi)[0] for i in range(0, len(X), chunk)])


out = {"synthetic_check": {}, "datasets": {}}

# ---------------- synthetic sanity check: recover known mechanisms ----------------
lib = library_covariances()
names = [x[0] for x in lib]
covs = np.stack([x[2] for x in lib])
rng = np.random.default_rng(5)
for label, picks, wts in [("single Matern2.5(l=8)", ["Matern2.5(l=8)"], [1.0]),
                          ("two: RW+noise(0.3) & proto:periodic", ["RW+noise(0.3)", "proto:periodic"], [0.6, 0.4])]:
    idx = [names.index(p) for p in picks]
    pi_true = np.zeros(len(covs))
    pi_true[idx] = wts
    Wtr, _ = sample_bank(covs, pi_true, 60000, rng)
    Wte, _ = sample_bank(covs, pi_true, 40000, rng)
    U, _ = contrasts(Wtr)
    f, Sig_c, pi_hat, its = fit_acg_mixture(U, len(picks))
    bank, lp = to_bank(Sig_c, pi_hat)
    true_bank = HaarBank(covs[idx])
    m_learn = predict(bank, lp, Wte[:, :L])
    m_true = predict(true_bank, np.log(np.array(wts)), Wte[:, :L])
    mse_l = np.mean((Wte[:, L:] - m_learn) ** 2, 1)
    mse_t = np.mean((Wte[:, L:] - m_true) ** 2, 1)
    dlt = mse_l - mse_t
    out["synthetic_check"][label] = dict(n_train=60000, n_test=40000, mse_true_prior=float(mse_t.mean()),
                                         mse_learned=float(mse_l.mean()), diff=float(dlt.mean()),
                                         diff_se=float(dlt.std(ddof=1) / np.sqrt(len(dlt))),
                                         pi_hat=pi_hat.round(3).tolist(), iterations=its)
    log("synthetic", label, out["synthetic_check"][label])

# ---------------- real data ----------------
frozen = {}
val_losses, val_batches = {}, {}
CANDS = ["iK1", "iK2", "iK4", "iK8", "iK1series", "iK2series", "iK4series"]
out["DECISION_LOG"] = [
    "1. a-h and their selection rules declared before any real-data fit (rd_fit_select.py).",
    "2. After validation of a-h: OLS (equivariant, linear) beat every closed-form bank; added family i "
    "(learned mechanisms, candidates iK1,iK2,iK4,iK8,iK1series).",
    "3. After validation of step 2: iK1series won; added per-series OLS baseline d3 (attribution) and "
    "candidates iK2series,iK4series. No test-split evaluation had been run at any of these steps."]
for ds in DATASETS:
    z, _, _ = load_standardized(ds)
    tr = split_windows(z, ds, "train")
    va = split_windows(z, ds, "val")
    ntr, nva = len(tr["tau"]), len(va["tau"])
    Wtr = np.concatenate([tr["X"], tr["Y"]], axis=2).reshape(-1, T)
    col_tr = np.tile(np.arange(7), ntr)
    hist_const = np.ptp(Wtr[:, :L], axis=1) == 0
    stride = 1 if ds.startswith("ETTh") else 2
    sub = np.repeat(np.arange(ntr) % stride == 0, 7) & ~hist_const
    U, keep = contrasts(Wtr[sub])
    Xva, Yva = va["X"].reshape(-1, L), va["Y"].reshape(-1, M)
    col_va = np.tile(np.arange(7), nva)
    fz, res = {}, {}
    for K in (1, 2, 4, 8):
        t0 = time.time()
        f, Sig_c, pi_hat, its = fit_acg_mixture(U, K)
        bank, lp = to_bank(Sig_c, pi_hat)
        P = predict(bank, lp, Xva)
        fz[f"iK{K}"] = dict(Sig_c=Sig_c, pi=pi_hat, train_meanloglik=f, iterations=its)
        res[f"iK{K}"] = P
        log(ds, f"K={K} loglik/window {f:.4f} iters {its} sec {time.time() - t0:.1f} pi {np.round(pi_hat, 3)}")
    # per-series mechanisms, K in {1, 2, 4}
    for K in (1, 2, 4):
        Ps = np.empty_like(Yva)
        name = f"iK{K}series"
        fz[name] = {}
        t0 = time.time()
        for c in range(7):
            Uc, _ = contrasts(Wtr[sub & (col_tr == c)])
            f, Sig_c, pi_hat, its = fit_acg_mixture(Uc, K)
            bank, lp = to_bank(Sig_c, pi_hat)
            rows = col_va == c
            Ps[rows] = predict(bank, lp, Xva[rows])
            fz[name][c] = dict(Sig_c=Sig_c, pi=pi_hat, train_meanloglik=f, iterations=its)
        res[name] = Ps
        log(ds, name, "sec", round(time.time() - t0, 1))
    # per-series OLS baseline (attribution control for iK1series)
    Xtr_all, Ytr_all = tr["X"].reshape(-1, L), tr["Y"].reshape(-1, M)
    Pd3 = np.empty_like(Yva)
    coefs = {}
    for c in range(7):
        coefs[c] = fit_ols_lastdiff(Xtr_all[col_tr == c], Ytr_all[col_tr == c], True)
        rows = col_va == c
        Pd3[rows] = predict_ols_lastdiff(Xva[rows], coefs[c])
    res["d3_ols_series"] = Pd3
    fz["d3_ols_series"] = coefs
    frozen[ds] = fz
    out["datasets"][ds] = {}
    for name, P in res.items():
        mse, mae = window_losses(Yva.reshape(nva, 7, M), P.reshape(nva, 7, M))
        m_tau = mse.mean(1)
        mean, se, _, _ = batch_mean_se(m_tau, va["batch"])
        out["datasets"][ds][name] = dict(val_mse=float(mean), val_mse_se=float(se),
                                         train_meanloglik=(fz[name]["train_meanloglik"]
                                                           if name in ("iK1", "iK2", "iK4", "iK8") else None))
        val_losses.setdefault(name, {})[ds] = m_tau
    val_batches[ds] = va["batch"]
    log(ds, {k: round(v["val_mse"], 4) for k, v in out["datasets"][ds].items()})

pooled = {n: float(np.mean([val_losses[n][ds].mean() for ds in DATASETS])) for n in CANDS}
chosen = min(CANDS, key=lambda n: pooled[n])
out["val_pooled_mse"] = pooled
out["chosen"] = chosen
# paired validation comparison against the selected OLS and the selected library bank
prev = np.load(os.path.join(HERE, "val_losses.npz"))
sel = pickle.load(open(os.path.join(HERE, "frozen_params.pkl"), "rb"))["selection"]
def _vl(name, ds):
    return val_losses[name][ds] if name in val_losses else prev[f"{name}|{ds}"]


out["val_pooled_mse"]["d3_ols_series"] = float(np.mean([val_losses["d3_ols_series"][ds].mean() for ds in DATASETS]))
for a_, ref in [(chosen, sel["d_ols"]), (chosen, sel["h"]), (chosen, sel["d2_mlp"]), (chosen, "d3_ols_series"),
                ("iK1series", "d3_ols_series"), ("d3_ols_series", sel["d_ols"]), ("iK1", sel["d_ols"])]:
    bms = np.stack([batch_mean_se(_vl(a_, ds) - _vl(ref, ds), val_batches[ds])[2]
                    for ds in DATASETS]).mean(0)
    est = float(np.mean([(_vl(a_, ds) - _vl(ref, ds)).mean() for ds in DATASETS]))
    se = float(bms.std(ddof=1) / np.sqrt(len(bms)))
    out[f"val_paired {a_} - {ref}"] = dict(diff=est, se=se, t=est / se)
out["seconds"] = time.time() - t_start
pickle.dump(dict(frozen=frozen, chosen=chosen, H=HB), open(os.path.join(HERE, "frozen_learned.pkl"), "wb"))
np.savez_compressed(os.path.join(HERE, "val_losses_learned.npz"),
                    **{f"{n}|{ds}": v for n, per in val_losses.items() for ds, v in per.items()})
json.dump(out, open(os.path.join(HERE, "learned_results.json"), "w"), indent=2)
log(json.dumps({k: v for k, v in out.items() if k != "datasets"}, indent=1))
