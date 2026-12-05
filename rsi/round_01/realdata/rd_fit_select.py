"""Fit on TRAIN, select on VALIDATION, freeze parameters. This script never builds test windows.

Forecasters
  a last_value, b history_mean, c drift,
  d pooled OLS (x - x_last) -> (y - x_last) per dataset [intercept yes/no chosen on validation],
  d2 MLP on the same representation [hidden size chosen on validation] (extra learned baseline),
  e RevIN + prototype-bank Bayes (uniform pi), e2 RevIN + prototype trained student (2023 params),
  f Haar-equivariant Bayes, prototype bank, uniform pi,
  g f with pi re-estimated by empirical Bayes (max composite marginal likelihood on train windows,
    per dataset, pooled over the 7 columns),
  h Haar-equivariant Bayes on the expanded 45-mechanism library, empirical-Bayes weights; variant
    chosen on validation among
      hA EB per dataset | hB EB per series | hC EB global (4 datasets pooled) |
      hD{4,8,12,16} top-m mechanisms by hA weight, EB refit on the subset.
Selection criterion (pre-declared): lowest validation MSE averaged over the 4 datasets with equal
weight. Ties are not expected.
"""
import json
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
from scipy.special import logsumexp

from rd_common import (COLUMNS, DATASETS, L, M, batch_mean_se, load_standardized, split_windows,
                       window_losses)
from rd_banks import (HaarBank, RevinProtoBayes, RevinProtoStudent, em_weights,
                      library_covariances, prototype_covariances)
from rd_models import (drift, fit_mlp, fit_ols_lastdiff, history_mean, last_value, predict_mlp,
                       predict_ols_lastdiff)

CHUNK = 20000
t_start = time.time()


def log(*a):
    print(f"[{time.time() - t_start:7.1f}s]", *a, flush=True)


lib = library_covariances()
LIB_NAMES = [x[0] for x in lib]
LIB_FAMILY = [x[1] for x in lib]
hb_lib = HaarBank(np.stack([x[2] for x in lib]), LIB_NAMES)
PROTO_NAMES, proto_cov = prototype_covariances()
hb_proto = HaarBank(proto_cov, PROTO_NAMES)
K = hb_lib.K
assert all(np.allclose(lib[k][2], proto_cov[k]) for k in range(7))


def pieces(hb, X):
    """Shape log-likelihoods, degeneracy flags and expert means (pi-independent)."""
    lls, degs, mus = [], [], []
    for i in range(0, len(X), CHUNK):
        xb = X[i:i + CHUNK]
        ll, deg = hb.shape_loglik(xb)
        _, _, mu, _, _, _ = hb.forecast(xb, np.zeros(hb.K), return_all=True)
        lls.append(ll), degs.append(deg), mus.append(mu.astype(np.float64))
    return np.concatenate(lls), np.concatenate(degs), np.concatenate(mus)


def combine(ll, deg, mu, logpi):
    """Mixture mean for given log prior (K,) or per-row (n,K)."""
    lp = np.broadcast_to(logpi, ll.shape)
    logits = np.where(deg[:, None], lp, ll + lp)
    w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    return np.einsum("nk,nkm->nm", w, mu), w


def safe_log(p):
    return np.log(np.maximum(p, 1e-300))


results = {"datasets": {}, "library": [dict(name=n, family=f) for n, f in zip(LIB_NAMES, LIB_FAMILY)]}
frozen = {}
val_losses = {}           # name -> dataset -> (n_tau,) per-tau MSE (column average)
val_batches = {}
train_LL = {}
cache = {}

for ds in DATASETS:
    z, mu_c, sd_c = load_standardized(ds)
    tr = split_windows(z, ds, "train")
    va = split_windows(z, ds, "val")
    ntr, nva = len(tr["tau"]), len(va["tau"])
    Xtr, Ytr = tr["X"].reshape(-1, L), tr["Y"].reshape(-1, M)
    Xva, Yva = va["X"].reshape(-1, L), va["Y"].reshape(-1, M)
    col_tr = np.tile(np.arange(7), ntr)
    col_va = np.tile(np.arange(7), nva)
    log(ds, "train windows", Xtr.shape, "val windows", Xva.shape)

    # ---------------- empirical Bayes on train ----------------
    LLtr = np.concatenate([hb_lib.shape_loglik(Xtr[i:i + CHUNK])[0] for i in range(0, len(Xtr), CHUNK)])
    deg_tr = ~np.all(np.isfinite(LLtr), axis=1)
    train_LL[ds] = LLtr
    pi_g, f_g, it_g, kkt_g = em_weights(LLtr[:, :7])
    pi_A, f_A, it_A, kkt_A = em_weights(LLtr)
    pi_B = np.zeros((7, K))
    kkt_B = []
    for c in range(7):
        pi_B[c], _, _, kk = em_weights(LLtr[col_tr == c])
        kkt_B.append(kk)
    f_uniform7 = float(np.mean(logsumexp(LLtr[~deg_tr, :7] + np.log(1 / 7), axis=1)))
    log(ds, "EB done: proto f uniform", round(f_uniform7, 4), "EB", round(f_g, 4),
        "library EB", round(f_A, 4), "kkt", kkt_g, kkt_A, max(kkt_B))

    # ---------------- OLS and MLP on train ----------------
    coef_int = fit_ols_lastdiff(Xtr, Ytr, True)
    coef_noint = fit_ols_lastdiff(Xtr, Ytr, False)
    stride = 1 if ds.startswith("ETTh") else 2
    sub = (np.arange(ntr) % stride == 0)
    sub_rows = np.repeat(sub, 7)
    mlps = {}
    for hidden in [(32, 32), (128, 128)]:
        t0 = time.time()
        mlps[hidden] = fit_mlp(Xtr[sub_rows], Ytr[sub_rows], hidden, seed=0)
        log(ds, "MLP", hidden, "epochs", mlps[hidden].n_iter_, "sec", round(time.time() - t0, 1))

    # ---------------- validation forecasts ----------------
    preds = {}
    preds["a_last_value"] = last_value(Xva)
    preds["b_history_mean"] = history_mean(Xva)
    preds["c_drift"] = drift(Xva)
    preds["d_ols[int]"] = predict_ols_lastdiff(Xva, coef_int)
    preds["d_ols[noint]"] = predict_ols_lastdiff(Xva, coef_noint)
    for hidden, mdl in mlps.items():
        preds[f"d2_mlp{hidden}"] = predict_mlp(Xva, mdl)
    rv = RevinProtoBayes()
    preds["e_revin_proto_bayes"] = np.concatenate([rv.forecast(Xva[i:i + CHUNK])[0]
                                                   for i in range(0, len(Xva), CHUNK)])
    st = RevinProtoStudent()
    preds["e2_revin_proto_student"] = st.forecast(Xva)
    llv, degv, muv = pieces(hb_lib, Xva)
    preds["f_haar_proto_uniform"] = combine(llv[:, :7], degv, muv[:, :7], np.log(np.full(7, 1 / 7)))[0]
    preds["g_haar_proto_EB"] = combine(llv[:, :7], degv, muv[:, :7], safe_log(pi_g))[0]
    preds["hA_lib_EB_dataset"] = combine(llv, degv, muv, safe_log(pi_A))[0]
    preds["hB_lib_EB_series"] = combine(llv, degv, muv, safe_log(pi_B)[col_va])[0]
    preds["h0_lib_uniform"] = combine(llv, degv, muv, np.log(np.full(K, 1 / K)))[0]
    pi_D = {}
    for m in (4, 8, 12, 16):
        top = np.argsort(-pi_A)[:m]
        p_sub, _, _, kk = em_weights(LLtr[:, top])
        p = np.zeros(K)
        p[top] = p_sub
        pi_D[m] = p
        preds[f"hD{m}_lib_top{m}_EB"] = combine(llv, degv, muv, safe_log(p))[0]
    cache[ds] = dict(llv=llv, degv=degv, muv=muv, Yva=Yva, nva=nva, batch=va["batch"])

    ds_res = dict(n_train_windows=int(len(Xtr)), n_val_windows=int(len(Xva)),
                  degenerate_train_frac=float(deg_tr.mean()), degenerate_val_frac=float(degv.mean()),
                  EB=dict(proto_uniform_meanloglik=f_uniform7, proto_EB_meanloglik=f_g,
                          proto_EB_kkt=kkt_g, proto_EB_pi=dict(zip(PROTO_NAMES, pi_g.round(6).tolist())),
                          lib_EB_meanloglik=f_A, lib_EB_kkt=kkt_A, lib_EB_series_kkt_max=max(kkt_B),
                          lib_EB_pi_top={LIB_NAMES[k]: round(float(pi_A[k]), 6)
                                         for k in np.argsort(-pi_A)[:15]}),
                  val={})
    for name, P in preds.items():
        mse, mae = window_losses(Yva.reshape(nva, 7, M), P.reshape(nva, 7, M))
        m_tau, a_tau = mse.mean(1), mae.mean(1)
        mean, se, _, ac1 = batch_mean_se(m_tau, va["batch"])
        mean_a, se_a, _, _ = batch_mean_se(a_tau, va["batch"])
        ds_res["val"][name] = dict(mse=float(mean), mse_se=float(se), mae=float(mean_a), mae_se=float(se_a),
                                   batch_ac1=float(ac1))
        val_losses.setdefault(name, {})[ds] = m_tau
    val_batches[ds] = va["batch"]
    results["datasets"][ds] = ds_res
    frozen[ds] = dict(pi_g=pi_g, pi_A=pi_A, pi_B=pi_B, pi_D=pi_D, coef_int=coef_int, coef_noint=coef_noint,
                      mlps=mlps)
    log(ds, "val MSE", {k: round(v["mse"], 4) for k, v in ds_res["val"].items()})

# ---------------- global EB (hC) ----------------
LLall = np.concatenate([train_LL[ds] for ds in DATASETS])
pi_C, f_C, it_C, kkt_C = em_weights(LLall)
results["EB_global"] = dict(meanloglik=f_C, kkt=kkt_C,
                            pi_top={LIB_NAMES[k]: round(float(pi_C[k]), 6) for k in np.argsort(-pi_C)[:15]})
for ds in DATASETS:
    cch = cache[ds]
    P = combine(cch["llv"], cch["degv"], cch["muv"], safe_log(pi_C))[0]
    mse, mae = window_losses(cch["Yva"].reshape(cch["nva"], 7, M), P.reshape(cch["nva"], 7, M))
    m_tau, a_tau = mse.mean(1), mae.mean(1)
    mean, se, _, ac1 = batch_mean_se(m_tau, cch["batch"])
    mean_a, se_a, _, _ = batch_mean_se(a_tau, cch["batch"])
    results["datasets"][ds]["val"]["hC_lib_EB_global"] = dict(mse=float(mean), mse_se=float(se), mae=float(mean_a),
                                                              mae_se=float(se_a), batch_ac1=float(ac1))
    val_losses.setdefault("hC_lib_EB_global", {})[ds] = m_tau
    frozen[ds]["pi_C"] = pi_C
del cache

# ---------------- pooled validation summary and selection ----------------
pooled = {}
for name, per in val_losses.items():
    stacked = np.stack([batch_mean_se(per[ds], val_batches[ds])[2] for ds in DATASETS])  # (4, B)
    bm = stacked.mean(0)
    pooled[name] = dict(mse=float(np.mean([per[ds].mean() for ds in DATASETS])),
                        mse_se=float(bm.std(ddof=1) / np.sqrt(len(bm))))
results["val_pooled"] = pooled


def choose(cands):
    best = min(cands, key=lambda n: pooled[n]["mse"])
    return best, {n: pooled[n]["mse"] for n in cands}


sel = {}
sel["d_ols"], _ = choose(["d_ols[int]", "d_ols[noint]"])
sel["d2_mlp"], _ = choose([n for n in pooled if n.startswith("d2_mlp")])
h_cands = ["hA_lib_EB_dataset", "hB_lib_EB_series", "hC_lib_EB_global"] + [f"hD{m}_lib_top{m}_EB" for m in (4, 8, 12, 16)]
sel["h"], h_scores = choose(h_cands)
results["selection"] = dict(rule="lowest validation MSE averaged over the 4 datasets", chosen=sel,
                            h_candidates_val_mse=h_scores)


# paired validation differences (RSI acceptance test on validation)
def paired(n1, n2):
    diffs = np.stack([batch_mean_se(val_losses[n1][ds] - val_losses[n2][ds], val_batches[ds])[2]
                      for ds in DATASETS]).mean(0)
    est = float(np.mean([(val_losses[n1][ds] - val_losses[n2][ds]).mean() for ds in DATASETS]))
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    return dict(diff=est, se=se, t=est / se if se > 0 else float("nan"))


results["val_paired"] = {f"{a} - {b}": paired(a, b) for a, b in [
    ("g_haar_proto_EB", "f_haar_proto_uniform"), (sel["h"], "f_haar_proto_uniform"),
    (sel["h"], "g_haar_proto_EB"), ("f_haar_proto_uniform", "e_revin_proto_bayes"),
    (sel["h"], sel["d_ols"]), (sel["h"], "a_last_value"), (sel["d_ols"], "a_last_value"),
    ("h0_lib_uniform", "f_haar_proto_uniform"), (sel["h"], "h0_lib_uniform")]}
results["seconds"] = time.time() - t_start

# ---------------- freeze ----------------
import pickle
with open(os.path.join(HERE, "frozen_params.pkl"), "wb") as fh:
    pickle.dump(dict(frozen=frozen, selection=sel, lib_names=LIB_NAMES, proto_names=PROTO_NAMES), fh)
np.savez_compressed(os.path.join(HERE, "val_losses.npz"),
                    **{f"{n}|{ds}": v for n, per in val_losses.items() for ds, v in per.items()})
json.dump(results, open(os.path.join(HERE, "fit_select_results.json"), "w"), indent=2)
log("selection", sel)
log(json.dumps(results["val_pooled"], indent=1))
log(json.dumps(results["val_paired"], indent=1))
