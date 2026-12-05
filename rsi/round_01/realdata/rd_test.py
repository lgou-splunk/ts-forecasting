"""Evaluate the frozen forecasters ONCE on the test split (and, for calibration context, on validation).

Reads frozen_params.pkl written by rd_fit_select.py; does not refit or reselect anything.
Outputs test_results.json and test_losses.npz.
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

from rd_common import (COLUMNS, DATASETS, L, M, batch_mean_se, coarse_batches, load_standardized,
                       split_windows, window_losses)
from rd_banks import (HaarBank, RevinProtoBayes, RevinProtoStudent, library_covariances,
                      mixture_metrics, prototype_covariances, slice_components)
from scipy.special import stdtr
from rd_models import drift, history_mean, last_value, predict_mlp, predict_ols_lastdiff

CHUNK = 5000
t_start = time.time()


def log(*a):
    print(f"[{time.time() - t_start:7.1f}s]", *a, flush=True)


with open(os.path.join(HERE, "frozen_params.pkl"), "rb") as fh:
    FZ = pickle.load(fh)
frozen, sel = FZ["frozen"], FZ["selection"]
lib = library_covariances()
LIB_NAMES = [x[0] for x in lib]
assert LIB_NAMES == FZ["lib_names"]
hb_lib = HaarBank(np.stack([x[2] for x in lib]), LIB_NAMES)
K = hb_lib.K
PROTO_NAMES, proto_cov = prototype_covariances()
hb_proto = HaarBank(proto_cov, PROTO_NAMES)
rv = RevinProtoBayes()
st = RevinProtoStudent()
LEARNED = pickle.load(open(os.path.join(HERE, "frozen_learned.pkl"), "rb"))
I_CHOSEN = LEARNED["chosen"]
I_VARIANTS = ["iK1", "iK2", "iK4", "iK8", "iK1series", "iK2series", "iK4series"]
_HL = LEARNED["H"]
_bank_cache = {}


def learned_bank(ds, variant, col=None):
    """Closed-form Haar forecaster with mechanism covariances learned on train (rd_learned.py)."""
    key = (ds, variant, col)
    if key not in _bank_cache:
        fz = LEARNED["frozen"][ds][variant]
        if col is not None:
            fz = fz[col]
        covs = np.stack([_HL @ S @ _HL.T + np.ones((L + M, L + M)) for S in fz["Sig_c"]])
        _bank_cache[key] = (HaarBank(covs), np.log(np.maximum(fz["pi"], 1e-300)))
    return _bank_cache[key]


def safe_log(p):
    return np.log(np.maximum(p, 1e-300))


def haar_logpi(ds, variant, cols):
    fz = frozen[ds]
    if variant == "f":
        return hb_proto, np.log(np.full(7, 1 / 7))
    if variant == "g":
        return hb_proto, safe_log(fz["pi_g"])
    if variant == "h0":
        return hb_lib, np.log(np.full(K, 1 / K))
    if variant == "hA":
        return hb_lib, safe_log(fz["pi_A"])
    if variant == "hB":
        return hb_lib, safe_log(fz["pi_B"])[cols]
    if variant == "hC":
        return hb_lib, safe_log(fz["pi_C"])
    if variant.startswith("hD"):
        return hb_lib, safe_log(fz["pi_D"][int(variant[2:])])
    raise ValueError(variant)


HAAR = {"f_haar_proto_uniform": "f", "g_haar_proto_EB": "g", "h0_lib_uniform": "h0",
        "hA_lib_EB_dataset": "hA", "hB_lib_EB_series": "hB", "hC_lib_EB_global": "hC",
        "hD4_lib_top4_EB": "hD4", "hD8_lib_top8_EB": "hD8", "hD12_lib_top12_EB": "hD12",
        "hD16_lib_top16_EB": "hD16"}
PROB = ["e_revin_proto_bayes", "f_haar_proto_uniform", "g_haar_proto_EB", "h0_lib_uniform",
        "hA_lib_EB_dataset", "hB_lib_EB_series", "hC_lib_EB_global", "hD4_lib_top4_EB",
        "hD8_lib_top8_EB", "hD12_lib_top12_EB", "hD16_lib_top16_EB"] + ["i_learned_" + v for v in I_VARIANTS]
WIDTH = ["e_revin_proto_bayes", "f_haar_proto_uniform", "g_haar_proto_EB", sel["h"], "i_learned_" + I_CHOSEN]


_TGRID = np.linspace(-80.0, 80.0, 320001)          # spacing 5e-4
_TCDF = stdtr(L - 1, _TGRID)
_mid = 0.5 * (_TGRID[1:] + _TGRID[:-1])
TCDF_INTERP_MAX_ERR = float(np.max(np.abs(np.interp(_mid, _TGRID, _TCDF) - stdtr(L - 1, _mid))))
assert TCDF_INTERP_MAX_ERR < 1e-7, TCDF_INTERP_MAX_ERR


def _tcdf_fast(z):
    """Tabulated t_{L-1} CDF (linear interpolation); used ONLY inside the width bisection."""
    return np.interp(z, _TGRID, _TCDF)


def _bisect_quantiles(mu, sig, w, probs, nu=None, iters=32):
    """Per-step mixture quantiles by vectorized bisection; Student-t components (nu) or Gaussian (nu=None)."""
    from scipy.special import ndtr
    assert nu is None or nu == L - 1
    tq = 4.0 if nu is None else 6.0
    lo0 = np.min(mu - tq * sig, axis=1)
    hi0 = np.max(mu + tq * sig, axis=1)
    out = []
    for p in probs:
        a_, b_ = lo0.copy(), hi0.copy()
        for _ in range(iters):
            mid = 0.5 * (a_ + b_)
            with np.errstate(divide="ignore", invalid="ignore"):
                zz = (mid[:, None, :] - mu) / sig
            zz = np.where(np.isfinite(zz), zz, np.where(mid[:, None, :] >= mu, 1e300, -1e300))
            cdf = ndtr(zz) if nu is None else _tcdf_fast(zz)
            Fm = np.einsum("nk,nkm->nm", w, cdf)
            below = Fm < p
            a_ = np.where(below, mid, a_)
            b_ = np.where(below, b_, mid)
        out.append(0.5 * (a_ + b_))
    return out


LIB_VARIANTS = ["h0_lib_uniform", "hA_lib_EB_dataset", "hB_lib_EB_series", "hC_lib_EB_global",
                "hD4_lib_top4_EB", "hD8_lib_top8_EB", "hD12_lib_top12_EB", "hD16_lib_top16_EB"]
PROTO_VARIANTS = ["f_haar_proto_uniform", "g_haar_proto_EB"]


def evaluate_split(ds, split):
    z, _, _ = load_standardized(ds)
    W = split_windows(z, ds, split)
    n_tau = len(W["tau"])
    X, Y = W["X"].reshape(-1, L), W["Y"].reshape(-1, M)
    cols = np.tile(np.arange(7), n_tau)
    fz = frozen[ds]
    preds = {}
    preds["a_last_value"] = last_value(X)
    preds["b_history_mean"] = history_mean(X)
    preds["c_drift"] = drift(X)
    preds["d_ols[int]"] = predict_ols_lastdiff(X, fz["coef_int"])
    preds["d_ols[noint]"] = predict_ols_lastdiff(X, fz["coef_noint"])
    for hidden, mdl in fz["mlps"].items():
        preds[f"d2_mlp{hidden}"] = predict_mlp(X, mdl)
    preds["e2_revin_proto_student"] = st.forecast(X)
    d3 = np.empty((len(X), M))
    for c in range(7):
        rows = cols == c
        d3[rows] = predict_ols_lastdiff(X[rows], LEARNED["frozen"][ds]["d3_ols_series"][c])
    preds["d3_ols_series"] = d3
    acc = {name: dict(F=[], ls=[], mean=[], wid=[]) for name in PROB}
    for i in range(0, len(X), CHUNK):
        xb, yb, cb = X[i:i + CHUNK], Y[i:i + CHUNK], cols[i:i + CHUNK]
        # RevIN plug-in Gaussian mixture (e)
        F, mb, w, mus, sig, deg = rv.pit(xb, yb)
        a = acc["e_revin_proto_bayes"]
        a["F"].append(F), a["mean"].append(mb), a["ls"].append(rv.log_score(xb, yb))
        q10, q90 = _bisect_quantiles(mus, sig, w, (0.1, 0.9), nu=None)
        a["wid"].append(q90 - q10)
        # library and prototype Haar banks share per-mechanism components
        comp = hb_lib.components(xb, yb)
        comp7 = slice_components(comp, np.arange(7))
        for name in PROTO_VARIANTS + LIB_VARIANTS:
            hb, lp = haar_logpi(ds, HAAR[name], cb)
            cc = comp7 if name in PROTO_VARIANTS else comp
            mm = mixture_metrics(cc, lp)
            a = acc[name]
            a["F"].append(mm["F"]), a["mean"].append(mm["mean"]), a["ls"].append(mm["logscore"])
            if name in WIDTH:
                q10, q90 = _bisect_quantiles(cc["mu"], cc["sig"], mm["w"], (0.1, 0.9), nu=hb_lib.nu)
                a["wid"].append(q90 - q10)
        # learned banks
        for v in I_VARIANTS:
            name = "i_learned_" + v
            nb = len(xb)
            F = np.empty((nb, M)); mb = np.empty((nb, M)); lsb = np.empty(nb); wd = np.empty((nb, M))
            groups = [(c, cb == c) for c in range(7)] if v.endswith("series") else [(None, np.ones(nb, bool))]
            for c, rows in groups:
                hb, lp = learned_bank(ds, v, c)
                cc = hb.components(xb[rows], yb[rows])
                mm = mixture_metrics(cc, lp)
                F[rows], mb[rows], lsb[rows] = mm["F"], mm["mean"], mm["logscore"]
                if name in WIDTH:
                    q10, q90 = _bisect_quantiles(cc["mu"], cc["sig"], mm["w"], (0.1, 0.9), nu=hb.nu)
                    wd[rows] = q90 - q10
            a = acc[name]
            a["F"].append(F), a["mean"].append(mb), a["ls"].append(lsb)
            if name in WIDTH:
                a["wid"].append(wd)
    prob = {}
    for name, a in acc.items():
        preds[name] = np.concatenate(a["mean"])
        prob[name] = dict(pit=np.concatenate(a["F"]), logscore=np.concatenate(a["ls"]),
                          width80=np.concatenate(a["wid"]) if a["wid"] else None)
    return W, n_tau, X, Y, preds, prob


def summarize(W, n_tau, Y, preds, prob):
    out, per_tau = {}, {}
    batch = W["batch"]
    b2 = coarse_batches(batch, 2)
    for name, P in preds.items():
        mse, mae = window_losses(Y.reshape(n_tau, 7, M), P.reshape(n_tau, 7, M))
        m_tau, a_tau = mse.mean(1), mae.mean(1)
        mean, se, _, ac1 = batch_mean_se(m_tau, batch)
        _, se2, _, _ = batch_mean_se(m_tau, b2)
        mean_a, se_a, _, _ = batch_mean_se(a_tau, batch)
        out[name] = dict(mse=float(mean), mse_se=float(se), mse_se_12day_batches=float(se2),
                         batch_ac1=float(ac1), mae=float(mean_a), mae_se=float(se_a),
                         mse_by_column={c: float(mse[:, j].mean()) for j, c in enumerate(COLUMNS)})
        per_tau[name] = dict(mse=m_tau, mae=a_tau)
    for name, pr in prob.items():
        F = pr["pit"].reshape(n_tau, 7, M)
        nondeg = np.isfinite(pr["logscore"]).reshape(n_tau, 7)
        res = {}
        for lev, (lo, hi) in {"50": (0.25, 0.75), "80": (0.1, 0.9), "95": (0.025, 0.975)}.items():
            ind = ((F >= lo) & (F <= hi)).mean(-1)            # (n_tau, 7)
            m_, se_, _, _ = batch_mean_se(ind.mean(1), batch)
            res[f"coverage{lev}"] = float(m_)
            res[f"coverage{lev}_se"] = float(se_)
            res[f"coverage{lev}_nondegenerate"] = float(ind[nondeg].mean())
        res["pit_decile_freq_nondegenerate"] = (np.histogram(F[nondeg].ravel(), bins=10, range=(0, 1))[0]
                                               / F[nondeg].size).round(4).tolist()
        ls = pr["logscore"].reshape(n_tau, 7) / M
        ls_tau = np.nanmean(ls, axis=1)
        m_, se_, _, _ = batch_mean_se(ls_tau, batch)
        res["logscore_per_step"] = float(m_)
        res["logscore_per_step_se"] = float(se_)
        res["degenerate_frac"] = float(1 - nondeg.mean())
        if pr["width80"] is not None:
            wd = pr["width80"].reshape(n_tau, 7, M)
            res["width80_mean"] = float(wd[nondeg].mean())
            res["width80_median"] = float(np.median(wd[nondeg]))
        out[name].update(prob=res)
        per_tau[name]["logscore"] = ls_tau
        per_tau[name]["cov80"] = ((F >= 0.1) & (F <= 0.9)).mean(-1).mean(1)
    return out, per_tau


MODE = sys.argv[1] if len(sys.argv) > 1 else "pool"
if MODE in DATASETS:
    ds = MODE
    W, n_tau, X, Y, preds, prob = evaluate_split(ds, "test")
    res, per_tau = summarize(W, n_tau, Y, preds, prob)
    # student approximation term on real inputs (prototype student vs the bank Bayes it imitates)
    from rd_banks import revin_normalize
    _, _, sdw, degw = revin_normalize(X)
    gap = (preds["e2_revin_proto_student"] - preds["e_revin_proto_bayes"]) ** 2
    res["_student_gap"] = dict(z_units_per_step=float(gap.mean()),
                               revin_units_per_step=float((gap[~degw] / sdw[~degw] ** 2).mean()))
    log(ds, "test MSE", {k: round(v["mse"], 4) for k, v in res.items() if not k.startswith("_")})
    # validation calibration (context only; probabilistic forecasters)
    Wv, nv, Xv, Yv, pv, prv = evaluate_split(ds, "val")
    rv_, _ = summarize(Wv, nv, Yv, {k: pv[k] for k in PROB}, prv)
    pickle.dump(dict(res=res, per_tau=per_tau, batch=W["batch"], val_cal={k: v["prob"] for k, v in rv_.items()}),
                open(os.path.join(HERE, f"test_partial_{ds}.pkl"), "wb"))
    log(ds, "done")
    sys.exit(0)

results = {"selection": dict(sel, i=I_CHOSEN), "datasets": {}, "val_calibration": {}}
all_tau, batches = {}, {}
for ds in DATASETS:
    part = pickle.load(open(os.path.join(HERE, f"test_partial_{ds}.pkl"), "rb"))
    results["datasets"][ds] = part["res"]
    results["val_calibration"][ds] = part["val_cal"]
    all_tau[ds] = part["per_tau"]
    batches[ds] = part["batch"]

# ---------------- pooled over datasets (equal weight, calendar-aligned batches) ----------------
names = list(all_tau[DATASETS[0]].keys())
pooled = {}
for name in names:
    entry = {}
    for metric in ("mse", "mae", "logscore", "cov80"):
        if metric not in all_tau[DATASETS[0]][name]:
            continue
        bms = np.stack([batch_mean_se(all_tau[ds][name][metric], batches[ds])[2] for ds in DATASETS]).mean(0)
        bms2 = np.stack([batch_mean_se(all_tau[ds][name][metric], coarse_batches(batches[ds], 2))[2]
                         for ds in DATASETS]).mean(0)
        entry[metric] = float(np.mean([np.nanmean(all_tau[ds][name][metric]) for ds in DATASETS]))
        entry[metric + "_se"] = float(bms.std(ddof=1) / np.sqrt(len(bms)))
        entry[metric + "_se_12day"] = float(bms2.std(ddof=1) / np.sqrt(len(bms2)))
    pooled[name] = entry
results["pooled"] = pooled


def paired(n1, n2, metric="mse"):
    out = {}
    per_ds = {}
    for ds in DATASETS:
        dlt = all_tau[ds][n1][metric] - all_tau[ds][n2][metric]
        m_, se_, _, ac1 = batch_mean_se(dlt, batches[ds])
        per_ds[ds] = dict(diff=float(m_), se=float(se_), t=float(m_ / se_) if se_ > 0 else None)
    bms = np.stack([batch_mean_se(all_tau[ds][n1][metric] - all_tau[ds][n2][metric], batches[ds])[2]
                    for ds in DATASETS]).mean(0)
    bms2 = np.stack([batch_mean_se(all_tau[ds][n1][metric] - all_tau[ds][n2][metric],
                                   coarse_batches(batches[ds], 2))[2] for ds in DATASETS]).mean(0)
    est = float(np.mean([np.nanmean(all_tau[ds][n1][metric] - all_tau[ds][n2][metric]) for ds in DATASETS]))
    se = float(bms.std(ddof=1) / np.sqrt(len(bms)))
    se2 = float(bms2.std(ddof=1) / np.sqrt(len(bms2)))
    out = dict(pooled_diff=est, pooled_se=se, pooled_t=est / se, pooled_se_12day=se2,
               batch_ac1=float(np.corrcoef(bms[1:], bms[:-1])[0, 1]), per_dataset=per_ds)
    return out


h = sel["h"]
ii = "i_learned_" + I_CHOSEN
pairs = [(ii, h), (ii, sel["d_ols"]), (ii, sel["d2_mlp"]), (ii, "f_haar_proto_uniform"), (ii, "a_last_value"),
         (ii, "d3_ols_series"), ("i_learned_iK1series", "d3_ols_series"), ("d3_ols_series", sel["d_ols"]),
         ("i_learned_iK1", sel["d_ols"]),
         ("f_haar_proto_uniform", "e_revin_proto_bayes"), ("g_haar_proto_EB", "f_haar_proto_uniform"),
         (h, "f_haar_proto_uniform"), (h, "g_haar_proto_EB"), (h, "h0_lib_uniform"),
         ("h0_lib_uniform", "f_haar_proto_uniform"),
         (h, "a_last_value"), (h, sel["d_ols"]), (h, sel["d2_mlp"]), (sel["d_ols"], "a_last_value"),
         (sel["d2_mlp"], sel["d_ols"]), ("e2_revin_proto_student", "e_revin_proto_bayes"),
         ("e_revin_proto_bayes", "a_last_value"), ("f_haar_proto_uniform", "a_last_value")]
results["paired_mse"] = {f"{a} - {b}": paired(a, b) for a, b in pairs}
results["paired_mae"] = {f"{a} - {b}": paired(a, b, "mae") for a, b in pairs}
results["paired_logscore"] = {f"{a} - {b}": paired(a, b, "logscore") for a, b in [
    ("f_haar_proto_uniform", "e_revin_proto_bayes"), ("g_haar_proto_EB", "f_haar_proto_uniform"),
    (h, "g_haar_proto_EB"), (h, "f_haar_proto_uniform"), (ii, h), (ii, "f_haar_proto_uniform")]}
results["tcdf_interp_max_err_widths_only"] = TCDF_INTERP_MAX_ERR
results["seconds"] = time.time() - t_start
json.dump(results, open(os.path.join(HERE, "test_results.json"), "w"), indent=2)
np.savez_compressed(os.path.join(HERE, "test_losses.npz"),
                    **{f"{n}|{ds}|{m}": v for ds in DATASETS for n, d in all_tau[ds].items() for m, v in d.items()},
                    **{f"batch|{ds}": batches[ds] for ds in DATASETS})
log("pooled test MSE", {k: round(v["mse"], 4) for k, v in pooled.items()})
log(json.dumps(results["paired_mse"], indent=1))
