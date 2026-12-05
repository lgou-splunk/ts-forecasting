"""Verifier statistics: pooled test metrics and paired differences from the verifier's OWN per-time
losses, with (a) the implementer's SE method (20 calendar-aligned 6-day batch means), (b) 12-day
batches, (c) Newey-West HAC on the 120 daily pooled means (Bartlett, bandwidths 4/7/14 days),
(d) moving-block bootstrap on daily pooled means (block 6 and 12 days, 4000 reps, seed 5).
Also compares the verifier's per-time losses with the implementer's test_losses.npz."""
import json
import sys

import numpy as np

VD = "/home/user/ts-forecasting/rsi/round_01/realdata/verify"
RD = "/home/user/ts-forecasting/rsi/round_01/realdata"
DATASETS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
A = dict(np.load(VD + "/v_losses.npz"))
for extra in ("v_mlp_losses.npz", "v_learned_losses_r6.npz", "v_learned_losses_r4.npz", "v_mlp_series_losses.npz"):
    try:
        A.update(dict(np.load(VD + "/" + extra)))
    except FileNotFoundError:
        print("missing", extra)
THEIRS = np.load(RD + "/test_losses.npz")


def day(ds, split):
    return A[f"{ds}|{split}|day"]


def series(name, ds, split, metric):
    return A[f"{ds}|{split}|{name}|{metric}"]


def daily(v, d):
    D = int(d.max()) + 1
    return np.array([np.nanmean(v[d == k]) for k in range(D)])


def batch_se(vals, days, blen):
    bms = []
    for v, d in zip(vals, days):
        b = d // blen
        bms.append(np.array([np.nanmean(v[b == k]) for k in range(int(b.max()) + 1)]))
    bm = np.mean(bms, 0)
    return float(bm.std(ddof=1) / np.sqrt(len(bm))), float(np.corrcoef(bm[1:], bm[:-1])[0, 1])


def nw_se(x, bw):
    x = x - x.mean()
    n = len(x)
    v = x @ x / n
    for j in range(1, bw + 1):
        v += 2 * (1 - j / (bw + 1)) * (x[j:] @ x[:-j]) / n
    return float(np.sqrt(max(v, 0) / n))


def mbb_ci(x, blen, reps=4000, seed=5):
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = int(np.ceil(n / blen))
    starts = rng.integers(0, n - blen + 1, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(blen)[None, None, :]).reshape(reps, -1)[:, :n]
    means = x[idx].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))], float(means.std(ddof=1))


def analyse(n1, n2, split="test", metric="mse"):
    vals, days, per = [], [], {}
    for ds in DATASETS:
        v = series(n1, ds, split, metric) - (series(n2, ds, split, metric) if n2 else 0)
        vals.append(v); days.append(day(ds, split))
        se6, _ = batch_se([v], [day(ds, split)], 6)
        per[ds] = dict(diff=float(np.nanmean(v)), t=float(np.nanmean(v) / se6) if se6 > 0 else None)
    est = float(np.mean([np.nanmean(v) for v in vals]))
    se6, ac1 = batch_se(vals, days, 6)
    se12, _ = batch_se(vals, days, 12)
    dly = np.mean([daily(v, d) for v, d in zip(vals, days)], 0)          # 120 pooled daily means
    out = dict(est=est, se_6d=se6, t_6d=est / se6, ac1_6d=ac1, se_12d=se12, t_12d=est / se12,
               per_dataset=per)
    for bw in (4, 7, 14):
        s = nw_se(dly, bw)
        out[f"t_NW{bw}"] = float(dly.mean() / s)
    for bl in (6, 12):
        ci, sd = mbb_ci(dly, bl)
        out[f"mbb{bl}_ci95"] = ci
    return out


res = {}
# 1) agreement of verifier per-time losses with the implementer's
pairs = {"a_last": "a_last_value", "d_ols_int": "d_ols[int]", "d_ols_noint": "d_ols[noint]", "d3_ols_series": "d3_ols_series",
         "d2_mlp_frozen(32, 32)": "d2_mlp(32, 32)", "e_revin": "e_revin_proto_bayes", "e2_student": "e2_revin_proto_student",
         "f": "f_haar_proto_uniform", "g": "g_haar_proto_EB", "h0": "h0_lib_uniform", "hA": "hA_lib_EB_dataset",
         "hB": "hB_lib_EB_series", "i_iK4series": "i_learned_iK4series", "i_iK1series": "i_learned_iK1series"}
agree = {}
for mine, theirs in pairs.items():
    mx = 0.0
    for ds in DATASETS:
        for met in ("mse", "mae"):
            mx = max(mx, float(np.max(np.abs(series(mine, ds, "test", met) - THEIRS[f"{theirs}|{ds}|{met}"]))))
    agree[mine] = mx
for mine, theirs in {"f": "f_haar_proto_uniform", "g": "g_haar_proto_EB", "hB": "hB_lib_EB_series",
                     "i_iK4series": "i_learned_iK4series"}.items():
    for met in ("cov80", "logscore"):
        mx = max(float(np.nanmax(np.abs(series(mine, ds, "test", met) - THEIRS[f"{theirs}|{ds}|{met}"])))
                 for ds in DATASETS)
        agree[f"{mine}|{met}"] = mx
res["max_abs_diff_verifier_vs_implementer_per_time_test_losses"] = agree

# 2) pooled test metrics
names = sorted({k.split("|")[2] for k in A if k.count("|") == 3 and k.split("|")[1] == "test"})
pooled = {}
for nm in names:
    row = {}
    for met in ("mse", "mae", "cov80", "logscore"):
        if f"ETTh1|test|{nm}|{met}" in A:
            vals = [series(nm, ds, "test", met) for ds in DATASETS]
            row[met] = float(np.mean([np.nanmean(v) for v in vals]))
            row[met + "_se6"] = batch_se(vals, [day(ds, "test") for ds in DATASETS], 6)[0]
            row[met + "_per_ds"] = [round(float(np.nanmean(v)), 4) for v in vals]
    pooled[nm] = row
res["pooled_test"] = pooled

# 3) paired comparisons
comps = [("i_iK4series", "hB_theirpi"), ("hB_theirpi", "g"), ("hB_theirpi", "f"), ("d_ols_int", "hB_theirpi"), ("i_iK4series", "hB"), ("i_iK4series", "d_ols_int"), ("i_iK4series", "d2_mlp_frozen(32, 32)"),
         ("i_iK4series", "d3_ols_series"), ("i_iK1series", "d3_ols_series"), ("g", "f"), ("hB", "g"), ("hB", "f"),
         ("h0", "f"), ("f", "e_revin"), ("e2_student", "e_revin"), ("d_ols_int", "f"), ("d_ols_noint", "f"),
         ("d_ols_int", "g"), ("d_ols_int", "hB"), ("d_ols_int", "e_revin"),
         ("d_ols_noint", "f_star_MRE"), ("d_ols_noint", "g_star_MRE"), ("d_ols_noint", "hB_star_MRE"),
         ("f_star_MRE", "f"), ("g_star_MRE", "g"), ("hB_star_MRE", "hB"), ("i_iK4series_star_MRE", "i_iK4series"),
         ("d2_mlp_frozen(32, 32)", "d_ols_int"), ("d3_ols_series", "d_ols_int")]
for s_ in (1, 2, 3):
    if f"ETTh1|test|mlp_s{s_}|mse" in A:
        comps += [("i_iK4series", f"mlp_s{s_}"), (f"mlp_s{s_}", "d3_ols_series")]
for tg in ("r6", "r4"):
    if f"ETTh1|test|irefit{tg}_K4series|mse" in A:
        comps += [(f"irefit{tg}_K4series", "d3_ols_series"), (f"irefit{tg}_K4series", "i_iK4series"),
                  (f"irefit{tg}_K1series", "d3_ols_series"), (f"irefit{tg}_K4series", "d2_mlp_frozen(32, 32)"),
                  (f"irefit{tg}_K4series", "hB_theirpi")]
for s_ in (0, 1, 2):
    if f"ETTh1|test|mlpser_s{s_}|mse" in A:
        comps += [("i_iK4series", f"mlpser_s{s_}"), (f"mlpser_s{s_}", "d2_mlp_frozen(32, 32)"),
                  (f"mlpser_s{s_}", "d3_ols_series"), ("irefitr6_K4series", f"mlpser_s{s_}")]
res["paired_test_mse"] = {f"{a} - {b}": analyse(a, b) for a, b in comps}
if "ETTh1|val|mlpser_s0|mse" in A:
    res["paired_val_mse_mlpser"] = {f"{a} - {b}": analyse(a, b, split="val") for a, b in
                                    [("i_iK4series", "mlpser_s0"), ("mlpser_s0", "d2_mlp_frozen(32, 32)"),
                                     ("mlpser_s0", "d3_ols_series"), ("i_iK4series", "mlpser_s1"), ("i_iK4series", "mlpser_s2")]}
res["paired_test_mae"] = {f"{a} - {b}": analyse(a, b, metric="mae") for a, b in
                          [("i_iK4series", "d2_mlp_frozen(32, 32)"), ("i_iK4series", "d3_ols_series")]
                          + ([("i_iK4series", f"mlp_s{s_}") for s_ in (1, 2, 3)] if "ETTh1|test|mlp_s1|mae" in A else [])}
res["paired_test_logscore"] = {f"{a} - {b}": analyse(a, b, metric="logscore") for a, b in
                               [("g", "f"), ("hB", "g"), ("i_iK4series", "hB"), ("hB_theirpi", "g"), ("i_iK4series", "hB_theirpi"), ("f", "g")]}
res["paired_val_mse"] = {f"{a} - {b}": analyse(a, b, split="val") for a, b in
                         [("g", "f"), ("hB", "g"), ("h0", "f"), ("i_iK4series", "hB"), ("i_iK4series", "d3_ols_series"),
                          ("i_iK4series", "d2_mlp_frozen(32, 32)"), ("f_star_MRE", "f"), ("hB_star_MRE", "hB")]}
json.dump(res, open(VD + "/v_stats_results.json", "w"), indent=2)
print(json.dumps(res["max_abs_diff_verifier_vs_implementer_per_time_test_losses"], indent=1))
for k, v in res["paired_test_mse"].items():
    print(f"{k:55s} est {v['est']:+.4f} t6 {v['t_6d']:+6.1f} t12 {v['t_12d']:+6.1f} NW7 {v['t_NW7']:+6.1f} "
          f"NW14 {v['t_NW14']:+6.1f} mbb12 [{v['mbb12_ci95'][0]:+.4f},{v['mbb12_ci95'][1]:+.4f}] ac1 {v['ac1_6d']:+.2f} "
          + " ".join(f"{d[:5]}:{x['diff']:+.4f}({x['t']:+.1f})" for d, x in v['per_dataset'].items()))
