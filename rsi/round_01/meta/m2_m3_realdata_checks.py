"""Meta-checks M2/M3 on the frozen round-1 real-data outputs (no refitting, no new test reads beyond the
stored per-time losses).
M2: is the log-score advantage of the learned bank i (iK4series) over the library bank hB tail-driven?
M3: scale-free (per-dataset ratio / geometric-mean) view of the key MSE comparisons, including the
    verifier's per-series MLP (3 seeds averaged).
Inputs: realdata/test_losses.npz (implementer), realdata/verify/v_mlp_series_losses.npz (verifier)."""
import json
import numpy as np
from scipy import stats

R = "/home/user/ts-forecasting/rsi/round_01/realdata/"
d = np.load(R + "test_losses.npz", allow_pickle=True)
v = np.load(R + "verify/v_mlp_series_losses.npz", allow_pickle=True)
DS = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
out = {"M2_logscore_gain_i_minus_hB_per_step": {}, "M3_mse": {}, "M3_ratios": {}}

for ds in DS:
    a = d[f"i_learned_iK4series|{ds}|logscore"]
    b = d[f"hB_lib_EB_series|{ds}|logscore"]
    ok = np.isfinite(a) & np.isfinite(b)
    g = (a - b)[ok]                      # per-time, already per step and column-averaged (non-degenerate cells)
    top = np.sort(g)[-max(1, len(g) // 100):]
    out["M2_logscore_gain_i_minus_hB_per_step"][ds] = dict(
        n_times=int(ok.sum()), mean=float(g.mean()), median=float(np.median(g)),
        trimmed_mean_5pct=float(stats.trim_mean(g, 0.05)),
        q01=float(np.quantile(g, 0.01)), q10=float(np.quantile(g, 0.10)), q90=float(np.quantile(g, 0.90)),
        q99=float(np.quantile(g, 0.99)), max=float(g.max()), share_of_sum_from_top1pct=float(top.sum() / g.sum()))

def mse(name, ds):
    if name == "mlp_series_3seeds":
        return float(np.mean([v[f"{ds}|test|mlpser_s{s}|mse"].mean() for s in (0, 1, 2)]))
    return float(d[f"{name}|{ds}|mse"].mean())

names = ["a_last_value", "d_ols[noint]", "d3_ols_series", "d2_mlp(32, 32)", "f_haar_proto_uniform",
         "g_haar_proto_EB", "hB_lib_EB_series", "i_learned_iK1series", "i_learned_iK4series", "mlp_series_3seeds"]
for n in names:
    out["M3_mse"][n] = {ds: mse(n, ds) for ds in DS}
    out["M3_mse"][n]["equal_weight_pooled"] = float(np.mean([mse(n, ds) for ds in DS]))
for a, b in [("i_learned_iK4series", "d3_ols_series"), ("mlp_series_3seeds", "i_learned_iK4series"),
             ("i_learned_iK4series", "d2_mlp(32, 32)"), ("d3_ols_series", "g_haar_proto_EB"),
             ("hB_lib_EB_series", "g_haar_proto_EB"), ("d3_ols_series", "f_haar_proto_uniform")]:
    lr = [np.log(mse(a, ds) / mse(b, ds)) for ds in DS]
    out["M3_ratios"][f"{a} / {b}"] = dict(per_dataset={ds: float(np.exp(x)) for ds, x in zip(DS, lr)},
                                          geometric_mean=float(np.exp(np.mean(lr))),
                                          equal_weight_pooled_difference=float(
                                              np.mean([mse(a, ds) for ds in DS]) - np.mean([mse(b, ds) for ds in DS])))
json.dump(out, open("/home/user/ts-forecasting/rsi/round_01/meta/m2_m3_realdata_checks.json", "w"), indent=1)
print(json.dumps(out["M2_logscore_gain_i_minus_hB_per_step"], indent=1))
print(json.dumps(out["M3_ratios"], indent=1))
