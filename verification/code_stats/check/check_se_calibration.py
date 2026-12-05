"""Adversarial check of the SE-calibration claim in code_stats-04 (verifier: SD/SE = 1.19 for the gated
MSE over 40 test sets). Here: 120 independent 20k test sets (SeedSequence(CHECK_ROOT, (14, j))), the
document's trained model, the prototype's own mse_statistics() SE formula. Expected ratio 1 +- 1/sqrt(2*119) = 0.065.
"""
import json

import numpy as np

import ccommon as cc

cfp = cc.cfp
art = cc.doc_artifact()
J = 120
rows = []
for j in range(J):
    ts = cc.Test(n=20000, key=(14, j))
    _, _, _, g = ts.student(art["gate"], art["experts"])
    lg, lb = ts.loss(g), ts.loss_m
    st = cfp.mse_statistics(ts.Y, g)
    stb = cfp.mse_statistics(ts.Y, ts.m)
    d = lg - lb
    vv = ts.V.mean(axis=1)
    rows.append([st["mse"], st["standard_error"], stb["mse"], stb["standard_error"], d.mean(),
                 d.std(ddof=1) / np.sqrt(len(d)), vv.mean(), vv.std(ddof=1) / np.sqrt(len(vv))])
a = np.array(rows)
names = ["gated_mse", "bayes_mse", "paired_gated_minus_bayes", "bayes_history_integral"]
out = {"J": J, "n_per_set": 20000, "expected_ratio_se": float(1 / np.sqrt(2 * (J - 1)))}
for i, nm in enumerate(names):
    sd = a[:, 2 * i].std(ddof=1)
    se = a[:, 2 * i + 1].mean()
    # kurtosis-aware SE of the SD ratio via a bootstrap over the J sets
    rng = np.random.default_rng(7)
    boots = [a[rng.integers(0, J, J), 2 * i].std(ddof=1) / se for _ in range(2000)]
    out[nm] = dict(sd_across_sets=float(sd), mean_reported_se=float(se), ratio=float(sd / se),
                   ratio_bootstrap_se=float(np.std(boots)), mean_across_sets=float(a[:, 2 * i].mean()))
    print(f"{nm:28s} SD across {J} sets {sd:.6f}  mean reported SE {se:.6f}  ratio {sd / se:.3f} "
          f"(bootstrap SE {np.std(boots):.3f})  mean {a[:, 2 * i].mean():.6f}", flush=True)
cc.dump("check_se_calibration.json", out)
