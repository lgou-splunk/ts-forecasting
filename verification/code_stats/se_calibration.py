"""SE calibration (static-audit item 'standard-error correctness').

Draw 40 independent 20k test sets (streams SeedSequence(ROOT, spawn_key=(3, j))) and evaluate the
document's trained model (artifact) on each. The spread of the per-set estimates across sets is the
true sampling SD of the prototype's estimators; compare it with the average SE the prototype's
formula reports (mse_statistics: sd/sqrt(n) over trajectories) and with the paired SE of
MSE(gated) - MSE(Bayes).
"""
import json

import numpy as np
from scipy.special import logsumexp

import common as c

cfp = c.cfp
with np.load(c.REPO / "original" / "artifacts" / "trained_model.npz") as z:
    gate, experts, lin = z["gate"], z["experts"], z["linear"]
rows = []
for j in range(40):
    traj, lab = cfp.sample(c.BANK, c.PI, 20000, np.random.default_rng(c.seed_seq(3, j)))
    X, Y = traj[:, :c.L], traj[:, c.L:]
    mean, var, w, ex = cfp.bayes_prediction(X, c.BANK, c.PI)
    F, _ = cfp.quadratic_features(X)
    lg = F @ gate
    q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    aug = np.column_stack((np.ones(len(X)), X))
    g = np.einsum("nk,nkh->nh", q, np.einsum("ni,kih->nkh", aug, experts))
    lg_ = np.mean((Y - g) ** 2, axis=1)
    lb_ = np.mean((Y - mean) ** 2, axis=1)
    st = cfp.mse_statistics(Y, g)
    d = lg_ - lb_
    rows.append(dict(gated_mse=st["mse"], gated_se=st["standard_error"],
                     diff=float(d.mean()), diff_se=float(d.std(ddof=1) / np.sqrt(len(d))),
                     bayes_int=float(var.mean()), bayes_int_se=float(var.mean(axis=1).std(ddof=1) / np.sqrt(len(d)))))
a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
out = dict(n_sets=40, n_per_set=20000,
           gated_mse_sd_across_sets=float(a["gated_mse"].std(ddof=1)), gated_mse_mean_reported_se=float(a["gated_se"].mean()),
           diff_sd_across_sets=float(a["diff"].std(ddof=1)), diff_mean_paired_se=float(a["diff_se"].mean()),
           diff_mean=float(a["diff"].mean()), diff_mean_se=float(a["diff"].std(ddof=1) / np.sqrt(40)),
           bayes_int_sd_across_sets=float(a["bayes_int"].std(ddof=1)), bayes_int_mean_reported_se=float(a["bayes_int_se"].mean()))
# SD of an SD estimate from 40 sets: relative SE ~ 1/sqrt(2*39) = 11%
print(json.dumps(out, indent=1))
print("ratio (sd across sets / reported SE): gated MSE %.3f, paired diff %.3f, Bayes integral %.3f  (expected 1 +- 0.11)"
      % (out["gated_mse_sd_across_sets"] / out["gated_mse_mean_reported_se"],
         out["diff_sd_across_sets"] / out["diff_mean_paired_se"],
         out["bayes_int_sd_across_sets"] / out["bayes_int_mean_reported_se"]))
(c.RESULTS / "se_calibration.json").write_text(json.dumps(out, indent=1))
