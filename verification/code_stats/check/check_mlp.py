"""Missed-issue probe for R12/'home advantage': a generic ID-FREE learner (sklearn MLP) trained on the
same kind of synthetic data (no mechanism IDs, no kernel knowledge), evaluated on the independent test set.
Training stream SeedSequence(CHECK_ROOT, (15, n)); run here for n = 24k (the document size) only.
Usage: python check_mlp.py <n_train>
"""
import json
import sys
import time

import numpy as np
from sklearn.neural_network import MLPRegressor

import ccommon as cc

cfp = cc.cfp
n_tr = int(sys.argv[1])
t0 = time.time()
train, _ = cfp.sample(cc.BANK, cc.PI, n_tr, np.random.default_rng(cc.ss(15, n_tr)))
X, Y = train[:, :cc.L], train[:, cc.L:]
mlp = MLPRegressor(hidden_layer_sizes=(128, 128), activation="relu", alpha=1e-4, batch_size=256,
                   learning_rate_init=1e-3, max_iter=200, early_stopping=True, validation_fraction=0.1,
                   n_iter_no_change=15, random_state=0)
mlp.fit(X, Y)
fit_s = time.time() - t0
ts = cc.Test()
P = mlp.predict(ts.X)
lo = ts.loss(P)
res = dict(n_train=n_tr, params=int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)),
           epochs=int(mlp.n_iter_), fit_seconds=fit_s, mse=cc.mean_se(lo), minus_bayes=cc.mean_se(lo - ts.loss_m),
           approx_term=cc.mean_se(np.mean((P - ts.m) ** 2, axis=1)),
           per_mechanism={mn: float(lo[ts.lab == k].mean() - ts.loss_m[ts.lab == k].mean())
                          for k, mn in enumerate(cc.NAMES)},
           white_subset_mean_sq=cc.mean_se(np.mean(P[ts.lab == 0] ** 2, axis=1)))
print(json.dumps(res, indent=1))
cc.dump(f"check_mlp_n{n_tr}.json", res)
