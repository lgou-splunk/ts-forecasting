"""Verifier: per-series MLP baseline (the fair learned counterpart of the per-series closed-form family i
and of per-series OLS d3).  Same architecture/protocol as the implementer's d2 (MLP (32,32), early
stopping on a random 10% of TRAIN windows, 15-min data stride 2), but one model per column.
Seeds 0,1,2.  Per-time val/test losses -> v_mlp_series_losses.npz (keys '<ds>|<split>|mlpser_s<seed>|mse')."""
import json
import sys
import time

sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
import numpy as np
from sklearn.neural_network import MLPRegressor
from v_common import DATASETS, L, M, load_z, windows

VD = "/home/user/ts-forecasting/rsi/round_01/realdata/verify"
t0 = time.time()
save, res = {}, {}
for ds in DATASETS:
    z = load_z(ds)
    Xtr, Ytr, _ = windows(ds, "train", z)
    stride = 1 if ds.startswith("ETTh") else 2
    keep = np.arange(Xtr.shape[0]) % stride == 0
    Xva, Yva, _ = windows(ds, "val", z)
    Xte, Yte, _ = windows(ds, "test", z)
    for seed in (0, 1, 2):
        Pva = np.empty_like(Yva); Pte = np.empty_like(Yte)
        for c in range(7):
            xa, ya = Xtr[keep, c, :], Ytr[keep, c, :]
            mdl = MLPRegressor(hidden_layer_sizes=(32, 32), activation="relu", solver="adam", alpha=1e-4,
                               batch_size=256, learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                               validation_fraction=0.1, n_iter_no_change=10, random_state=seed, tol=1e-6)
            mdl.fit(xa - xa[:, -1:], ya - xa[:, -1:])
            for X, P in ((Xva, Pva), (Xte, Pte)):
                x = X[:, c, :]
                P[:, c, :] = x[:, -1:] + mdl.predict(x - x[:, -1:])
        for split, Y, P in (("val", Yva, Pva), ("test", Yte, Pte)):
            save[f"{ds}|{split}|mlpser_s{seed}|mse"] = np.mean((Y - P) ** 2, axis=(1, 2))
            save[f"{ds}|{split}|mlpser_s{seed}|mae"] = np.mean(np.abs(Y - P), axis=(1, 2))
        res[f"{ds}|s{seed}"] = dict(val=float(save[f"{ds}|val|mlpser_s{seed}|mse"].mean()),
                                   test=float(save[f"{ds}|test|mlpser_s{seed}|mse"].mean()))
        print(f"[{time.time() - t0:6.1f}s]", ds, seed, res[f"{ds}|s{seed}"], flush=True)
np.savez_compressed(VD + "/v_mlp_series_losses.npz", **save)
json.dump(res, open(VD + "/v_mlp_series_results.json", "w"), indent=1)
