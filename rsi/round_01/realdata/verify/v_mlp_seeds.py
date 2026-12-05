"""Verifier: MLP baseline seed variability (the implementer used one seed).  Same protocol as the
implementer's d2 (sklearn MLPRegressor (32,32), early stopping on a random 10% of TRAIN windows,
15-minute train windows subsampled with stride 2), seeds 0 (reproduction) and 1, 2, 3 (new).
Writes per-time val/test losses to v_mlp_losses.npz."""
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
    ntr = Xtr.shape[0]
    stride = 1 if ds.startswith("ETTh") else 2
    rows = np.repeat(np.arange(ntr) % stride == 0, 7)
    Xtr, Ytr = Xtr.reshape(-1, L)[rows], Ytr.reshape(-1, M)[rows]
    D, Tg = Xtr - Xtr[:, -1:], Ytr - Xtr[:, -1:]
    for seed in (0, 1, 2, 3):
        mdl = MLPRegressor(hidden_layer_sizes=(32, 32), activation="relu", solver="adam", alpha=1e-4,
                           batch_size=256, learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                           validation_fraction=0.1, n_iter_no_change=10, random_state=seed, tol=1e-6)
        mdl.fit(D, Tg)
        for split in ("val", "test"):
            X, Y, day = windows(ds, split, z)
            n_tau = X.shape[0]
            Xf, Yf = X.reshape(-1, L), Y.reshape(-1, M)
            P = Xf[:, -1:] + mdl.predict(Xf - Xf[:, -1:])
            e = (Yf - P).reshape(n_tau, 7, M)
            save[f"{ds}|{split}|mlp_s{seed}|mse"] = np.mean(e ** 2, axis=(1, 2))
            save[f"{ds}|{split}|mlp_s{seed}|mae"] = np.mean(np.abs(e), axis=(1, 2))
        res[f"{ds}|s{seed}"] = dict(epochs=int(mdl.n_iter_),
                                   val_mse=float(save[f"{ds}|val|mlp_s{seed}|mse"].mean()),
                                   test_mse=float(save[f"{ds}|test|mlp_s{seed}|mse"].mean()))
        print(f"[{time.time() - t0:6.1f}s]", ds, seed, res[f"{ds}|s{seed}"], flush=True)
np.savez_compressed(VD + "/v_mlp_losses.npz", **save)
json.dump(res, open(VD + "/v_mlp_results.json", "w"), indent=2)
