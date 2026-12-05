"""Verifier diagnostics:
(1) student approximation gap ||e2 - e||^2 on real test windows in RevIN units (own RevIN Bayes,
    student via the ORIGINAL predict_from_saved), and paired MSE e2 - e;
(2) HELD-OUT (validation and test) mean shape log-likelihood of the prototype-EB bank (g) vs the
    library-EB banks (hA per dataset, hB per series): the implementer compared TRAIN likelihoods of
    nested models (library contains the prototype), which can only favour the library;
(3) RevIN Gaussian plug-in (e) 80% coverage on test windows (own implementation);
(4) per-series MLP (32,32), seed 0: a per-series learned baseline as fair counterpart to the
    per-series closed-form family i (test only, selection-free sanity check).
EB weights: the implementer's frozen pi (verified equal to the verifier's own EB to TV<3e-5)."""
import json
import pickle
import sys
import time

sys.path.insert(0, "/home/user/ts-forecasting/original")
sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from closed_form_pipeline import pattern_bank, predict_from_saved
from v_common import AnchoredHaar, DATASETS, L, M, T, load_z, windows
from v_library import my_library

RD = "/home/user/ts-forecasting/rsi/round_01/realdata"
VD = RD + "/verify"
t0 = time.time()
FZ = pickle.load(open(RD + "/frozen_params.pkl", "rb"))["frozen"]
bank = pattern_bank(L, M)
LIBN, LIB = my_library()
AHL = AnchoredHaar(LIB)
AHW = AnchoredHaar(np.eye(T)[None])
PC = []
for b_ in bank:
    C = b_["covariance"][:L, :L]; B = b_["covariance"][L:, :L]
    cf = cho_factor(C, lower=True)
    PC.append(dict(cf=cf, ld=2 * np.log(np.diag(cf[0])).sum(), A=cho_solve(cf, B.T).T, sd=np.sqrt(np.diag(b_["S"]))))


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


def revin(X, Y):
    mu = X.mean(1, keepdims=True); sd = X.std(1, ddof=1, keepdims=True)
    deg = sd[:, 0] == 0
    sd = np.where(deg[:, None], 1.0, sd)
    Xn = (X - mu) / sd
    lg = np.stack([np.log(1 / 7) - 0.5 * p["ld"] - 0.5 * np.einsum("ni,ni->n", Xn, cho_solve(p["cf"], Xn.T).T)
                   for p in PC], 1)
    w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
    ex = np.stack([Xn @ p["A"].T for p in PC], 1)
    m = mu + sd * np.einsum("nk,nkm->nm", w, ex)
    m[deg] = mu[deg]
    F = np.einsum("nk,nkm->nm", w, stats.norm.cdf((Y[:, None, :] - mu[:, :, None] - sd[:, :, None] * ex)
                                                  / (sd[:, :, None] * np.stack([p["sd"] for p in PC])[None])))
    F[deg] = np.where(Y[deg] > m[deg], 1.0, np.where(Y[deg] < m[deg], 0.0, 0.5))
    st = mu + sd * predict_from_saved("/home/user/ts-forecasting/original/artifacts/trained_model.npz", Xn, "gated")
    st[deg] = mu[deg]
    return m, st, F, sd, deg


def abs_shape(ah, X):
    ll = ah.parts(X)[0]
    llw = AHW.parts(X)[0][:, 0]
    r = np.linalg.norm(X - X.mean(1, keepdims=True), axis=1)
    return ll - llw[:, None]          # ACG log-density w.r.t. normalized uniform measure; 0 for white


out = {}
for ds in DATASETS:
    z = load_z(ds)
    fz = FZ[ds]
    res = {}
    for split in ("train", "val", "test"):
        X, Y, day = windows(ds, split, z)
        n_tau = X.shape[0]
        Xf, Yf = X.reshape(-1, L), Y.reshape(-1, M)
        col = np.tile(np.arange(7), n_tau)
        nd = np.ptp(Xf, axis=1) > 0
        # (2) held-out shape log-likelihood (per window, non-degenerate windows)
        lab = np.concatenate([abs_shape(AHL, Xf[i:i + 20000]) for i in range(0, len(Xf), 20000)])
        lg = logsumexp(lab[:, :7] + np.log(np.maximum(fz["pi_g"], 1e-300)), 1)
        lA = logsumexp(lab + np.log(np.maximum(fz["pi_A"], 1e-300)), 1)
        lB = logsumexp(lab + np.log(np.maximum(fz["pi_B"], 1e-300))[col], 1)
        lf = logsumexp(lab[:, :7] + np.log(1 / 7), 1)
        res[f"{split}_shape_ll"] = dict(f_uniform=float(lf[nd].mean()), g_protoEB=float(lg[nd].mean()),
                                        hA_libEB=float(lA[nd].mean()), hB_libEBseries=float(lB[nd].mean()),
                                        hA_minus_g=float((lA - lg)[nd].mean()), hB_minus_g=float((lB - lg)[nd].mean()))
        if split == "test":
            m, st, F, sd, deg = revin(Xf, Yf)
            gap = (st - m) ** 2
            res["student_gap_revin_units_per_step"] = float((gap[~deg] / sd[~deg] ** 2).mean())
            res["student_gap_z_units_per_step"] = float(gap.mean())
            res["e_cov80_all"] = float(((F >= .1) & (F <= .9)).mean())
            res["e_cov80_nondeg"] = float(((F[~deg] >= .1) & (F[~deg] <= .9)).mean())
            res["e2_minus_e_mse"] = float(np.mean((Yf - st) ** 2) - np.mean((Yf - m) ** 2))
    # (4) per-series MLP (32,32), seed 0, same protocol otherwise
    from sklearn.neural_network import MLPRegressor
    Xtr, Ytr, _ = windows(ds, "train", z)
    ntr = Xtr.shape[0]
    stride = 1 if ds.startswith("ETTh") else 2
    keep = np.arange(ntr) % stride == 0
    Xte, Yte, _ = windows(ds, "test", z)
    pm = np.empty((Xte.shape[0], 7, M))
    for c in range(7):
        xa, ya = Xtr[keep, c, :], Ytr[keep, c, :]
        mdl = MLPRegressor(hidden_layer_sizes=(32, 32), activation="relu", solver="adam", alpha=1e-4,
                           batch_size=256, learning_rate_init=1e-3, max_iter=200, early_stopping=True,
                           validation_fraction=0.1, n_iter_no_change=10, random_state=0, tol=1e-6)
        mdl.fit(xa - xa[:, -1:], ya - xa[:, -1:])
        xt = Xte[:, c, :]
        pm[:, c, :] = xt[:, -1:] + mdl.predict(xt - xt[:, -1:])
    res["mlp_per_series_s0_test_mse_per_tau"] = np.mean((Yte - pm) ** 2, axis=(1, 2)).tolist()
    res["mlp_per_series_s0_test_mse"] = float(np.mean((Yte - pm) ** 2))
    out[ds] = res
    log(ds, {k: v for k, v in res.items() if not k.startswith("mlp_per_series_s0_test_mse_per")})
json.dump(out, open(VD + "/v_diag2_results.json", "w"), indent=1)
