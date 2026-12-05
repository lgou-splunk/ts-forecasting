"""Verifier: 80% coverage with a CONSISTENT treatment of constant-history windows.

Finding: for constant-history windows the implementer's PIT is F = 1/0/0.5 according to y >, <, == the
mixture mean computed in floating point (sum_k w_k * x_L); whether y == mean holds depends on the
round-off of sum_k w_k, so coverage of the (frequent, quantized) windows with constant targets flips
arbitrarily with immaterial changes of pi (e.g. 0 vs 1e-15).  Here constant-history windows are
handled by exact comparison with the constant x_L (covered iff y_h == x_L, i.e. F = 0.5), for every
forecaster; non-degenerate windows are unaffected.  Also reports coverage on non-degenerate windows."""
import json
import pickle
import sys

sys.path.insert(0, "/home/user/ts-forecasting/original")
sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
import numpy as np
from closed_form_pipeline import pattern_bank
from v_common import AnchoredHaar, DATASETS, L, M, load_z, windows
from v_library import my_library

RD = "/home/user/ts-forecasting/rsi/round_01/realdata"
VD = RD + "/verify"
FZ = pickle.load(open(RD + "/frozen_params.pkl", "rb"))["frozen"]
LEARN = pickle.load(open(RD + "/frozen_learned.pkl", "rb"))
HH = LEARN["H"]
PROTO = AnchoredHaar(np.stack([b["covariance"] for b in pattern_bank(L, M)]))
LIB = AnchoredHaar(my_library()[1])
out = {}
for ds in DATASETS:
    X, Y, _ = windows(ds, "test", load_z(ds))
    n_tau = X.shape[0]
    Xf, Yf = X.reshape(-1, L), Y.reshape(-1, M)
    col = np.tile(np.arange(7), n_tau)
    deg = np.ptp(Xf, axis=1) == 0
    same = (Yf == Xf[:, -1:])                                        # (n, M) exact tie with the constant
    res = {"deg_frac": float(deg.mean()), "deg_and_target_equal_const_frac_of_all_cells": float((same & deg[:, None]).mean())}
    fz = FZ[ds]
    cands = {"f": (PROTO, np.log(np.full(7, 1 / 7))),
             "g": (PROTO, np.log(np.maximum(fz["pi_g"], 1e-300))),
             "hB": (LIB, np.log(np.maximum(fz["pi_B"], 1e-300))[col])}
    for nm, (ah, lp) in cands.items():
        F = np.empty_like(Yf)
        for i in range(0, len(Xf), 20000):
            lpi = lp if lp.ndim == 1 else lp[i:i + 20000]
            F[i:i + 20000] = ah.predictive(Xf[i:i + 20000], Yf[i:i + 20000], lpi)[0]
        cov = (F >= .1) & (F <= .9)
        cov_cons = np.where(deg[:, None], same, cov)
        res[nm] = dict(cov80_nondeg=float(cov[~deg].mean()), cov80_consistent=float(cov_cons.mean()),
                       cov80_as_computed=float(cov.mean()))
    F = np.empty_like(Yf)
    for c in range(7):
        r = col == c
        fzc = LEARN["frozen"][ds]["iK4series"][c]
        ah = AnchoredHaar(np.stack([HH @ S @ HH.T for S in fzc["Sig_c"]]))
        F[r] = ah.predictive(Xf[r], Yf[r], np.log(np.maximum(fzc["pi"], 1e-300)))[0]
    cov = (F >= .1) & (F <= .9)
    res["i_iK4series"] = dict(cov80_nondeg=float(cov[~deg].mean()),
                              cov80_consistent=float(np.where(deg[:, None], same, cov).mean()),
                              cov80_as_computed=float(cov.mean()))
    out[ds] = res
    print(ds, json.dumps(res), flush=True)
pool = {}
for nm in ("f", "g", "hB", "i_iK4series"):
    pool[nm] = {k: float(np.mean([out[ds][nm][k] for ds in DATASETS])) for k in out["ETTh1"][nm]}
out["pooled_equal_weight"] = pool
print(json.dumps(pool, indent=1))
json.dump(out, open(VD + "/v_coverage_fix_results.json", "w"), indent=1)
