"""Two-sided report for the model-level RSI step: cost of the real-data-adapted forecasters on the
ORIGINAL synthetic benchmark B-loc-scale (prototype prior, uniform pi, c ~ N(0,10^2),
log s ~ U(log .1, log 10); seed 4242, n = 200k; normalized MSE = MSE / s^2), where the uniform-pi
Haar forecaster f is the minimum-risk equivariant rule. Paired differences vs f, SE over iid windows.
"""
import json
import os
import pickle
import sys

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/user/ts-forecasting/original")

import numpy as np

from rd_common import DATASETS, L, M
from rd_banks import HaarBank, library_covariances, prototype_covariances
from rd_models import predict_mlp, predict_ols_lastdiff
from closed_form_pipeline import pattern_bank, sample

FZ = pickle.load(open(os.path.join(HERE, "frozen_params.pkl"), "rb"))
LR = pickle.load(open(os.path.join(HERE, "frozen_learned.pkl"), "rb"))
frozen, sel = FZ["frozen"], FZ["selection"]
H = LR["H"]
T = L + M
bank = pattern_bank(L, M)
pi7 = np.full(7, 1 / 7)
rng = np.random.default_rng(4242)
n = 200_000
Z, ids = sample(bank, pi7, n, rng)
c = rng.normal(0, 10, size=(n, 1))
s = np.exp(rng.uniform(np.log(0.1), np.log(10), size=(n, 1)))
Wd = c + s * Z
X, Y = Wd[:, :L], Wd[:, L:]
pn, pc = prototype_covariances()
hb7 = HaarBank(pc, pn)
lib = library_covariances()
hbl = HaarBank(np.stack([x[2] for x in lib]))
CH = 25000


def run(hb, logpi):
    return np.concatenate([hb.forecast(X[i:i + CH], logpi)[0] for i in range(0, n, CH)])


def nmse(P):
    return np.mean((Y - P) ** 2, axis=1) / s[:, 0] ** 2


def learned(ds, variant, col=None):
    fz = LR["frozen"][ds][variant]
    if col is not None:
        fz = fz[col]
    covs = np.stack([H @ S @ H.T + np.ones((T, T)) for S in fz["Sig_c"]])
    return HaarBank(covs), np.log(np.maximum(fz["pi"], 1e-300))


base = nmse(run(hb7, np.log(pi7)))
out = {"benchmark": "B-loc-scale (seed 4242, n=200000)", "f_haar_proto_uniform": float(base.mean()),
       "f_se": float(base.std(ddof=1) / np.sqrt(n)), "per_dataset": {}}
safe = lambda p: np.log(np.maximum(p, 1e-300))
ich = LR["chosen"]
for ds in DATASETS:
    fz = frozen[ds]
    res = {}
    cands = {"g_haar_proto_EB": lambda: nmse(run(hb7, safe(fz["pi_g"]))),
             "hA_lib_EB_dataset": lambda: nmse(run(hbl, safe(fz["pi_A"]))),
             "hB_lib_EB_series(avg over 7 series priors)": lambda: np.mean(
                 [nmse(run(hbl, safe(fz["pi_B"][cc]))) for cc in range(7)], axis=0),
             "d_ols(selected, pooled)": lambda: nmse(predict_ols_lastdiff(X, fz["coef_int" if sel["d_ols"] == "d_ols[int]" else "coef_noint"])),
             "d2_mlp(selected)": lambda: nmse(predict_mlp(X, fz["mlps"][(32, 32) if "32" in sel["d2_mlp"] else (128, 128)])),
             }
    if ich.endswith("series"):
        cands[f"i_learned_{ich}(avg over 7 series)"] = lambda: np.mean(
            [nmse(run(*learned(ds, ich, cc))) for cc in range(7)], axis=0)
    else:
        cands[f"i_learned_{ich}"] = lambda: nmse(run(*learned(ds, ich)))
    for name, fn in cands.items():
        v = fn()
        d = v - base
        res[name] = dict(nMSE=float(v.mean()), diff_vs_f=float(d.mean()),
                         diff_se=float(d.std(ddof=1) / np.sqrt(n)))
    out["per_dataset"][ds] = res
    print(ds, json.dumps(res, indent=1), flush=True)
json.dump(out, open(os.path.join(HERE, "inprior_cost_results.json"), "w"), indent=2)
