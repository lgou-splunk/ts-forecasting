"""Confirmatory re-test for the P1 falsification run.

Any (non exact-zero) instance in which some bound had slack < -2 IS-SE in the main run, or in which IS and plain MC
disagreed by more than 3 SE in the non-rare regime, is re-estimated with FRESH
random numbers and 10x larger samples: IS with 4e5 draws per pair and plain MC with 2e6 histories; for the regression
bound we also recompute the paired excess E||f - m||^2/M on 1e6 fresh histories, which gives an implied
ID = (R(f) - R_oracle) - excess with tiny SE.  Output: out/p1_falsification_retest.json.
"""
import os
import sys
import json
import glob
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p1_falsification import all_specs, make_instance, MASTER_SEED
from p1_lib import is_pair, mc_identification, regression_features, regression_upper, regression_predict

rows = []
for fn in sorted(glob.glob(os.path.join(HERE, "out", "falsification_shard*.json"))):
    rows += json.load(open(fn))
NAMES_LO = ["seed_lower", "gcs_lower", "dict_lower"]
NAMES_UP = ["seed_upper", "chernoff_upper", "genchernoff_upper"]


def slacks(r, ID, se):
    out = {n: (ID - r["ID_" + n]) / se for n in NAMES_LO}
    out.update({n: (r["ID_" + n] - ID) / se for n in NAMES_UP})
    out["regression_upper"] = (r["regression_upper"] - r["R_oracle"] - ID) / se
    return out


cands = []
for r in rows:
    if "error" in r or (r["spec"]["family"] == "coincide" and r["spec"]["K"] == 2):
        continue
    z = slacks(r, r["ID_IS"], r["ID_IS_se"])
    zim = (r["ID_IS"] - r["ID_MC"]) / np.sqrt(r["ID_IS_se"] ** 2 + r["ID_MC_se"] ** 2)
    nonrare = r["maxBC"] >= 1e-3 and r["ID_IS"] >= 1e-6
    if min(z.values()) < -2 or (nonrare and abs(zim) > 3):
        cands.append((r, z))
print(f"{len(cands)} instances to re-test", flush=True)
specs = {s["index"]: s for s in all_specs()}
res = []
t0 = time.time()
for r, z0 in cands:
    spec = specs[r["spec"]["index"]]
    mix, _ = make_instance(spec, np.random.default_rng([MASTER_SEED, spec["index"]]))
    rng = np.random.default_rng([MASTER_SEED, spec["index"], 77])
    est = var = 0.0
    for k in range(mix.K):
        for j in range(k + 1, mix.K):
            e, s, _, _ = is_pair(mix, k, j, 400_000, rng)
            est += e
            var += s ** 2
    se = float(np.sqrt(var))
    mcm, mcs, _ = mc_identification(mix, 2_000_000, rng)
    feats = regression_features(mix)
    ru, info = regression_upper(mix, feats)
    X, _ = mix.sample_x(1_000_000, rng)
    f = regression_predict(mix, feats, info, X)
    w = mix.posterior(X)
    m = np.einsum("nk,nkm->nm", w, mix.experts(X))
    e2 = np.sum((f - m) ** 2, axis=1) / mix.M
    implied = ru - mix.R_oracle - e2.mean()
    z1 = slacks(r, est, se)
    res.append(dict(spec=spec, main_run_min_slack=min(z0.values()), main_run_worst=min(z0, key=z0.get),
                    retest_ID_IS=est, retest_ID_IS_se=se, retest_ID_MC=mcm, retest_ID_MC_se=mcs,
                    IS_vs_MC_z=(est - mcm) / np.sqrt(se ** 2 + mcs ** 2), implied_ID_from_regression=implied,
                    implied_vs_IS_z=(implied - est) / se, retest_slacks=z1, retest_min_slack=min(z1.values()),
                    retest_regression_excess=float(e2.mean()), retest_regression_excess_se=float(e2.std(ddof=1) / np.sqrt(len(e2)))))
    print(f"[{time.time() - t0:.0f}s] {spec}: main min z {min(z0.values()):.2f} -> retest min z {min(z1.values()):.2f} "
          f"(IS vs MC z {res[-1]['IS_vs_MC_z']:.2f})", flush=True)
json.dump(dict(n_retested=len(res), results=res,
               all_retest_min_slack_gt_m3=bool(all(x["retest_min_slack"] > -3 for x in res))),
          open(os.path.join(HERE, "out", "p1_falsification_retest.json"), "w"), indent=1, default=float)
