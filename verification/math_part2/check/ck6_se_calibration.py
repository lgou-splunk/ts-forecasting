"""CHECK 6: is the naive SE of the stratified control-variate estimator reliable (heavy tails of ident)?
Batch-means calibration in the AR_pos and linear_trend strata (the two strata where this check's
replicates and the verifier's run differ most): 40 independent batches of 50k histories each.
Run: python ck6_se_calibration.py  (~1 min)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import numpy as np
from scipy import stats
import ck_lib as c

mix = c.Mix(c.all_sigmas())
NB, NPER = 40, 50_000
for nm in ("AR_pos", "linear_trend", "RBF"):
    rng = np.random.default_rng(np.random.SeedSequence([24680, c.NAMES.index(nm)]))
    bm, allv = [], []
    for b in range(NB):
        X = c.simulate(nm, NPER, rng)[:, :c.L]
        v = mix.predict(X)["ident"]
        bm.append(v.mean())
        allv.append(v)
    allv = np.concatenate(allv)
    bm = np.array(bm)
    naive = allv.std(ddof=1) / np.sqrt(len(allv))
    batch = bm.std(ddof=1) / np.sqrt(NB)
    print(f"{nm:13s} n={len(allv)}: mean ident {allv.mean():.5f}; naive SE {naive:.6f}; batch-means SE {batch:.6f} "
          f"(ratio {batch / naive:.2f}); SD {allv.std():.4f}, max {allv.max():.3f}, excess kurtosis {stats.kurtosis(allv):.1f}, "
          f"top-0.1% share of the sum {np.sort(allv)[-len(allv)//1000:].sum() / allv.sum():.3f}")
