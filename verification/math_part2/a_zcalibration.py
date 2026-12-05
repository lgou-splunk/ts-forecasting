"""Calibration of the Monte Carlo z-scores used in a_numeric_checks.py.

Replicates two of the moment tests 4x with fresh seeds (instances 101, 202) and checks
that the pooled z-scores look N(0,1) (mean z^2 ~ 1, KS test).  This guards against
an isolated |z| ~ 3.6 in a_numeric_checks.log being read as a failure.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
from pathlib import Path
import numpy as np
from scipy.stats import kstest
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmix import GaussMixForecaster  # noqa: E402
from a_numeric_checks import random_instance, L, M  # noqa: E402

N = 2_000_000
allz_cov, allz_mean = [], []
for seed in (101, 202):
    rng = np.random.default_rng(seed)
    pi, mu, Sig = random_instance(rng)
    model = GaussMixForecaster(pi, mu, Sig, L)
    for rep in range(4):
        r2 = np.random.default_rng([seed, 99, rep])
        for k in range(len(pi)):
            lam, U = np.linalg.eigh(Sig[k])
            Xk = mu[k] + r2.standard_normal((N, L + M)) @ (U * np.sqrt(lam)).T
            e = Xk[:, L:] - Xk[:, :L] @ model.A[k].T - model.b[k]
            Sk = model.S[k]
            ce = e.T @ e / N
            se = np.sqrt((np.outer(np.diag(Sk), np.diag(Sk)) + Sk ** 2) / N)
            iu = np.triu_indices(M)
            allz_cov.extend(((ce - Sk) / se)[iu])
        X, Z = model.sample(N, r2)
        z = (X.mean(0) - pi @ mu) / (X.std(0, ddof=1) / np.sqrt(N))
        allz_mean.extend(z)
for name, z in (("Cov(e_k)=S_k entries", np.array(allz_cov)), ("mixture mean", np.array(allz_mean))):
    print(f"{name}: n={len(z)}, mean z={z.mean():+.3f}, mean z^2={np.mean(z ** 2):.3f}, "
          f"max|z|={np.abs(z).max():.2f}, KS p={kstest(z, 'norm').pvalue:.3f}")
