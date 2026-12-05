#!/usr/bin/env bash
# Adversarial check of the math_part2 findings: re-run every script (fixed seeds).
# Total ~5-7 min on 2 BLAS threads (machine shared), peak RSS ~1.1 GB.  Writes only into ./logs.
set -euo pipefail
cd "$(dirname "$0")"
. ../../../.venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
python ck1_closed_forms.py      > logs/ck1_closed_forms.log      2>&1  # analytic routes, PD margins, S_k caveat, P5b, ranks
python ck2_bayes_mc.py          > logs/ck2_bayes_mc.log          2>&1  # R_Bayes (seed 97531), pairs, students, P1/P1b
CK_SEED=97532 CK_NPLAIN=50000 python ck2_bayes_mc.py > logs/ck2_bayes_mc_seed97532.log 2>&1   # replicate
CK_SEED=97533 CK_NPLAIN=50000 python ck2_bayes_mc.py > logs/ck2_bayes_mc_seed97533.log 2>&1   # replicate
python ck3_prototype_compare.py > logs/ck3_prototype_compare.log 2>&1  # prototype comparisons + constrained retraining
python ck4_generative_cov.py    > logs/ck4_generative_cov.log    2>&1  # independent generators vs covariances
python ck5_exact_checks.py      > logs/ck5_exact_checks.log      2>&1  # exact rational / sympy / 50-digit checks
python ck6_se_calibration.py    > logs/ck6_se_calibration.log    2>&1  # batch-means calibration of MC standard errors
echo "all done; see logs/"
