#!/usr/bin/env bash
# Re-run every math_part2 check (fixed seeds). Total ~5 min on 2 BLAS threads, < 1.5 GB RAM.
set -euo pipefail
cd "$(dirname "$0")"
. ../../.venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs
python a_symbolic_checks.py        > logs/a_symbolic_checks.log        2>&1   # sympy identities (S1-S10)
python a_numeric_checks.py         > logs/a_numeric_checks.log         2>&1   # nonzero-mean instances K=4, L=5, M=3
python a_zcalibration.py           > logs/a_zcalibration.log           2>&1   # calibration of the MC z-scores
python b1_generative_covariance.py > logs/b1_generative_covariance.log 2>&1   # generative simulation vs prototype covariances
python b_bayes_risk.py             > logs/b_bayes_risk.log             2>&1   # B2-B5, parameter counts, R_Bayes (4.2M + 1M)
python c_propositions.py           > logs/c_propositions.log           2>&1   # new propositions P1b, P5b, P6
python c_testset_check.py          > logs/c_testset_check.log          2>&1   # section 10 test-set numbers vs population values
echo "all done; see logs/"
