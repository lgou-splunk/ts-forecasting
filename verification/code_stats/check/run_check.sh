#!/usr/bin/env bash
# Re-runs the whole adversarial check of verification/code_stats (fixed seeds; each python call < 10 min).
# Order matters: check_static.py writes the exact sandwich constant used by check_ols_theory.py;
# run_train.sh must precede check_students.py and check_convergence.py.
set -e
cd "$(dirname "$0")"
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python check_static.py         > logs/check_static.log 2>&1
python check_ols_theory.py     > logs/check_ols_theory.log 2>&1
python check_reference.py      > logs/check_reference.log 2>&1
python yw_crosscheck.py        > logs/yw_crosscheck.log 2>&1
./run_train.sh                                   # models/doc_retrain.npz, models/rep0..5.npz (logs/train.log)
python check_students.py       > logs/check_students.log 2>&1
python check_se_calibration.py > logs/check_se_calibration.log 2>&1
python check_convergence.py    > logs/check_convergence.log 2>&1
python check_mlp.py 24000      > logs/check_mlp_n24000.log 2>&1
python summarize_check.py      > logs/summary.log 2>&1
