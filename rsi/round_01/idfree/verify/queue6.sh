#!/bin/sh
cd /home/user/ts-forecasting/rsi/round_01/idfree/verify
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python v_e2e.py 24000 1 e2e_full em 1e-4 1000 >> logs/e2e_lam_runs2.log 2>&1
python v_e2e.py 24000 2 e2e_full em 1e-4 1000 >> logs/e2e_lam_runs2.log 2>&1
python v_e2e.py 24000 1 gate_mse truth 1e-4 3000 >> logs/e2e_lam_runs2.log 2>&1
