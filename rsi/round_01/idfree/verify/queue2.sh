#!/bin/sh
cd /home/user/ts-forecasting/rsi/round_01/idfree/verify
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "v_e2e.py 24000 . gate_" > /dev/null; do sleep 5; done
python v_e2e.py 24000 0 e2e_full truth 1e-8 1000 >> logs/e2e_runs.log 2>&1
python v_e2e.py 24000 0 e2e_full em 1e-8 1000 >> logs/e2e_runs.log 2>&1
python v_e2e.py 24000 0 e2e_red em 1e-8 1000 >> logs/e2e_runs.log 2>&1
python v_e2e.py 24000 0 e2e_full rand0 1e-8 1000 >> logs/e2e_runs.log 2>&1
python v_e2e.py 24000 1 e2e_full truth 1e-8 1000 >> logs/e2e_runs.log 2>&1
while [ ! -f results/core_n24000_s1.json ]; do sleep 10; done
python v_e2e.py 24000 1 e2e_full em 1e-8 1000 >> logs/e2e_runs.log 2>&1
python v_e2e.py 24000 0 e2e_full em 1e-4 1000 >> logs/e2e_runs.log 2>&1
python v_e2e.py 24000 0 e2e_full em 1e-3 1000 >> logs/e2e_runs.log 2>&1
