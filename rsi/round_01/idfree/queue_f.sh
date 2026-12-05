#!/bin/sh
# waits for the extended-restart run to finish, then runs method (f)
cd /home/user/ts-forecasting/rsi/round_01/idfree
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
until [ -f results/c_gmm20_K7_n24000_s2.json ]; do sleep 15; done
python run_f_nll.py 24000 gate 0 1 2 > logs/f_gate_n24000.log 2>&1
python run_f_nll.py 24000 full 0 1 2 > logs/f_full_n24000.log 2>&1
