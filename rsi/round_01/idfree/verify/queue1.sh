#!/bin/sh
cd /home/user/ts-forecasting/rsi/round_01/idfree/verify
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python v_core.py 24000 1 10 > logs/core_n24000_s1.log 2>&1
python v_core.py 24000 2 10 > logs/core_n24000_s2.log 2>&1
python v_ce_asym.py 48000 0 1 > logs/ce_asym_48000.log 2>&1
python v_core.py 96000 0 2 warm > logs/core_n96000_s0.log 2>&1
python v_core.py 96000 1 2 warm > logs/core_n96000_s1.log 2>&1
