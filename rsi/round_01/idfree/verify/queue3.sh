#!/bin/sh
cd /home/user/ts-forecasting/rsi/round_01/idfree/verify
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python v_mlp.py select 20k > logs/mlp_select_20k.log 2>&1
python v_mlp.py select 2k > logs/mlp_select_2k.log 2>&1
python v_misc.py > logs/misc.log 2>&1
