#!/bin/sh
cd /home/user/ts-forecasting/rsi/round_01/idfree/verify
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "queue3.sh" > /dev/null; do sleep 5; done
python v_mlp.py select_ext 20k > logs/mlp_select_20k_ext.log 2>&1
python v_ce_asym.py 24000 0 1 2 > logs/ce_asym_24000.log 2>&1
python v_params.py > logs/params.log 2>&1
