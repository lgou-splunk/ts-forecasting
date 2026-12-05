#!/bin/bash
# Part 1, family A (AR(1)); sequential, single-threaded BLAS.
cd /home/user/ts-forecasting/rsi/round_01/scaling
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python p1_run.py --family ar --L 16   --N 40000 > logs/p1_ar_L16.log 2>&1
python p1_run.py --family ar --L 64   --N 20000 > logs/p1_ar_L64.log 2>&1
python p1_run.py --family ar --L 256  --N 10000 > logs/p1_ar_L256.log 2>&1
python p1_run.py --family ar --L 1024 --N 6000  > logs/p1_ar_L1024.log 2>&1
