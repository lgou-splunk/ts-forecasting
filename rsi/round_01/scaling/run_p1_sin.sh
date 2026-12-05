#!/bin/bash
# Part 1, family B (sinusoid with unknown frequency); sequential, single-threaded BLAS.
cd /home/user/ts-forecasting/rsi/round_01/scaling
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/home/user/ts-forecasting/.venv/bin/python
$PY p1_run.py --family sin --L 16  --N 40000 --placements uniform,jeffreys > logs/p1_sin_L16.log 2>&1
$PY p1_run.py --family sin --L 64  --N 16000 --placements uniform,jeffreys > logs/p1_sin_L64.log 2>&1
$PY p1_run.py --family sin --L 256 --N 6000  --placements uniform,jeffreys > logs/p1_sin_L256.log 2>&1
