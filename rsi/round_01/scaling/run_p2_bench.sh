#!/bin/bash
# Part 2 benchmark; waits for the id-cost job so that my own jobs do not compete for CPU.
cd /home/user/ts-forecasting/rsi/round_01/scaling
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "p1_idcost.py" > /dev/null; do sleep 5; done
BENCH_L=16,64,256,1024,4096 BENCH_N=1024 /home/user/ts-forecasting/.venv/bin/python p2_benchmark.py > logs/p2_benchmark.log 2>&1
