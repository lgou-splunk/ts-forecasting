#!/bin/bash
# Direct Monte-Carlo check of the sinusoid family at L=1024 (uniform banks), after the L=256 run ends.
cd /home/user/ts-forecasting/rsi/round_01/scaling
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "p1_run.py --family sin --L 256" > /dev/null; do sleep 5; done
/home/user/ts-forecasting/.venv/bin/python p1_run.py --family sin --L 1024 --N 1200 --ngl 6 --amp_factor 4 \
    --placements uniform > logs/p1_sin_L1024.log 2>&1
