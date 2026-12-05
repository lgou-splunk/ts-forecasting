#!/bin/sh
# Method (b) grid at 24k: plain end-to-end MSE (lam=1e-8), 1000 L-BFGS iterations, K in {4,7,10}, seeds 0-2,
# 5 random inits + GMM init (+ truth init as a diagnostic for K=7).
cd /home/user/ts-forecasting/rsi/round_01/idfree
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for job in "$@"; do
  K=${job%_*}; S=${job#*_}
  if [ "$K" = "7" ]; then INITS="rand0 rand1 rand2 rand3 rand4 gmm truth"; else INITS="rand0 rand1 rand2 rand3 rand4 gmm"; fi
  python run_b_e2e.py 24000 $K $S full 1000 1e-8 $INITS >> logs/b_grid_K${K}_s${S}.log 2>&1
done
