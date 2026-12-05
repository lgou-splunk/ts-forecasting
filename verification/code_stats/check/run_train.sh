#!/usr/bin/env bash
# Sequential training of the adversarial-check replicates (one process per model, each < 10 min).
set -e
cd "$(dirname "$0")"
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python train_one.py doc >> logs/train.log 2>&1
for r in 0 1 2 3 4 5; do
  [ -f models/rep$r.npz ] || python train_one.py rep $r >> logs/train.log 2>&1
done
echo TRAIN_DONE >> logs/train.log
