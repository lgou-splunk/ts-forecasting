#!/usr/bin/env bash
# Learning-curve chain, one (n, seed) per process where slow, so every process stays < 10 min.
# Existing models are skipped by train_students.py.
set -e
cd "$(dirname "$0")"
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python train_students.py --n 3000 --seeds 0 1 2 3 4 >> logs/train_n3000.log 2>&1
python train_students.py --n 6000 --seeds 0 1 2 >> logs/train_n6000.log 2>&1
python train_students.py --n 12000 --seeds 0 1 2 >> logs/train_n12000.log 2>&1
for s in 0 1 2; do python train_students.py --n 48000 --seeds $s >> logs/train_n48000.log 2>&1; done
for s in 0 1 2; do python train_students.py --n 96000 --seeds $s >> logs/train_n96000.log 2>&1; done
python train_students.py --n 6000 --seeds 3 4 >> logs/train_n6000.log 2>&1
python train_students.py --n 12000 --seeds 3 4 >> logs/train_n12000.log 2>&1
for s in 3 4; do python train_students.py --n 48000 --seeds $s >> logs/train_n48000.log 2>&1; done
for s in 3 4; do python train_students.py --n 96000 --seeds $s >> logs/train_n96000.log 2>&1; done
echo CHAIN2_DONE > logs/train_chain2.done
