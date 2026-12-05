#!/usr/bin/env bash
# Sequential training chain (each python call is its own process, each < 10 min).
set -e
cd "$(dirname "$0")"
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python train_students.py --n 24000 --seeds 0 1 2 3 4 5 6 7 8 9 --doc >> logs/train_n24000_part1.log 2>&1
python train_students.py --n 24000 --seeds 10 11 12 13 14 15 16 17 18 19 > logs/train_n24000_part2.log 2>&1
python train_students.py --n 3000 --seeds 0 1 2 3 4 > logs/train_n3000.log 2>&1
python train_students.py --n 6000 --seeds 0 1 2 3 4 > logs/train_n6000.log 2>&1
python train_students.py --n 12000 --seeds 0 1 2 3 4 > logs/train_n12000.log 2>&1
python train_students.py --n 48000 --seeds 0 1 2 > logs/train_n48000_part1.log 2>&1
python train_students.py --n 48000 --seeds 3 4 > logs/train_n48000_part2.log 2>&1
python train_students.py --n 96000 --seeds 0 1 > logs/train_n96000_part1.log 2>&1
python train_students.py --n 96000 --seeds 2 3 > logs/train_n96000_part2.log 2>&1
python train_students.py --n 96000 --seeds 4 > logs/train_n96000_part3.log 2>&1
echo CHAIN_DONE >> logs/train_chain.done
