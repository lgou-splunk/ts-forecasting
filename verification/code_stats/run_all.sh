#!/usr/bin/env bash
# Full re-run of the code_stats verification (fixed seeds; every python call < 10 min on 2 threads).
# Training processes skip models that already exist in models/.
set -e
cd "$(dirname "$0")"
. /home/user/ts-forecasting/.venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python static_audit.py            > logs/static_audit.log 2>&1
python mutation_tests.py          > logs/mutation_tests.log 2>&1
python gradcheck_power.py         > logs/gradcheck_power.log 2>&1
python se_calibration.py          > logs/se_calibration.log 2>&1
python train_students.py --n 24000 --seeds 0 1 2 3 4 5 6 7 8 9 --doc  >> logs/train_n24000_part1.log 2>&1
python train_students.py --n 24000 --seeds 10 11 12 13 14 15 16 17 18 19 >> logs/train_n24000_part2.log 2>&1
for n in 3000 6000 12000; do python train_students.py --n $n --seeds 0 1 2 3 4 >> logs/train_n$n.log 2>&1; done
for n in 48000 96000; do for s in 0 1 2 3 4; do python train_students.py --n $n --seeds $s >> logs/train_n$n.log 2>&1; done; done
python evaluate_students.py       > logs/evaluate_all.log 2>&1      # all models/*.npz + document artifact
python convergence_check.py doc s11 s0 n3000_s0 n3000_s1 > logs/convergence_check.log 2>&1
python reference_analysis.py      > logs/reference_analysis.log 2>&1
python summarize.py               > logs/summarize.log 2>&1
python make_tables.py             > logs/tables.log 2>&1
python plot_learning_curves.py
