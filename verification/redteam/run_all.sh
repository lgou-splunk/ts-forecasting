#!/usr/bin/env bash
# Re-run every red-team experiment with fixed seeds; logs go to logs/, JSON to results/.
# Total wall time ~3-4 minutes on 4 vCPU (BLAS limited to 2 threads); peak RSS < 1 GB.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY="$REPO/.venv/bin/python"
DATA="$HERE/data/ETTh1.csv"
if [ ! -f "$DATA" ]; then
  mkdir -p "$HERE/data"
  curl -sL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv -o "$DATA"
fi
echo "ETTh1 sha256 (expected f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066):"
sha256sum "$DATA"
cd "$HERE"
"$PY" sanity_checks.py                      > logs/sanity_checks.log 2>&1
"$PY" exp1_misspec.py                       > logs/exp1_misspec.log 2>&1
"$PY" exp1_misspec.py --seed 31415926       > logs/exp1_misspec_seed31415926.log 2>&1
"$PY" exp1b_scale.py                        > logs/exp1b_scale.log 2>&1
"$PY" exp1c_param_sweep.py                  > logs/exp1c_param_sweep.log 2>&1
"$PY" exp2_identification.py                > logs/exp2_identification.log 2>&1
"$PY" -I exp3_etth1.py --data "$DATA"       > logs/exp3_etth1.log 2>&1
"$PY" -I exp4_b3_checks.py --data "$DATA"   > logs/exp4_b3_checks.log 2>&1
"$PY" -I exp5_equivariant_note.py "$DATA"   > logs/exp5_equivariant_note.log 2>&1
"$PY" posterior_mechanics.py                > logs/posterior_mechanics.log 2>&1
"$PY" exp6_student_and_b3.py               > logs/exp6_student_and_b3.log 2>&1
"$PY" make_summary.py                       > logs/make_summary.log 2>&1
"$PY" make_figures.py                       > logs/make_figures.log 2>&1
echo "done; see logs/ and results/"
