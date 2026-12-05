#!/usr/bin/env bash
# Adversarial check of verification/redteam: re-run every check with fixed seeds.
# Writes only inside this directory (logs/, results/, repro_exp1/, data/). ~1 minute on 4 vCPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="$REPO/.venv/bin/python"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$HERE"
if [ ! -f data/ETTh1.csv ]; then
  mkdir -p data
  curl -sL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv -o data/ETTh1.csv
fi
: > logs/resources.log
"$PY" c01_env_and_repro.py > logs/c01_env_and_repro.log 2>&1   # host facts + byte-level repro of verifier Exp 1
"$PY" ck_run.py c02_misspec_indep.py        # independent out-of-bank panel, non-oracle naive set, student
"$PY" ck_run.py c03_sweep_spotcheck.py      # R09 sweep spot-check (capture ratio, SNtrue vs non-oracle)
"$PY" ck_run.py c04_scale_spotcheck.py      # amplitude mismatch, exact Occam / LLR moments
"$PY" ck_run.py c05_mre_check.py            # P3 vs MRE: 2-D quadrature + Monte Carlo + RevIN representation
"$PY" ck_run.py c06_exact_checks.py         # TV, IC, B3.2, 26.2465%, A_k1, B3.7, B3.3 exact, chi2 bound
"$PY" ck_run.py -I c07_etth1_indep.py --data data/ETTh1.csv   # ETTh1 re-computation (python -I)
"$PY" ck_run.py c08_snr_mismatch.py         # noise-level mismatch (missing B3 caveat)
echo "done; see logs/ and results/"
