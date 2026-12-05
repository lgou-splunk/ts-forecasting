"""Measure wall time and peak resident memory of every experiment script (answers "where/how much compute").

Each script runs in its own child process (BLAS threads = 2); peak RSS comes from os.wait4 (ru_maxrss).
Scripts are deterministic, so re-running them rewrites identical results/*.json; their stdout is discarded.
Usage: python measure_resources.py   (prints a table; run_all.sh does not call it)
"""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
DATA = str(HERE / "data" / "ETTh1.csv")
JOBS = [
    ([PY, "sanity_checks.py"], "sanity_checks"),
    ([PY, "exp1_misspec.py"], "exp1_misspec"),
    ([PY, "exp1b_scale.py"], "exp1b_scale"),
    ([PY, "exp1c_param_sweep.py"], "exp1c_param_sweep"),
    ([PY, "exp2_identification.py"], "exp2_identification"),
    ([PY, "-I", "exp3_etth1.py", "--data", DATA], "exp3_etth1 (python -I)"),
    ([PY, "-I", "exp4_b3_checks.py", "--data", DATA], "exp4_b3_checks (python -I)"),
    ([PY, "-I", "exp5_equivariant_note.py", DATA], "exp5_equivariant_note (python -I)"),
    ([PY, "posterior_mechanics.py"], "posterior_mechanics"),
    ([PY, "exp6_student_and_b3.py"], "exp6_student_and_b3"),
]


def main():
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    mem_total = [ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith("MemTotal")][0]
    cpu = [ln for ln in Path("/proc/cpuinfo").read_text().splitlines() if ln.startswith("model name")]
    print(f"host: {platform.system()} {platform.release()} | {len(cpu)} logical CPUs ({cpu[0].split(':')[1].strip()})"
          f" | {mem_total.split(':')[1].strip()} RAM | python {platform.python_version()}")
    print(f"{'script':38s} {'wall s':>7s} {'user+sys s':>10s} {'peak RSS MB':>11s}")
    total = 0.0
    for cmd, label in JOBS:
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.time() - t0
        total += wall
        err = p.stderr.read().decode()[-300:] if status else ""
        print(f"{label:38s} {wall:7.1f} {ru.ru_utime + ru.ru_stime:10.1f} {ru.ru_maxrss / 1024:11.0f}"
              + (f"  FAILED: {err}" if status else ""))
    print(f"{'total':38s} {total:7.1f}")


if __name__ == "__main__":
    main()
