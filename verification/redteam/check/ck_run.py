"""Run one check script in a child process; tee its stdout to logs/<name>.log and append
wall time / CPU time / peak RSS (os.wait4) to logs/resources.log.
Usage: python ck_run.py c02_misspec_indep.py [args...]
"""
import os
import subprocess
import sys
import time
from pathlib import Path

CHECK = Path(__file__).resolve().parent


def main():
    iso = sys.argv[1] == "-I"
    argv = sys.argv[2:] if iso else sys.argv[1:]
    script, args = argv[0], argv[1:]
    name = Path(script).stem
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")
    log = CHECK / "logs" / f"{name}.log"
    t0 = time.time()
    with open(log, "w") as fh:
        p = subprocess.Popen([sys.executable, *(["-I"] if iso else []), script, *args], cwd=str(CHECK), env=env,
                             stdout=fh, stderr=subprocess.STDOUT)
        _, status, ru = os.wait4(p.pid, 0)
    wall = time.time() - t0
    line = (f"{name:28s} status {status:3d}  wall {wall:7.1f} s  cpu {ru.ru_utime + ru.ru_stime:7.1f} s"
            f"  peakRSS {ru.ru_maxrss / 1024:6.0f} MB  load {os.getloadavg()[0]:.2f}")
    with open(CHECK / "logs" / "resources.log", "a") as fh:
        fh.write(line + "\n")
    print(log.read_text())
    print(line)
    sys.exit(0 if status == 0 else 1)


if __name__ == "__main__":
    main()
