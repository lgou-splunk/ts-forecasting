"""C01: (a) where the computation runs (host facts read from /proc and /sys);
(b) does the verifier's Exp 1 reproduce byte-for-byte (claimed sha256 46bf8ea5...4b93)?

(b) imports the verifier's exp1_misspec.py read-only in a child process, redirects its
output directory to check/repro_exp1/ (nothing is written under verification/redteam
except inside check/), and compares the sha256 of the produced JSON with the
verifier's results/exp1_misspec.json. Wall time and peak RSS of the child come from
os.wait4. Usage: python c01_env_and_repro.py
"""
import hashlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

CHECK = Path(__file__).resolve().parent
RED = CHECK.parent
PY = sys.executable


def host_facts():
    cpu = [ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
           if ln.startswith("model name")]
    flags = [ln for ln in Path("/proc/cpuinfo").read_text().splitlines() if ln.startswith("flags")][0]
    mem = [ln for ln in Path("/proc/meminfo").read_text().splitlines() if ln.startswith(("MemTotal", "SwapTotal"))]
    cmd = Path("/proc/cmdline").read_text()
    print("HOST FACTS")
    print(f"  kernel            : {platform.release()}  (hostname '{platform.node()}')")
    print(f"  logical CPUs      : {len(cpu)} x {cpu[0]}")
    print(f"  'hypervisor' flag : {'hypervisor' in flags.split()}   avx512f: {'avx512f' in flags.split()}"
          f"   amx_tile: {'amx_tile' in flags.split()}")
    print("  memory            : " + "; ".join(m.replace('  ', '') for m in mem))
    print(f"  firecracker init  : {'--firecracker-init' in cmd}   (kernel cmdline token)")
    gpu = [p for p in os.listdir("/dev") if p.startswith(("nvidia", "dri"))]
    print(f"  GPU device nodes  : {gpu if gpu else 'none (/dev/nvidia*, /dev/dri absent)'}")
    import numpy, scipy  # noqa: E401
    print(f"  python {platform.python_version()} | numpy {numpy.__version__} | scipy {scipy.__version__}")
    print(f"  load average      : {os.getloadavg()}")


CHILD = r"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
sys.path.insert(0, {red!r})
import exp1_misspec as e
e.HERE = Path({out!r})
sys.argv = ['exp1_misspec.py']
e.main()
"""


def main():
    host_facts()
    out = CHECK / "repro_exp1"
    (out / "results").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    p = subprocess.Popen([PY, "-c", CHILD.format(red=str(RED), out=str(out))], cwd=str(CHECK), env=env,
                         stdout=open(CHECK / "logs" / "c01_repro_exp1_stdout.log", "w"), stderr=subprocess.PIPE)
    _, status, ru = os.wait4(p.pid, 0)
    wall = time.time() - t0
    err = p.stderr.read().decode()[-500:]
    print("\nREPRODUCTION OF VERIFIER EXP 1 (seed 20261205)")
    print(f"  exit status {status}; wall {wall:.1f} s; user+sys {ru.ru_utime + ru.ru_stime:.1f} s;"
          f" peak RSS {ru.ru_maxrss / 1024:.0f} MB" + (f"; stderr: {err}" if status else ""))
    mine = hashlib.sha256((out / "results" / "exp1_misspec.json").read_bytes()).hexdigest()
    theirs = hashlib.sha256((RED / "results" / "exp1_misspec.json").read_bytes()).hexdigest()
    print(f"  sha256 reproduced : {mine}")
    print(f"  sha256 verifier   : {theirs}")
    print(f"  claimed prefix/suffix 46bf8ea5...4b93 ; identical = {mine == theirs}")


if __name__ == "__main__":
    main()
