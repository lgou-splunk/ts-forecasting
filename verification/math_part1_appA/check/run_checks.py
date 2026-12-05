"""Re-run every adversarial check in this directory and regenerate the logs.

Usage:  . /home/user/ts-forecasting/.venv/bin/activate && python run_checks.py [--no-repro]
  1. indep_appA_exact.py  -> logs_indep_appA_exact.txt  (+ results_indep_appA_exact.json; deterministic, no RNG)
  2. indep_appA_mc.py     -> logs_indep_appA_mc.txt     (SeedSequence(31337))
  3. indep_A7.py          -> logs_indep_A7.txt          (SeedSequence(4242))
  4. indep_misc.py        -> logs_indep_misc.txt        (SeedSequence(777), (778))
  5. (unless --no-repro) copies the verifier's six scripts + run_all.py into ./repro, re-runs them there (their outputs
     land in ./repro only) and diffs the regenerated logs/JSON against the verifier's originals.
Writes run_summary.txt (host, wall time, exit codes, peak child RSS).  BLAS threads capped at 2 (shared machine).
"""
import filecmp
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
VDIR = os.path.dirname(HERE)
SCRIPTS = [("indep_appA_exact.py", "logs_indep_appA_exact.txt"), ("indep_appA_mc.py", "logs_indep_appA_mc.txt"),
           ("indep_A7.py", "logs_indep_A7.txt"), ("indep_misc.py", "logs_indep_misc.txt")]
VER_SCRIPTS = ["check_A2_A3.py", "check_A4_A5_A6_symbolic.py", "check_A5_A6_numeric.py", "check_A7.py",
               "check_appA_symbolic.py", "check_appA_mc.py", "run_all.py"]
VER_LOGS = ["logs_A2_A3.txt", "logs_symbolic_A4_A5_A6.txt", "logs_numeric_A5_A6.txt", "logs_A7.txt",
            "logs_appA_symbolic.txt", "logs_appA_mc.txt"]
env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")


def host_info():
    cpu, mem_gib = "unknown", float("nan")
    try:
        with open("/proc/cpuinfo") as fh:
            cpu = next(l.split(":", 1)[1].strip() for l in fh if l.startswith("model name"))
        with open("/proc/meminfo") as fh:
            mem_gib = int(fh.readline().split()[1]) / 1024 ** 2
        with open("/proc/loadavg") as fh:
            load = fh.read().split()[:3]
    except (OSError, StopIteration):
        load = ["?"] * 3
    return (f"host: {platform.node()} | {platform.system()} {platform.release()} | CPU: {cpu} x {os.cpu_count()} vCPU | "
            f"RAM: {mem_gib:.1f} GiB | load avg at start: {' '.join(load)} | Python {platform.python_version()} | "
            f"all computation runs locally in this container (no GPU, no remote compute)")


lines = [host_info()]
print(lines[0], flush=True)
t_all = time.time()
for script, log in SCRIPTS:
    t0 = time.time()
    with open(os.path.join(HERE, log), "w") as fh:
        rc = subprocess.run([sys.executable, script], stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=HERE).returncode
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    lines.append(f"{script:24s} exit={rc}  wall={time.time() - t0:7.1f}s  peak child RSS so far={rss:7.0f} MB  -> {log}")
    print(lines[-1], flush=True)

if "--no-repro" not in sys.argv:
    rdir = os.path.join(HERE, "repro")
    os.makedirs(rdir, exist_ok=True)
    for s in VER_SCRIPTS:
        shutil.copy2(os.path.join(VDIR, s), os.path.join(rdir, s))
    t0 = time.time()
    rc = subprocess.run([sys.executable, "run_all.py"], cwd=rdir, env=env, stdout=subprocess.DEVNULL,
                        stderr=subprocess.STDOUT).returncode
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    lines.append(f"{'verifier run_all.py (repro)':24s} exit={rc}  wall={time.time() - t0:7.1f}s  peak child RSS so far={rss:7.0f} MB")
    for lg in VER_LOGS:
        strip = lambda p: [l for l in open(p) if "elapsed" not in l.lower()]
        same = strip(os.path.join(VDIR, lg)) == strip(os.path.join(rdir, lg))
        lines.append(f"   repro {lg:28s}: {'IDENTICAL to verifier log (timing lines excluded)' if same else 'DIFFERS'}")
    a = json.load(open(os.path.join(VDIR, "results_appA_mc.json")))
    b = json.load(open(os.path.join(rdir, "results_appA_mc.json")))
    dmax = max(abs(a[k][kk] - b[k][kk]) for k in a for kk in a[k]) if a.keys() == b.keys() else float("nan")
    lines.append(f"   repro results_appA_mc.json        : max |difference| = {dmax}")
    for l in lines[-8:]:
        print(l, flush=True)
lines.append(f"total wall time {time.time() - t_all:.1f}s")
print(lines[-1])
with open(os.path.join(HERE, "run_summary.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
