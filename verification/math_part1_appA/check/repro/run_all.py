"""Re-run every check in this directory and regenerate the logs.

Usage:  . /home/user/ts-forecasting/.venv/bin/activate && python run_all.py
All scripts use fixed seeds; BLAS threads are capped at 2 (machine is shared).
Writes logs_*.txt and run_summary.txt (wall time, exit code, peak child RSS, host info).
"""
import os
import platform
import resource
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    ("check_A2_A3.py", "logs_A2_A3.txt"),
    ("check_A4_A5_A6_symbolic.py", "logs_symbolic_A4_A5_A6.txt"),
    ("check_A5_A6_numeric.py", "logs_numeric_A5_A6.txt"),
    ("check_A7.py", "logs_A7.txt"),
    ("check_appA_symbolic.py", "logs_appA_symbolic.txt"),
    ("check_appA_mc.py", "logs_appA_mc.txt"),
]
env = dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")


def host_info():
    cpu = "unknown"
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as fh:
            mem = fh.readline().split()[1]
        mem_gib = int(mem) / 1024 ** 2
    except OSError:
        mem_gib = float("nan")
    return (f"host: {platform.node()} | {platform.system()} {platform.release()} | CPU: {cpu} x {os.cpu_count()} vCPU | "
            f"RAM: {mem_gib:.1f} GiB | Python {platform.python_version()}")


lines = [host_info()]
t_all = time.time()
for script, log in SCRIPTS:
    t0 = time.time()
    with open(os.path.join(HERE, log), "w") as fh:
        rc = subprocess.run([sys.executable, script], stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=HERE).returncode
    rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    lines.append(f"{script:32s} exit={rc}  wall={time.time() - t0:7.1f}s  peak child RSS so far={rss_mb:7.0f} MB  -> {log}")
    print(lines[-1], flush=True)
lines.append(f"total wall time {time.time() - t_all:.1f}s")
print(lines[-1])
with open(os.path.join(HERE, "run_summary.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
