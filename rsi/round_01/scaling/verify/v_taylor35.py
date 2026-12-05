"""Taylor-3 and Taylor-5 bank excess at L=16 on the same fresh test set as v_nonmarkov.py (for the
matched-state-dimension comparison with Matern-5/2 (d=3) and Matern-9/2 (d=5))."""
import os, sys, json
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v_nonmarkov as nm
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank
L, M, T = 16, 8, 24
tau = np.arange(T, dtype=float)
bank = pattern_bank(L, M)
names = [b["name"] for b in bank]
exact = [nm.entry(b["covariance"], L) for b in bank]
rng = np.random.default_rng(np.random.SeedSequence([4242, 16, 7]))
traj = nm.sample(exact, 100000, rng, L)
X = traj[:, :L]
m_ex = nm.bayes_mean(X, exact)
cosw = np.cos(2 * np.pi * tau / 8)
out = {}
for N in (3, 5):
    ents = list(exact)
    ents[names.index("RBF")] = nm.entry(nm.toep(nm.taylor_kernel(N, 3.0, tau), T), L)
    ents[names.index("local_periodic")] = nm.entry(nm.toep(cosw * nm.taylor_kernel(N, 12.0, tau), T), L)
    ex = np.sum((nm.bayes_mean(X, ents) - m_ex) ** 2, 1) / M
    out[f"taylor{N}"] = dict(excess=float(ex.mean()), se=float(ex.std(ddof=1) / np.sqrt(len(ex))))
    print(N, out[f"taylor{N}"], flush=True)
json.dump(out, open(os.path.join(HERE, "v_taylor35.json"), "w"), indent=1)
