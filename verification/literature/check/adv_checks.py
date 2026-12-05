#!/usr/bin/env python
"""Adversarial checker, literature dimension: independent re-computations.

Every number cited by the checker's structured output is printed by this script
(log: adv_checks.log, numbers also in adv_checks_results.json). CPU only, fixed
seeds, re-runnable.  Run from the repo root:

    . .venv/bin/activate && python verification/literature/check/adv_checks.py

Sections
  0  Environment: where this computation runs (answers the user's question).
  1  Spot-check of verifier check A with an implementation that does NOT reuse the
     prototype's covariances: covariances rebuilt from the stated spec, scipy.stats
     log-densities, np.linalg.solve Schur complements (GMR / QDA posterior).
  2  Spot-check of verifier check B with DIFFERENT state-space realisations
     (periodic as a 2nd-order companion recursion; trend as level+slope).
  3  Spot-check of verifier check E: exact symbolic (sympy, rational arithmetic)
     proof instance of the Sec. 7.1 identity on a non-Gaussian discrete law with a
     fully symbolic affine predictor.
  4  Parameter counting: feature rank, softmax shift redundancy in the saved gate.
  5  KernelSynth (Chronos) kernel bank: duplicates and numerical rank of the
     component covariances (does Part 2's assumption C_k > 0 hold?).
  6  Appendix A / Bhattacharyya mapping: exact Bhattacharyya coefficient between
     the AR(+r) and AR(-r) history laws vs the document's A_n, endpoint variance q,
     and the spectral Bhattacharyya rate 1/2 log(1+r^2).
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import sys

sys.dont_write_bytecode = True

import importlib.util
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import integrate, stats
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
spec = importlib.util.spec_from_file_location("proto", REPO / "original" / "closed_form_pipeline.py")
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)

L, H = 16, 8
SEED = 777_2026_12  # checker's own seed
RES = {}


def header(title):
    print("\n" + "=" * 78 + "\n" + title + "\n" + "=" * 78, flush=True)


# --------------------------------------------------------------------------- 0
def section0():
    header("0. Environment: where this computation runs")
    info = {}
    info["python"] = platform.python_version()
    info["numpy"] = np.__version__
    info["scipy"] = scipy.__version__
    info["kernel"] = platform.release()
    info["machine"] = platform.machine()
    info["logical_cpus"] = os.cpu_count()
    with open("/proc/cpuinfo") as fh:
        txt = fh.read()
    info["cpu_model"] = next((l.split(":", 1)[1].strip() for l in txt.splitlines()
                              if l.startswith("model name")), "unknown")
    flags = next((l.split(":", 1)[1].split() for l in txt.splitlines()
                  if l.startswith("flags")), [])
    info["cpu_flag_hypervisor"] = "hypervisor" in flags
    with open("/proc/meminfo") as fh:
        info["mem_total"] = fh.readline().split(":", 1)[1].strip()
    try:
        virt = subprocess.run(["systemd-detect-virt"], capture_output=True, text=True).stdout.strip()
    except OSError:
        virt = "n/a"
    info["systemd_detect_virt"] = virt or "n/a"
    info["gpu_device_nodes"] = sorted(d for d in os.listdir("/dev") if "nvidia" in d or d == "dri")
    info["blas_threads"] = os.environ["OPENBLAS_NUM_THREADS"]
    with open("/proc/loadavg") as fh:
        info["loadavg_at_start"] = fh.read().split()[:3]
    for k, v in info.items():
        print(f"  {k:22s} {v}")
    print("  note: '-fc-' kernel + 'hypervisor' CPU flag => guest VM (Firecracker-style microVM);\n"
          "        systemd-detect-virt reports the container layer. No GPU device nodes.\n"
          "        The language model itself does not run here; only the tool commands do.")
    RES["environment"] = info


# --------------------------------------------------------------------------- 1
def spec_covariances():
    """Covariances rebuilt from the textual spec (not from proto.pattern_bank)."""
    t = np.arange(-15, 9, dtype=float)
    lag = np.subtract.outer(t, t)
    a = np.abs(lag)
    per = np.cos(2 * np.pi * lag / 8.0)
    ts = t / 15.0
    lat = {
        "white": np.eye(24),
        "AR_positive_OU": 0.85 ** a,
        "AR_negative": np.where(a.astype(int) % 2 == 0, 1.0, -1.0) * 0.85 ** a,
        "periodic": per,
        "local_periodic": per * np.exp(-lag ** 2 / 288.0),
        "RBF": np.exp(-lag ** 2 / 18.0),
        "linear_trend": 0.6 + 0.4 * np.outer(ts, ts),
    }
    return {k: v + (0.1 + 1e-10) * np.eye(24) for k, v in lat.items()}


def section1():
    header("1. Independent GMR / QDA-posterior recomputation (spot-check of verifier check A)")
    bank = proto.pattern_bank(L, H)
    covs = spec_covariances()
    names = [b["name"] for b in bank]
    spec_gap = max(float(np.max(np.abs(covs[n] - b["covariance"]))) for n, b in zip(names, bank))
    print(f"  max |spec covariance - prototype covariance| over 7 mechanisms = {spec_gap:.1e}")
    pi = np.full(7, 1 / 7)
    rng = np.random.default_rng(SEED)
    n = 5000
    z = rng.integers(0, 7, n)
    W = np.empty((n, 24))
    for k, nm in enumerate(names):
        idx = np.flatnonzero(z == k)
        W[idx] = rng.multivariate_normal(np.zeros(24), covs[nm], size=len(idx), method="eigh")
    X = W[:, :L]
    logp = np.column_stack([stats.multivariate_normal(np.zeros(L), covs[nm][:L, :L]).logpdf(X)
                            for nm in names]) + np.log(pi)
    w = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
    mk, sk = [], []
    for nm in names:
        S = covs[nm]
        C, B, D = S[:L, :L], S[L:, :L], S[L:, L:]
        A = np.linalg.solve(C, B.T).T
        mk.append(X @ A.T)
        sk.append(np.diag(D - A @ B.T))
    mk = np.stack(mk, 1)
    m = np.einsum("nk,nkh->nh", w, mk)
    V = np.einsum("nk,kh->nh", w, np.stack(sk)) + np.einsum("nk,nkh->nh", w, (mk - m[:, None]) ** 2)
    m_doc, V_doc, w_doc, _ = proto.bayes_prediction(X, bank, pi)
    out = dict(n=n, spec_vs_proto_cov_gap=spec_gap,
               max_abs_w=float(np.max(np.abs(w - w_doc))),
               max_abs_m=float(np.max(np.abs(m - m_doc))),
               max_abs_Vdiag=float(np.max(np.abs(V - V_doc))))
    for k, v in out.items():
        print(f"  {k:24s} {v}")
    RES["s1_gmr_independent"] = out


# --------------------------------------------------------------------------- 2
def kalman(X, F, Q, P0, Hrow, noise):
    n = X.shape[0]
    d = F.shape[0]
    m = np.zeros((n, d))
    P = P0.copy()
    ll = np.zeros(n)
    for i in range(L):
        if i > 0:
            m = m @ F.T
            P = F @ P @ F.T + Q
        S = float(Hrow @ P @ Hrow) + noise
        v = X[:, i] - m @ Hrow
        ll += -0.5 * (np.log(2 * np.pi * S) + v ** 2 / S)
        K = P @ Hrow / S
        m = m + np.outer(v, K)
        P = P - np.outer(K, K) * S
    pred = np.empty((n, H))
    for h in range(H):
        m = m @ F.T
        P = F @ P @ F.T + Q
        pred[:, h] = m @ Hrow
    return ll, pred


def section2():
    header("2. Alternative state-space realisations vs Gaussian conditioning (spot-check of B)")
    bank = proto.pattern_bank(L, H)
    byname = {b["name"]: b for b in bank}
    noise = 0.1 + 1e-10
    om = 2 * np.pi / 8
    models = {
        # f_t = 2 cos(om) f_{t-1} - f_{t-2}; state [f_t, f_{t-1}] (companion form, Q=0)
        "periodic": (np.array([[2 * np.cos(om), -1.0], [1.0, 0.0]]), np.zeros((2, 2)),
                     np.array([[1.0, np.cos(om)], [np.cos(om), 1.0]]), np.array([1.0, 0.0])),
        # level_{t+1} = level_t + slope/15, slope constant; level_{-15} = a - b
        "linear_trend": (np.array([[1.0, 1 / 15], [0.0, 1.0]]), np.zeros((2, 2)),
                         np.array([[1.0, -0.4], [-0.4, 0.4]]), np.array([1.0, 0.0])),
        "AR_negative": (np.array([[-0.85]]), np.array([[1 - 0.85 ** 2]]), np.eye(1), np.array([1.0])),
    }
    rng = np.random.default_rng(SEED + 1)
    out = {}
    for nm, (F, Q, P0, Hr) in models.items():
        b = byname[nm]
        X = (rng.standard_normal((4000, 24)) @ b["chol"].T)[:, :L]
        ll, pred = kalman(X, F, Q, P0, Hr, noise)
        ll_g = -0.5 * (L * np.log(2 * np.pi) + b["logdet"] + np.einsum("ni,ij,nj->n", X, b["precision"], X))
        out[nm] = dict(max_abs_loglik=float(np.max(np.abs(ll - ll_g))),
                       max_abs_pred=float(np.max(np.abs(pred - X @ b["A"].T))))
        print(f"  {nm:14s} n=4000  |dloglik|max={out[nm]['max_abs_loglik']:.2e}  "
              f"|dpred|max={out[nm]['max_abs_pred']:.2e}")
    RES["s2_state_space_alt"] = out


# --------------------------------------------------------------------------- 3
def section3():
    header("3. Sec. 7.1 identity: exact symbolic instance (sympy, rationals)")
    import sympy as sp
    R = sp.Rational
    # 6-atom non-Gaussian law for (x in R^2, y in R^2); rational probabilities and values
    p = [R(1, 12), R(1, 6), R(1, 4), R(1, 8), R(5, 24), R(1, 6)]
    xs = [(R(0), R(1)), (R(2), R(-1)), (R(1), R(3)), (R(-2), R(0)), (R(3), R(2)), (R(1, 2), R(-3))]
    ys = [(R(1), R(4)), (R(-1), R(0)), (R(5), R(-2)), (R(0), R(1)), (R(7, 2), R(1)), (R(-3), R(2))]
    assert sum(p) == 1
    P = sp.Matrix
    x = [P(v) for v in xs]
    y = [P(v) for v in ys]
    mx = sum((pi * xi for pi, xi in zip(p, x)), sp.zeros(2, 1))
    my = sum((pi * yi for pi, yi in zip(p, y)), sp.zeros(2, 1))
    Cxx = sum((pi * (xi - mx) * (xi - mx).T for pi, xi in zip(p, x)), sp.zeros(2, 2))
    Byx = sum((pi * (yi - my) * (xi - mx).T for pi, xi, yi in zip(p, x, y)), sp.zeros(2, 2))
    Dyy = sum((pi * (yi - my) * (yi - my).T for pi, yi in zip(p, y)), sp.zeros(2, 2))
    A = Byx * Cxx.inv()
    M = 2
    Rlin = (Dyy - Byx * Cxx.inv() * Byx.T).trace() / M
    a11, a12, a21, a22, b1, b2 = sp.symbols("a11 a12 a21 a22 b1 b2", real=True)
    Ah = P([[a11, a12], [a21, a22]])
    bh = P([b1, b2])
    exact = sum((pi * ((yi - Ah * xi - bh).T * (yi - Ah * xi - bh))[0, 0] for pi, xi, yi in zip(p, x, y))) / M
    d = bh + Ah * mx - my
    formula = Rlin + ((d.T * d)[0, 0] + ((Ah - A) * Cxx * (Ah - A).T).trace()) / M
    diff = sp.expand(exact - formula)
    print(f"  atoms=6, dim x=2, dim y=2, symbolic predictor (6 free symbols)")
    print(f"  R_lin = {Rlin}  (exact rational)")
    print(f"  expand(E||y - Ahat x - bhat||^2/M - identity RHS) = {diff}")
    RES["s3_symbolic_identity"] = dict(R_lin=str(Rlin), difference=str(diff))


# --------------------------------------------------------------------------- 4
def section4():
    header("4. Parameter counting and softmax shift redundancy (saved gate)")
    bank = proto.pattern_bank(L, H)
    pi = np.full(7, 1 / 7)
    s_train, _, _ = np.random.SeedSequence(20261204).spawn(3)
    train, labels = proto.sample(bank, pi, 24000, np.random.default_rng(s_train))
    feats, _ = proto.quadratic_features(train[:, :L])
    rank = int(np.linalg.matrix_rank(feats))
    saved = np.load(REPO / "original" / "artifacts" / "trained_model.npz")
    Wg = saved["gate"]
    # rows 1.. are L2-penalised; at a stationary point of the penalised CE their
    # class-sums vanish (sum_k gradient_k = 0 identically), so the saved gate should
    # nearly satisfy W[1:] @ 1 = 0 -> one representative of the 918-dim class.
    scale = feats.std(axis=0)
    scale[scale < 1e-8] = 1.0
    Ws = Wg * scale[:, None]  # back to the optimiser's standardised parametrisation
    rel = float(np.max(np.abs(Ws[1:].sum(1))) / np.max(np.abs(Ws[1:])))
    out = dict(feature_matrix_rank=rank, n_features=feats.shape[1],
               gate_identifiable=feats.shape[1] * 6, expert_params=7 * 17 * 8,
               total_identifiable=feats.shape[1] * 6 + 7 * 17 * 8,
               qda_generative_params=7 * (136 + 16) + 6,
               qda_redundancy=7 * (136 + 16) + 6 - feats.shape[1] * 6,
               saved_gate_rel_class_sum_penalised_rows=rel)
    for k, v in out.items():
        print(f"  {k:42s} {v}")
    RES["s4_counts"] = out


# --------------------------------------------------------------------------- 5
def kernelsynth_bank(LENGTH=1024):
    from sklearn.gaussian_process.kernels import (ConstantKernel, DotProduct, ExpSineSquared,
                                                  RationalQuadratic, RBF, WhiteKernel)
    per = [24, 48, 96, 24 * 7, 48 * 7, 96 * 7, 7, 14, 30, 60, 365, 365 * 2, 4, 26, 52, 4, 6, 12,
           4, 4 * 10, 10]
    bank = [ExpSineSquared(periodicity=p / LENGTH) for p in per]
    bank += [DotProduct(sigma_0=0.0), DotProduct(sigma_0=1.0), DotProduct(sigma_0=10.0),
             RBF(length_scale=0.1), RBF(length_scale=1.0), RBF(length_scale=10.0),
             RationalQuadratic(alpha=0.1), RationalQuadratic(alpha=1.0), RationalQuadratic(alpha=10.0),
             WhiteKernel(noise_level=0.1), WhiteKernel(noise_level=1.0), ConstantKernel()]
    return bank


def num_rank(K, rtol=1e-10):
    ev = np.linalg.eigvalsh((K + K.T) / 2)
    return int(np.sum(ev > rtol * ev.max())), float(ev.min() / ev.max())


def section5():
    header("5. KernelSynth bank: duplicates and numerical rank (C_k > 0 ?)")
    bank = kernelsynth_bank()
    X = np.linspace(0, 1, 1024)[:, None]
    grams = [k(X) for k in bank]
    distinct = []
    for g in grams:
        if not any(np.array_equal(g, h) for h in distinct):
            distinct.append(g)
    print(f"  bank entries = {len(bank)}, distinct Gram matrices on the 1024-grid = {len(distinct)}")
    J = 5
    ub_all = sum(len(bank) ** j * 2 ** (j - 1) for j in range(1, J + 1))
    ub_dist = sum(len(distinct) ** j * 2 ** (j - 1) for j in range(1, J + 1))
    print(f"  ordered programs: B=33 -> {ub_all:,d};  distinct base kernels B=31 -> {ub_dist:,d}")
    singular_full = 0
    rows = []
    for k, g in zip(bank, grams):
        r, cond = num_rank(g)
        rows.append((repr(k), r, cond))
        singular_full += r < 1024
    for name, r, cond in rows:
        print(f"    {name:48s} rank(1024-grid, rtol 1e-10) = {r:5d}   lam_min/lam_max = {cond: .1e}")
    print(f"  base kernels with numerically singular 1024x1024 covariance: {singular_full}/{len(bank)}")
    # random KernelSynth programs (Algorithm 2), 64-point context window and full grid
    import functools
    rng = np.random.default_rng(SEED + 5)
    Xw = X[:64]
    n_prog = 400
    sing64 = sing1024 = 0
    for _ in range(n_prog):
        j = int(rng.integers(1, J + 1))
        ks = [bank[i] for i in rng.integers(0, len(bank), j)]
        ops = rng.integers(0, 2, j - 1)
        it = iter(ops)
        kern = functools.reduce(lambda a, b: (a + b) if next(it) == 0 else (a * b), ks)
        r64, _ = num_rank(kern(Xw))
        sing64 += r64 < 64
        r1024, _ = num_rank(kern(X))
        sing1024 += r1024 < 1024
    p64, p1024 = sing64 / n_prog, sing1024 / n_prog
    se = lambda p: np.sqrt(p * (1 - p) / n_prog)
    print(f"  random programs (n={n_prog}): fraction with numerically singular covariance: "
          f"64-point window {p64:.3f} +- {se(p64):.3f};  1024-grid {p1024:.3f} +- {se(p1024):.3f}")
    RES["s5_kernelsynth"] = dict(bank_entries=len(bank), distinct=len(distinct),
                                 ordered_programs_B33=ub_all, ordered_programs_B31=ub_dist,
                                 singular_base_kernels_1024=int(singular_full),
                                 base_kernel_ranks={n: r for n, r, _ in rows},
                                 random_programs=n_prog, frac_singular_64=p64,
                                 frac_singular_1024=p1024)


# --------------------------------------------------------------------------- 6
def section6():
    header("6. Appendix A: exact Bhattacharyya coefficient and spectral rate")
    out = {}
    for r in (0.3, 0.6, 0.9):
        q = 1 - r * r
        rows = []
        for n in (1, 2, 5, 10, 20):
            idx = np.arange(n + 1)
            lag = np.abs(np.subtract.outer(idx, idx))
            Sp = r ** lag
            Sm = (-r) ** lag
            Sbar = (Sp + Sm) / 2
            lbc = 0.25 * np.linalg.slogdet(Sp)[1] + 0.25 * np.linalg.slogdet(Sm)[1] \
                - 0.5 * np.linalg.slogdet(Sbar)[1]
            An = np.sqrt(q) * (1 + r * r) ** (-(n - 1) / 2)
            # normalised geometric-mean density: precision (P+ + P-)/2
            Pg = (np.linalg.inv(Sp) + np.linalg.inv(Sm)) / 2
            end_var = np.linalg.inv(Pg)[n, n]
            rows.append((n, float(np.exp(lbc)), float(An), float(end_var)))
        f = lambda lam, s: q / (2 * np.pi * np.abs(1 - s * r * np.exp(-1j * lam)) ** 2)
        integrand = lambda lam: np.log(((f(lam, 1) + f(lam, -1)) / 2) / np.sqrt(f(lam, 1) * f(lam, -1)))
        rate = integrate.quad(integrand, -np.pi, np.pi, limit=200)[0] / (4 * np.pi)
        err = max(abs(bc - an) / an for _, bc, an, _ in rows)
        everr = max(abs(ev - q) for *_, ev in rows)
        print(f"  r={r}: max rel |BC_exact - A_n| over n in (1,2,5,10,20) = {err:.1e}; "
              f"max |endpoint var - q| = {everr:.1e}; spectral rate = {rate:.12f} vs "
              f"0.5*log(1+r^2) = {0.5 * np.log(1 + r * r):.12f}")
        out[str(r)] = dict(max_rel_BC_err=err, max_endpoint_var_err=everr, spectral_rate=rate,
                           half_log_1_plus_r2=0.5 * np.log(1 + r * r))
    RES["s6_bhattacharyya"] = out


def section7():
    header("7. Szego-Kolmogorov formula: dependence on the spectral normalisation (AR(1))")
    a, q = 0.7, 1.0
    # convention 1: gamma(h) = int_{-pi}^{pi} e^{ih lam} f1(lam) dlam
    f1 = lambda lam: q / (2 * np.pi * np.abs(1 - a * np.exp(-1j * lam)) ** 2)
    # convention 2: gamma(h) = (1/2pi) int e^{ih lam} f2(lam) dlam
    f2 = lambda lam: q / np.abs(1 - a * np.exp(-1j * lam)) ** 2
    var1 = integrate.quad(f1, -np.pi, np.pi)[0]
    var2 = integrate.quad(f2, -np.pi, np.pi)[0] / (2 * np.pi)
    s1 = np.exp(integrate.quad(lambda l: np.log(f1(l)), -np.pi, np.pi)[0] / (2 * np.pi))
    s2 = np.exp(integrate.quad(lambda l: np.log(f2(l)), -np.pi, np.pi)[0] / (2 * np.pi))
    print(f"  AR(1) a={a}, innovation variance q={q}; gamma(0) = {q / (1 - a * a):.6f}")
    print(f"  convention 1: gamma(0) check {var1:.6f}; exp(mean log f1) = {s1:.6f} "
          f"(= q/2pi); 2*pi*exp(mean log f1) = {2 * np.pi * s1:.6f} (= q)")
    print(f"  convention 2: gamma(0) check {var2:.6f}; exp(mean log f2) = {s2:.6f} (= q)")
    RES["s7_szego"] = dict(conv1_exp_meanlog=s1, conv1_times_2pi=2 * np.pi * s1, conv2_exp_meanlog=s2)


def main():
    t0 = time.time()
    section0()
    section1()
    section2()
    section3()
    section4()
    section5()
    section6()
    section7()
    RES["seconds"] = round(time.time() - t0, 1)
    (HERE / "adv_checks_results.json").write_text(json.dumps(RES, indent=2, default=str))
    print(f"\nwrote {HERE / 'adv_checks_results.json'}  ({RES['seconds']} s)")


if __name__ == "__main__":
    main()
