"""Independent checks of claim scaling-mmae-cost.

A. Subnormal pitfall: count subnormal entries of the RBF(3)+noise precision matrix at L=4096 (prototype
   kernel, jitter 1e-10) and time the quadratic-form GEMM X @ P with and without flushing them.
B. My own timing of a dense quadratic gate vs my own Kalman bank (precomputed gains) for the 5 Markov
   mechanisms at L in {256, 1024, 4096}; batch n=512, single thread; machine shared, so only the
   order of magnitude / crossover location is meaningful.
C. Analytic memory: parameters of the dense gate (K L^2 + K M L + ...) and of the quadratic-feature gate.
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
M = 8
RN = 0.1 + 1e-10
OM = 2 * np.pi / 8


def proto_cov(name, L):
    t = np.arange(-L + 1, M + 1, dtype=float)
    lag = t[:, None] - t[None, :]
    if name == "white":
        lat = np.eye(len(t))
    elif name == "ARp":
        lat = 0.85 ** np.abs(lag)
    elif name == "ARn":
        lat = (-0.85) ** np.abs(lag).astype(int)
    elif name == "periodic":
        lat = np.cos(2 * np.pi * lag / 8)
    elif name == "RBF":
        lat = np.exp(-lag ** 2 / 18.0)
    else:
        ts = t / (L - 1)
        lat = 0.6 + 0.4 * np.outer(ts, ts)
    return lat + RN * np.eye(len(t))


def best_time(fn, reps=3):
    b = np.inf
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        b = min(b, time.perf_counter() - t)
    return b


def partA():
    L = 4096
    C = proto_cov("RBF", L)[:L, :L]
    t0 = time.perf_counter()
    cf = cho_factor(C, lower=True)
    del C
    P = cho_solve(cf, np.eye(L))
    del cf
    tiny = np.finfo(float).tiny
    a = np.abs(P)
    nsub = int(np.sum((a > 0) & (a < tiny)))
    nzero = int(np.sum(a == 0))
    del a
    rng = np.random.default_rng(1)
    X = rng.standard_normal((64, L))
    t_raw = best_time(lambda: X @ P, 2)
    Pf = P.copy()
    Pf[np.abs(Pf) < tiny] = 0.0
    t_fl = best_time(lambda: X @ Pf, 3)
    q_raw = np.einsum("ij,ij->i", X @ P, X)
    q_fl = np.einsum("ij,ij->i", X @ Pf, X)
    res = dict(L=L, n_subnormal=nsub, n_exact_zero=nzero, total=L * L, gemm_64rows_raw_s=t_raw,
               gemm_64rows_flushed_s=t_fl, slowdown=t_raw / t_fl,
               max_rel_quadform_change=float(np.max(np.abs(q_raw - q_fl) / np.abs(q_raw))),
               build_s=time.perf_counter() - t0)
    print("A:", res, flush=True)
    return res


def kalman_pre(F, Q, H, P0, L):
    d = F.shape[0]
    P = P0.copy()
    gains = np.empty((L, d))
    invS = np.empty(L)
    sl = 0.0
    for t in range(L):
        S = H @ P @ H + RN
        k = P @ H / S
        gains[t], invS[t] = k, 1 / S
        sl += np.log(S)
        P = P - np.outer(k, k) * S
        P = F @ P @ F.T + Q
    return dict(F=F, H=H, gains=gains, invS=invS, sumlogS=sl)


def kalman_run(X, pre):
    n, L = X.shape
    F, H, g, iS = pre["F"], pre["H"], pre["gains"], pre["invS"]
    d = F.shape[0]
    m = np.zeros((n, d))
    q = np.zeros(n)
    FT = F.T
    for t in range(L):
        e = X[:, t] - m @ H
        q += e * e * iS[t]
        m = (m + e[:, None] * g[t]) @ FT
    ll = -0.5 * (q + pre["sumlogS"] + L * np.log(2 * np.pi))
    out = np.empty((n, M))
    for h in range(M):
        out[:, h] = m @ H
        m = m @ FT
    return ll, out


def partB():
    rows = []
    names = ["white", "ARp", "ARn", "periodic", "trend"]
    c, s = np.cos(OM), np.sin(OM)
    for L in (256, 1024, 4096):
        rng = np.random.default_rng(np.random.SeedSequence([6161, L]))
        n = 512
        X = rng.standard_normal((n, L))
        t0 = time.perf_counter()
        P = np.empty((5, L, L))
        A = np.empty((5, M, L))
        ld = np.empty(5)
        for k, nm in enumerate(names):
            C = proto_cov(nm, L)
            cf = cho_factor(C[:L, :L], lower=True)
            P[k] = cho_solve(cf, np.eye(L))
            A[k] = cho_solve(cf, C[L:, :L].T).T
            ld[k] = 2 * np.log(np.diag(cf[0])).sum()
            del C, cf
        t_pre_d = time.perf_counter() - t0

        def dense():
            lg = np.stack([-0.5 * (ld[k] + np.einsum("ij,ij->i", X @ P[k], X)) for k in range(5)], 1)
            w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
            return np.einsum("nk,nkh->nh", w, np.stack([X @ A[k].T for k in range(5)], 1))
        t0 = time.perf_counter()
        pres = [kalman_pre(np.zeros((1, 1)), np.ones((1, 1)), np.array([1.0]), np.ones((1, 1)), L),
                kalman_pre(np.array([[0.85]]), np.array([[1 - 0.85 ** 2]]), np.array([1.0]), np.ones((1, 1)), L),
                kalman_pre(np.array([[-0.85]]), np.array([[1 - 0.85 ** 2]]), np.array([1.0]), np.ones((1, 1)), L),
                kalman_pre(np.array([[c, s], [-s, c]]), np.zeros((2, 2)), np.array([1.0, 0.0]), np.eye(2), L),
                kalman_pre(np.array([[1.0, 1 / (L - 1)], [0.0, 1.0]]), np.zeros((2, 2)), np.array([1.0, 0.0]),
                           np.array([[1.0, -0.4], [-0.4, 0.4]]), L)]
        t_pre_k = time.perf_counter() - t0

        def kal():
            outs = [kalman_run(X, p) for p in pres]
            lg = np.stack([o[0] for o in outs], 1)
            w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
            return np.einsum("nk,nkh->nh", w, np.stack([o[1] for o in outs], 1))
        md, mk = dense(), kal()
        reps = 3 if L <= 1024 else 2
        td, tk = best_time(dense, reps), best_time(kal, reps)
        row = dict(L=L, n=n, dense_us_per_forecast=1e6 * td / n, kalman_us_per_forecast=1e6 * tk / n,
                   precompute_dense_s=t_pre_d, precompute_kalman_s=t_pre_k,
                   dense_param_MB=(P.nbytes + A.nbytes) / 1e6,
                   kalman_param_MB=sum(p["gains"].nbytes + p["invS"].nbytes for p in pres) / 1e6,
                   max_abs_diff=float(np.abs(md - mk).max()), load=os.getloadavg()[0])
        rows.append(row)
        print("B:", row, flush=True)
        del P, A
    return rows


def partC():
    out = {}
    for K in (5, 7):
        L = 4096
        nf = 1 + L + L * (L + 1) // 2
        out[f"K{K}"] = dict(dense_params_MB=K * (L * L + M * L + 1 + M) * 8 / 1e6,
                            quadfeat_weights_MB=(nf * K + K * (L + 1) * M) * 8 / 1e6,
                            quadfeat_feature_MB_per_forecast=nf * 8 / 1e6)
    print("C:", out, flush=True)
    return out


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ABC"
    res = {}
    if "C" in which:
        res["C"] = partC()
    if "A" in which:
        res["A"] = partA()
    if "B" in which:
        res["B"] = partB()
    json.dump(res, open(os.path.join(HERE, f"v_bench_{which}.json"), "w"), indent=1)
