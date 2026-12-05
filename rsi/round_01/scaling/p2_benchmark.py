"""Part 2 (R07) check 2: cost of the dense quadratic gate vs the Kalman bank, L in {16,...,4096}.

Forecasters (same prior, same batch of histories):
  dense-xPx   : precompute P_k = C_k^{-1}, A_k, log|C_k| (O(K L^3)); per forecast K quadratic forms
                x'P_k x and K expert maps A_k x  -> O(K L^2) time, O(K L^2) parameter memory.
  dense-quadfeat : the prototype student's literal form, features [1, x, x_i x_j (i<=j)] times a
                (1+L+L(L+1)/2) x K gate matrix (only for L <= 1024; memory reported analytically above).
  kalman      : per mechanism, precomputed input-independent gains (O(K L d^3) once, O(K L d) memory);
                per forecast a linear recursion O(K L d^2) + softmax over accumulated log-likelihoods.
Mechanism sets: "ss5" = the five Markov prototype mechanisms (exact; Kalman == dense, checked here);
"proto7" = the 7 prototype mechanisms, dense with exact kernels, Kalman with RBF and local-periodic
replaced by Taylor (Hartikainen-Sarkka) state-space approximations of order 6 (d = 6 and 12).
Timing: wall clock, single-threaded BLAS, best of `reps`, on a shared machine (load reported).
Memory: tracemalloc peak of numpy allocations during the forecast call (batch working memory) and
the bytes of stored parameters/precomputations.
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
import tracemalloc
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample  # noqa: E402
import ss_lib as ss  # noqa: E402

M = 8
TAYLOR_N = int(os.environ.get("TAYLOR_N", "6"))


NAMES = ["white", "AR_positive_OU", "AR_negative", "periodic", "local_periodic", "RBF", "linear_trend"]


def proto_cov(name, L, noise=0.1):
    """Same kernels as closed_form_pipeline.pattern_bank (verified there at small L), built one at a time."""
    t = np.arange(-L + 1, M + 1, dtype=float)
    lag = t[:, None] - t[None, :]
    if name == "white":
        lat = np.eye(len(t))
    elif name == "AR_positive_OU":
        lat = 0.85 ** np.abs(lag)
    elif name == "AR_negative":
        lat = (-0.85) ** np.abs(lag).astype(int)
    elif name == "periodic":
        lat = np.cos(2 * np.pi * lag / 8)
    elif name == "local_periodic":
        lat = np.cos(2 * np.pi * lag / 8) * np.exp(-lag ** 2 / (2 * 12.0 ** 2))
    elif name == "RBF":
        lat = np.exp(-lag ** 2 / (2 * 3.0 ** 2))
    else:
        ts = t / max(L - 1, 1)
        lat = 0.6 + 0.4 * np.outer(ts, ts)
    return lat + (noise + 1e-10) * np.eye(len(t))


def sample_histories(L, n, rng):
    """n histories from the 7-mechanism prior (pi = 1/7), one mechanism covariance in memory at a time."""
    ids = rng.choice(7, size=n)
    X = np.empty((n, L))
    for k, nm in enumerate(NAMES):
        rows = np.flatnonzero(ids == k)
        if len(rows) == 0:
            continue
        ch = np.linalg.cholesky(proto_cov(nm, L))
        X[rows] = (rng.standard_normal((len(rows), L + M)) @ ch.T)[:, :L]
        del ch
    return X


class DenseBank:
    def __init__(self, names, L):
        self.L = L
        K = len(names)
        self.P = np.empty((K, L, L))
        self.A = np.empty((K, M, L))
        self.logdet = np.empty(K)
        self.V = np.empty((K, M))
        for k, nm in enumerate(names):
            C = proto_cov(nm, L)
            Cxx = C[:L, :L]
            Cyx = C[L:, :L]
            cf = cho_factor(Cxx, lower=True)
            self.P[k] = cho_solve(cf, np.eye(L))
            self.logdet[k] = 2 * np.log(np.diag(cf[0])).sum()
            self.A[k] = cho_solve(cf, Cyx.T).T
            self.V[k] = np.diag(C[L:, L:] - self.A[k] @ Cyx.T)
            if os.environ.get("DENSE_FLUSH", "0") == "1":
                # flush subnormal entries (|v| < 2.2e-308) to zero: identical results, avoids the
                # ~45x subnormal-arithmetic slowdown observed for the RBF precision matrix at L = 4096
                tiny = np.finfo(float).tiny
                self.P[k][np.abs(self.P[k]) < tiny] = 0.0
                self.A[k][np.abs(self.A[k]) < tiny] = 0.0
            del C, cf
        self.log_pi = np.full(K, -np.log(K))

    def nbytes(self):
        return self.P.nbytes + self.A.nbytes + self.logdet.nbytes + self.V.nbytes

    def predict(self, X):
        n, L = X.shape
        K = self.P.shape[0]
        logits = np.empty((n, K))
        experts = np.empty((n, K, M))
        for k in range(K):
            logits[:, k] = self.log_pi[k] - 0.5 * self.logdet[k] - 0.5 * np.einsum("ij,ij->i", X @ self.P[k], X)
            experts[:, k] = X @ self.A[k].T
        w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        return np.einsum("nk,nkh->nh", w, experts)


class QuadFeatBank:
    """Literal quadratic-feature gate: W (1+L+L(L+1)/2, K) from the exact precisions."""

    def __init__(self, dense: DenseBank):
        L = dense.L
        K = dense.P.shape[0]
        self.iu = np.triu_indices(L)
        nf = 1 + L + len(self.iu[0])
        self.W = np.zeros((nf, K))
        for k in range(K):
            P = dense.P[k]
            self.W[0, k] = dense.log_pi[k] - 0.5 * dense.logdet[k]
            self.W[1 + L:, k] = np.where(self.iu[0] == self.iu[1], -0.5 * P[self.iu], -P[self.iu])
        self.Aaug = np.concatenate([np.zeros((K, 1, M)), np.transpose(dense.A, (0, 2, 1))], axis=1)  # (K,1+L,M)

    def nbytes(self):
        return self.W.nbytes + self.Aaug.nbytes

    def predict(self, X):
        n, L = X.shape
        feats = np.concatenate([np.ones((n, 1)), X, X[:, self.iu[0]] * X[:, self.iu[1]]], axis=1)
        logits = feats @ self.W
        w = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        aug = np.concatenate([np.ones((n, 1)), X], axis=1)
        experts = np.einsum("ni,kih->nkh", aug, self.Aaug)
        return np.einsum("nk,nkh->nh", w, experts)


def kb_nbytes(kb):
    tot = 0
    for g in kb.gpack.values():
        for key in ("F", "H", "gains", "invS", "sumlogS", "Gh", "V"):
            tot += g[key].nbytes
    return tot


def timeit(fn, reps):
    best = np.inf
    out = None
    for _ in range(reps):
        t = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t)
    return best, out


def peak_mem(fn):
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def main():
    Ls = [int(v) for v in os.environ.get("BENCH_L", "16,64,256,1024,4096").split(",")]
    n = int(os.environ.get("BENCH_N", "256"))
    rows = []
    # verify the one-at-a-time covariance builder against the prototype at small L
    for Lc in (16, 64):
        bank = pattern_bank(Lc, M)
        err = max(np.max(np.abs(proto_cov(b["name"], Lc) - b["covariance"])) for b in bank)
        assert err == 0.0, err
        assert [b["name"] for b in bank] == NAMES
    for L in Ls:
        t0 = time.time()
        names = NAMES
        rng = np.random.default_rng(np.random.SeedSequence([20261205, 99, L]))
        X = sample_histories(L, n, rng)
        reps = 3 if L <= 1024 else 2
        for mset in ("ss5", "proto7"):
            ssms = ss.prototype_ssms(L)
            if mset == "ss5":
                dnames = [m.name for m in ssms]
                kssms = ssms
            else:
                dnames = list(names)
                rbf, _ = ss.taylor_rbf_ssm(TAYLOR_N, 3.0)
                env, _ = ss.taylor_rbf_ssm(TAYLOR_N, 12.0)
                lp = ss.quasi_periodic_ssm(env, name="local_periodic")
                rbf.name = "RBF"
                bymap = {m.name: m for m in ssms}
                bymap["RBF"] = rbf
                bymap["local_periodic"] = lp
                kssms = [bymap[nm] for nm in names]
            K = len(dnames)
            # ---- dense ----
            tp = time.perf_counter()
            db = DenseBank(dnames, L)
            t_pre_dense = time.perf_counter() - tp
            t_dense, m_dense = timeit(lambda: db.predict(X), reps)
            mem_dense = peak_mem(lambda: db.predict(X))
            # ---- literal quadratic features ----
            if L <= 1024:
                qb = QuadFeatBank(db)
                nq = n if L <= 256 else 16
                t_q, m_q = timeit(lambda: qb.predict(X[:nq]), reps)
                mem_q = peak_mem(lambda: qb.predict(X[:nq]))
                q_row = dict(time_per_forecast_s=t_q / nq, batch=nq, working_mem_per_forecast_B=mem_q / nq,
                             param_bytes=qb.nbytes(),
                             max_abs_vs_dense=float(np.max(np.abs(m_q - m_dense[:nq]))))
                del qb
            else:
                nf = 1 + L + L * (L + 1) // 2
                q_row = dict(time_per_forecast_s=None, param_bytes_analytic=nf * K * 8 + K * (L + 1) * M * 8,
                             feature_bytes_per_forecast_analytic=nf * 8)
            # ---- Kalman bank ----
            tp = time.perf_counter()
            kb = ss.KalmanBank(kssms, L, M)
            t_pre_kal = time.perf_counter() - tp
            t_kal, (m_kal, *_rest) = timeit(lambda: kb.predict(X), reps)
            mem_kal = peak_mem(lambda: kb.predict(X))
            ds = [m.d for m in kssms]
            row = dict(L=L, mechanisms=mset, K=K, state_dims=ds, batch=n,
                       dense=dict(precompute_s=t_pre_dense, time_per_forecast_s=t_dense / n,
                                  working_mem_per_forecast_B=mem_dense / n, param_bytes=db.nbytes(),
                                  flops_per_forecast=2 * K * L * L + 2 * K * L * M),
                       quadfeat=q_row,
                       kalman=dict(precompute_s=t_pre_kal, time_per_forecast_s=t_kal / n,
                                   working_mem_per_forecast_B=mem_kal / n, param_bytes=kb_nbytes(kb),
                                   flops_per_forecast=int(sum(L * (2 * d * d + 6 * d + 4) + 2 * M * d for d in ds))),
                       max_abs_kalman_vs_dense=float(np.max(np.abs(m_kal - m_dense))),
                       load_avg=os.getloadavg()[0])
            rows.append(row)
            print(f"L={L:5d} {mset:6s} dense {t_dense/n*1e6:9.1f} us/fc ({db.nbytes()/1e6:8.2f} MB params, "
                  f"pre {t_pre_dense:6.2f}s) | quadfeat {('%.1f' % (q_row['time_per_forecast_s']*1e6)) if q_row['time_per_forecast_s'] else 'n/a':>8} us | "
                  f"kalman {t_kal/n*1e6:8.1f} us/fc ({kb_nbytes(kb)/1e6:6.3f} MB, pre {t_pre_kal:5.2f}s) | "
                  f"max|dm| {row['max_abs_kalman_vs_dense']:.2e} | load {row['load_avg']:.1f}", flush=True)
            del db, kb
        print(f"  L={L} done in {time.time()-t0:.1f}s", flush=True)
    tag = os.environ.get("BENCH_TAG", "")
    with open(os.path.join(HERE, "results", f"p2_benchmark{tag}.json"), "w") as fh:
        json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
