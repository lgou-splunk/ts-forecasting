"""Independent check of claim scaling-nonmarkov-taylor.

1. Taylor-N (Hartikainen-Sarkka) RBF approximation: kernel computed by NUMERICAL FOURIER INVERSION of the
   approximate spectral density S_N(w) = 1/P_N(w^2), P_N(u) = sum_{n<=N} (ell^2 u/2)^n / n!  (normalised
   to k(0)=1), using scipy QUADPACK QAWF; no spectral factorisation, expm or Lyapunov solve.  Compared
   with the implementer's ss_lib.taylor_rbf_ssm kernels (validates their state-space construction).
2. Matern-(p+1/2) kernels in closed form, length-scale chosen by minimising the 24-window Gaussian KL to
   the exact kernel (a property of the prior), including nu = 9/2, 11/2 (state dim 5, 6) which the
   implementer did not test, to compare at MATCHED state dimension.
3. Bank excess of the 7-mechanism Bayes forecaster at L=16 when RBF and local-periodic are BOTH replaced,
   on a fresh test set (N=100000, seed SeedSequence([4242, 16, 7])), my own dense mixture code;
   plus Taylor-6 at L = 64, 256 (fresh seeds) via dense algebra with the Fourier-inverted kernel.
"""
import os
import sys
import json
import time
from math import factorial
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank  # noqa: E402
HERE = os.path.dirname(os.path.abspath(__file__))
M = 8
RN = 0.1 + 1e-10


def taylor_kernel(N, ell, taus):
    """k_N(tau) = int_0^inf S(u) cos(u tau/ell) du / int_0^inf S(u) du, S(u) = 1/sum_{n<=N} (u^2/2)^n/n!
    (u = ell*omega).  Composite Gauss-Legendre on [0, U]; the neglected tail is < 1e-9 relative."""
    U = 4000.0 if N <= 2 else (400.0 if N <= 4 else 120.0)
    width = 0.02
    xg, wg = np.polynomial.legendre.leggauss(12)
    a = np.arange(0, U, width)
    u = (a[:, None] + 0.5 * width * (xg[None, :] + 1)).ravel()
    w = np.tile(0.5 * width * wg, len(a))
    c = np.array([0.5 ** n / factorial(n) for n in range(N + 1)])
    S = 1.0 / np.polyval(c[::-1], u * u)
    Sw = S * w
    k0 = Sw.sum()
    return np.array([1.0 if t == 0 else float(Sw @ np.cos(u * (t / ell))) / k0 for t in taus])


def matern_kernel(p, ell, tau):
    nu = p + 0.5
    z = np.sqrt(2 * nu) * np.abs(tau) / ell
    s = sum(factorial(p + i) / (factorial(i) * factorial(p - i)) * (2 * z) ** (p - i) for i in range(p + 1))
    return np.exp(-z) * factorial(p) / factorial(2 * p) * s


def toep(k, T):
    lag = np.abs(np.subtract.outer(np.arange(T), np.arange(T)))
    return k[lag] + RN * np.eye(T)


def kl(C0, C1):
    n = C0.shape[0]
    L1 = np.linalg.cholesky(C1)
    Z = np.linalg.solve(L1, np.linalg.cholesky(C0))
    return 0.5 * (np.sum(Z ** 2) - n + 2 * np.log(np.diag(L1)).sum() - 2 * np.log(np.diag(np.linalg.cholesky(C0))).sum())


def entry(cov, L):
    C, B = cov[:L, :L], cov[L:, :L]
    Lc = np.linalg.cholesky(C)
    A = np.linalg.solve(C, B.T).T
    return dict(cov=cov, Lc=Lc, A=A, logdet=2 * np.log(np.diag(Lc)).sum())


def bayes_mean(X, entries):
    L = X.shape[1]
    lg = []
    ex = []
    for e in entries:
        z = np.linalg.solve(e["Lc"], X.T)
        lg.append(-0.5 * (e["logdet"] + np.sum(z * z, 0)))
        ex.append(X @ e["A"].T)
    lg = np.stack(lg, 1)
    w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
    return np.einsum("nk,nkh->nh", w, np.stack(ex, 1))


def sample(entries, n, rng, L):
    ids = rng.integers(0, len(entries), n)
    T = L + M
    out = np.empty((n, T))
    for k, e in enumerate(entries):
        r = np.flatnonzero(ids == k)
        out[r] = rng.standard_normal((len(r), T)) @ np.linalg.cholesky(e["cov"]).T
    return out


def main():
    t0 = time.time()
    res = {}
    T16 = 24
    tau = np.arange(T16, dtype=float)
    # ---- 1. Taylor kernels by Fourier inversion vs implementer's SSM kernels
    sys.path.insert(0, os.path.dirname(HERE))
    import ss_lib as ss   # implementer's code, used ONLY as the object under test
    kcheck = {}
    tay = {}
    for N in (2, 4, 6, 8):
        for ell in (3.0, 12.0):
            kf = taylor_kernel(N, ell, tau)
            tay[(N, ell)] = kf
            m, _ = ss.taylor_rbf_ssm(N, ell)
            kss = ss.ssm_kernel(m, T16)
            kcheck[f"N{N}_ell{ell:g}"] = dict(max_abs_diff_vs_ssm=float(np.abs(kf - kss).max()),
                                             max_abs_err_vs_rbf=float(np.abs(kf - np.exp(-tau ** 2 / (2 * ell ** 2))).max()))
    res["taylor_fourier_vs_ssm"] = kcheck
    print("taylor kernel check:", json.dumps(kcheck), flush=True)
    # ---- 2/3. bank excess at L=16
    L = 16
    bank = pattern_bank(L, M)
    names = [b["name"] for b in bank]
    k_rbf = np.exp(-tau ** 2 / 18.0)
    cosw = np.cos(2 * np.pi * tau / 8)
    k_lp = cosw * np.exp(-tau ** 2 / 288.0)
    exact = [entry(b["covariance"], L) for b in bank]
    rng = np.random.default_rng(np.random.SeedSequence([4242, 16, 7]))
    Ntest = 100000
    traj = sample(exact, Ntest, rng, L)
    X, Y = traj[:, :L], traj[:, L:]
    m_ex = bayes_mean(X, exact)
    loss_ex = np.mean((Y - m_ex) ** 2, 1)

    def excess_with(kr, kl_):
        ents = list(exact)
        ents[names.index("RBF")] = entry(toep(kr, T16), L)
        ents[names.index("local_periodic")] = entry(toep(kl_, T16), L)
        m = bayes_mean(X, ents)
        ex = np.sum((m - m_ex) ** 2, 1) / M
        dl = np.mean((Y - m) ** 2, 1) - loss_ex
        return dict(excess=float(ex.mean()), excess_se=float(ex.std(ddof=1) / np.sqrt(Ntest)),
                    paired_mse=float(dl.mean()), paired_mse_se=float(dl.std(ddof=1) / np.sqrt(Ntest)))
    rows = {}
    for N in (2, 4, 6, 8):
        r = excess_with(tay[(N, 3.0)], cosw * tay[(N, 12.0)])
        r["state_dims"] = [N, 2 * N]
        rows[f"taylor{N}"] = r
        print(f"taylor N={N}: excess {r['excess']:.3e} +- {r['excess_se']:.1e}", flush=True)
    Ct_r, Ct_l = toep(k_rbf, T16), toep(k_lp, T16)
    for p in range(0, 6):
        fits = {}
        for tgt, Ct, base in (("RBF", Ct_r, 3.0), ("LP", Ct_l, 12.0)):
            def obj(le):
                k = matern_kernel(p, np.exp(le), tau)
                if tgt == "LP":
                    k = k * cosw
                return kl(Ct, toep(k, T16))
            grid = np.log(base) + np.linspace(-2.5, 2.5, 101)
            vals = [obj(g) for g in grid]
            g0 = grid[int(np.argmin(vals))]
            o = minimize_scalar(obj, bounds=(g0 - 0.06, g0 + 0.06), method="bounded", options=dict(xatol=1e-7))
            fits[tgt] = (float(np.exp(o.x)), float(o.fun))
        kr = matern_kernel(p, fits["RBF"][0], tau)
        kl_ = cosw * matern_kernel(p, fits["LP"][0], tau)
        r = excess_with(kr, kl_)
        r.update(state_dims=[p + 1, 2 * (p + 1)], ell_fit=dict(RBF=fits["RBF"][0], LP=fits["LP"][0]),
                 KL24=dict(RBF=fits["RBF"][1], LP=fits["LP"][1]))
        rows[f"matern{2*p+1}/2_klfit"] = r
        rn = excess_with(matern_kernel(p, 3.0, tau), cosw * matern_kernel(p, 12.0, tau))
        rows[f"matern{2*p+1}/2_naive"] = dict(rn, state_dims=[p + 1, 2 * (p + 1)])
        print(f"matern nu={2*p+1}/2 d={p+1}: KL-fit ell {fits['RBF'][0]:.3f}/{fits['LP'][0]:.3f} "
              f"KL24 {fits['RBF'][1]:.2e}/{fits['LP'][1]:.2e} excess {r['excess']:.3e} +- {r['excess_se']:.1e}; "
              f"naive {rn['excess']:.3e}", flush=True)
    keep = [i for i, nm in enumerate(names) if nm not in ("RBF", "local_periodic")]
    m_drop = bayes_mean(X, [exact[i] for i in keep])
    ex = np.sum((m_drop - m_ex) ** 2, 1) / M
    rows["drop_both"] = dict(excess=float(ex.mean()), excess_se=float(ex.std(ddof=1) / np.sqrt(Ntest)))
    R_ex = float(loss_ex.mean())
    res["L16"] = dict(N=Ntest, R_Bayes_mse=R_ex, R_Bayes_mse_se=float(loss_ex.std(ddof=1) / np.sqrt(Ntest)), rows=rows)
    print(f"drop both: {ex.mean():.3e}  R_Bayes(mse) {R_ex:.4f}", flush=True)
    # ---- long context, Taylor-6 via dense algebra with the Fourier-inverted kernel
    lc = {}
    for Lr, n in ((64, 4000), (256, 2000)):
        T = Lr + M
        taus = np.arange(T, dtype=float)
        k6r = taylor_kernel(6, 3.0, taus)
        k6l = np.cos(2 * np.pi * taus / 8) * taylor_kernel(6, 12.0, taus)
        b = pattern_bank(Lr, M)
        nm = [x["name"] for x in b]
        ex_ents = [entry(x["covariance"], Lr) for x in b]
        ap = list(ex_ents)
        ap[nm.index("RBF")] = entry(toep(k6r, T), Lr)
        ap[nm.index("local_periodic")] = entry(toep(k6l, T), Lr)
        rng = np.random.default_rng(np.random.SeedSequence([4242, Lr, 77]))
        tr = sample(ex_ents, n, rng, Lr)
        Xl = tr[:, :Lr]
        me = bayes_mean(Xl, ex_ents)
        ma = bayes_mean(Xl, ap)
        e = np.sum((ma - me) ** 2, 1) / M
        Rl = float(np.mean((tr[:, Lr:] - me) ** 2))
        lc[f"L{Lr}"] = dict(n=n, excess=float(e.mean()), excess_se=float(e.std(ddof=1) / np.sqrt(n)),
                            R_Bayes_mse=Rl, rel=float(e.mean() / Rl))
        print(f"long ctx L={Lr}: taylor6 excess {e.mean():.3e} +- {e.std(ddof=1)/np.sqrt(n):.1e} "
              f"({100*e.mean()/Rl:.4f}% of R_mse={Rl:.4f})", flush=True)
    res["long_context_taylor6"] = lc
    res["elapsed_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "v_nonmarkov.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
