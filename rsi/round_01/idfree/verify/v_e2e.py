"""Verifier re-implementation of forecasting-loss training (claims 08, 09, 10, 13).

Own objective/gradient code, own gauge (component 0 = white is the softmax reference, fixed at 0), own
standardisation and own conversion of exact / EM parameters into gate coefficients.

MODES
  e2e_full  : prototype architecture (gate on [1,x,x_i x_j], affine experts), all parameters on MSE
  e2e_red   : reduced architecture (gate on [1,x_i x_j], linear experts without intercept), all on MSE
  gate_mse  : gate only on MSE, experts fixed at the TRUE A_k (privileged diagnostic)
  gate_nll  : gate only on the conditional NLL of p(y|x)=sum_k q_k N(h_k,S_k), true h_k and S_k fixed
INITS: truth | em (verifier's own EM solution for the same n/seed) | zero | rand<r>
usage: python v_e2e.py N SEED MODE INIT LAM MAXITER
"""
import sys
from scipy.optimize import minimize
from v_common import *  # noqa


def exact_gate_raw(weights, means, covs, linear=True):
    K = len(weights)
    P = 1 + (L if linear else 0) + len(QI[0])
    W = np.zeros((P, K))
    E = np.zeros((K, L + (1 if linear else 0), M))
    for k in range(K):
        c = covs[k]
        Sxx, Syx = c[:L, :L], c[L:, :L]
        Pk = np.linalg.inv(Sxx)
        Pk = 0.5 * (Pk + Pk.T)
        A = Syx @ Pk
        mx, my = means[k][:L], means[k][L:]
        W[0, k] = np.log(weights[k]) - 0.5 * np.linalg.slogdet(Sxx)[1] - 0.5 * mx @ Pk @ mx
        quad = np.where(QI[0] == QI[1], -0.5 * Pk[QI], -Pk[QI])
        if linear:
            W[1:1 + L, k] = Pk @ mx
            W[1 + L:, k] = quad
            E[k, 0] = my - A @ mx
            E[k, 1:] = A.T
        else:
            assert np.allclose(mx, 0) and np.allclose(my, 0)
            W[1:, k] = quad
            E[k] = A.T
    return W, E


class Model:
    def __init__(self, X, Y, linear, icp, lam, mode, K=K0):
        F = qfeat(X, linear)
        self.mu, self.sd = F.mean(0), F.std(0)
        self.mu[0], self.sd[0] = 0.0, 1.0
        self.Phi = (F - self.mu) / self.sd
        self.Dx = np.column_stack((np.ones(len(X)), X)) if icp else X
        self.Y, self.K, self.lam, self.mode = Y, K, lam, mode
        self.linear, self.icp = linear, icp
        self.P, self.Dd = self.Phi.shape[1], self.Dx.shape[1]
        self.nW = self.P * (K - 1)
        if mode in ("gate_mse", "gate_nll"):
            self.E_fixed = np.stack([np.vstack((np.zeros((1, M)), p["A"].T)) for p in PARTS])
            self.H_fixed = np.einsum("nd,kdm->nkm", self.Dx, self.E_fixed)
            Sk = np.stack([p["S"] for p in PARTS])
            self.Sinv = np.linalg.inv(Sk)
            self.logdetS = np.linalg.slogdet(Sk)[1]

    def std_from_raw(self, Wr):
        Ws = Wr * self.sd[:, None]
        Ws[0] = Wr[0] + (self.mu[1:, None] * Wr[1:]).sum(0)
        return Ws

    def raw_from_std(self, Ws):
        Wr = Ws / self.sd[:, None]
        Wr[0] = Ws[0] - (self.mu[1:, None] * Ws[1:] / self.sd[1:, None]).sum(0)
        return Wr

    def pack(self, Wraw, E=None):
        Ws = self.std_from_raw(Wraw)
        Ws = Ws - Ws[:, :1]
        th = Ws[:, 1:].ravel()
        return th if E is None or self.mode.startswith("gate") else np.concatenate((th, E.ravel()))

    def unpack(self, th):
        W = np.zeros((self.P, self.K))
        W[:, 1:] = th[:self.nW].reshape(self.P, self.K - 1)
        E = self.E_fixed if self.mode.startswith("gate") else th[self.nW:].reshape(self.K, self.Dd, M)
        return W, E

    def f(self, th, idx=None):
        W, E = self.unpack(th)
        Phi = self.Phi if idx is None else self.Phi[idx]
        Dx = self.Dx if idx is None else self.Dx[idx]
        Y = self.Y if idx is None else self.Y[idx]
        n = len(Y)
        q = softmax(Phi @ W)
        if self.mode.startswith("gate"):
            H = self.H_fixed if idx is None else self.H_fixed[idx]
        else:
            H = np.einsum("nd,kdm->nkm", Dx, E)
        pen = 0.5 * self.lam * (W[1:] ** 2).sum()
        if self.mode == "gate_nll":
            e = Y[:, None, :] - H
            lr = np.log(np.clip(q, 1e-300, None)) - 0.5 * self.logdetS[None] - 0.5 * np.einsum("nka,kab,nkb->nk", e, self.Sinv, e)
            lse = logsumexp(lr, axis=1)
            r = np.exp(lr - lse[:, None])
            Jv = float(-lse.mean() + pen)
            dW = Phi.T @ (q - r) / n
        else:
            g = np.einsum("nk,nkm->nm", q, H)
            res = g - Y
            Jv = float((res ** 2).sum() / (n * M) + pen)
            G = 2.0 * res / (n * M)
            s = np.einsum("nkm,nm->nk", H, G)
            da = q * (s - (q * s).sum(1, keepdims=True))
            dW = Phi.T @ da
        dW[1:] += self.lam * W[1:]
        grad = dW[:, 1:].ravel()
        if not self.mode.startswith("gate"):
            dE = np.einsum("nd,nkm->kdm", Dx, q[:, :, None] * G[:, None, :])
            grad = np.concatenate((grad, dE.ravel()))
        return Jv, grad

    def predict(self, X, th):
        W, E = self.unpack(th)
        Wr = self.raw_from_std(W)
        out = []
        for s in range(0, len(X), 50_000):
            Xc = X[s:s + 50_000]
            q = softmax(qfeat(Xc, self.linear) @ Wr)
            Dx = np.column_stack((np.ones(len(Xc)), Xc)) if self.icp else Xc
            out.append(np.einsum("nk,nkm->nm", q, np.einsum("nd,kdm->nkm", Dx, E)))
        return np.concatenate(out)


def main():
    n, seed, mode, init, lam, maxiter = (int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4],
                                         float(sys.argv[5]), int(sys.argv[6]))
    linear = icp = mode != "e2e_red"
    T, V = test_set(), val_set()
    X, Y, ids = train_set(seed, n)
    mdl = Model(X, Y, linear, icp, lam, mode)
    rng = np.random.default_rng([seed, 4711])
    # finite-difference check (random point, subsample)
    th_r = rng.normal(scale=0.1, size=mdl.nW + (0 if mode.startswith("gate") else K0 * mdl.Dd * M))
    sub = np.arange(2000)
    J0, g0 = mdl.f(th_r, sub)
    fd = []
    for _ in range(4):
        dvec = rng.normal(size=th_r.shape)
        dvec /= np.linalg.norm(dvec)
        eps = 1e-6
        num = (mdl.f(th_r + eps * dvec, sub)[0] - mdl.f(th_r - eps * dvec, sub)[0]) / (2 * eps)
        fd.append(abs(num - g0 @ dvec) / max(1e-12, abs(num) + abs(g0 @ dvec)))
    fd = float(max(fd))
    assert fd < 1e-5, fd
    # init
    if init == "truth":
        Wr, E = exact_gate_raw(PI, np.zeros((K0, D)), COV, linear)
    elif init == "em":
        if linear:
            p = np.load(os.path.join(VPAR, f"em_free_n{n}_s{seed}.npz"))
            Wr, E = exact_gate_raw(p["w"], p["mu"], p["cov"], True)
        else:
            p = np.load(os.path.join(VPAR, f"em_zero_n{n}_s{seed}.npz"))
            Wr, E = exact_gate_raw(p["w"], np.zeros((K0, D)), p["cov"], False)
    elif init == "zero":
        Wr, E = np.zeros((mdl.P, K0)), None
    elif init.startswith("rand"):
        rr = np.random.default_rng([seed, int(init[4:]), 999])
        Ws = rr.normal(scale=1 / np.sqrt(mdl.P), size=(mdl.P, K0))
        Wr = mdl.raw_from_std(Ws)
        ols = np.linalg.lstsq(mdl.Dx, Y, rcond=None)[0]
        E = ols[None] + rr.normal(scale=0.1, size=(K0, mdl.Dd, M))
    th0 = mdl.pack(Wr, E)
    mb_train = bayes(X)[0]
    bayes_train = float(np.mean((Y - mb_train) ** 2))
    curve = []
    it = [0]

    def cb(xk):
        it[0] += 1
        if it[0] % 50 == 0:
            gv = mdl.predict(V.X, xk)
            curve.append(dict(it=it[0], J=mdl.f(xk)[0], val_approx=float(np.mean((gv - V.m) ** 2))))

    g_init = mdl.predict(T.X, th0)
    t0 = time.time()
    res = minimize(mdl.f, th0, jac=True, method="L-BFGS-B", callback=cb,
                   options=dict(maxiter=maxiter, maxfun=int(1.25 * maxiter) + 10, ftol=1e-13, gtol=1e-10, maxcor=20))
    g = mdl.predict(T.X, res.x)
    gtr = mdl.predict(X, res.x)
    gv = mdl.predict(V.X, res.x)
    out = dict(n=n, seed=seed, mode=mode, init=init, lam=lam, maxiter=maxiter, fd_rel_err=fd,
               n_params=int(len(th0)), nit=int(res.nit), message=str(res.message), seconds=round(time.time() - t0, 1),
               J_final=float(res.fun), init_test=evaluate(g_init, T), test=evaluate(g, T),
               val_approx=float(np.mean((gv - V.m) ** 2)),
               train_mse_minus_bayes_train_mse=float(np.mean((Y - gtr) ** 2)) - bayes_train,
               train_approx=float(np.mean((gtr - mb_train) ** 2)), curve=curve)
    log(f"{mode} init={init} lam={lam:g} n={n} s={seed}: test approx {out['init_test']['approx']:.5f} -> "
        f"{out['test']['approx']:.5f} (excess {out['test']['excess']:.5f}+-{out['test']['excess_se']:.5f}); "
        f"train excess {out['train_mse_minus_bayes_train_mse']:+.5f}, train approx {out['train_approx']:.5f}; "
        f"nit={res.nit} {out['seconds']}s fd={fd:.1e} {res.message[:30]}")
    save_json(out, f"e2e_{mode}_{init}_lam{lam:g}_n{n}_s{seed}.json")
    np.save(os.path.join(VPAR, f"e2e_{mode}_{init}_lam{lam:g}_n{n}_s{seed}_testpred.npy"), g.astype(np.float32))


if __name__ == "__main__":
    main()
