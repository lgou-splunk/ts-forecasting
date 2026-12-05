"""Method (f) (addition requested by the document's own R03 wording "预测损失/NLL"): train on the CONDITIONAL
negative log-likelihood of y given x, without IDs -- a mixture-density forecaster

    p(y | x) = sum_k q_k(x) N(y; h_k(x), S_k),   q = softmax(quadratic-feature gate),  h_k affine,
    NLL = -(1/n) sum_i log p(y_i | x_i) + lam/2 ||W_std[1:]||^2,

trained by L-BFGS with analytic gradients (checked by finite differences).  The point forecast is the
conditional mean g(x) = sum_k q_k(x) h_k(x).  S_k = L_k L_k' with L_k lower-triangular, log-diagonal.

Modes
  gate   : experts h_k and S_k fixed at the TRUTH (privileged), only the gate is trained on the NLL ->
           directly comparable with the CE gate (IDs) and the MSE gate (method d) with the same experts
  full   : all parameters trained (ID-free mixture-density network); inits: gmm (method c's GMR solution with
           its conditional covariances) and rand0..rand1; 1000 L-BFGS iterations; selection by training NLL

usage: python run_f_nll.py N_TRAIN MODE SEED [SEED ...]
"""
import sys
from common import *  # noqa: F401,F403

LAM = 1e-8
TRI = np.tril_indices(M)
DIAG = np.where(TRI[0] == TRI[1])[0]


def nll_objective(Fs, D, Y, K, lam=LAM, fixed=None):
    """fixed = (E, Lchol) to train the gate only."""
    n, Fd = Fs.shape
    Dd = D.shape[1]
    nW, nE, nL = Fd * K, K * Dd * M, K * len(TRI[0])

    def unpack(theta):
        W = theta[:nW].reshape(Fd, K)
        if fixed is not None:
            return W, fixed[0], fixed[1]
        E = theta[nW:nW + nE].reshape(K, Dd, M)
        lv = theta[nW + nE:].reshape(K, len(TRI[0]))
        Lc = np.zeros((K, M, M))
        for k in range(K):
            v = lv[k].copy()
            v[DIAG] = np.exp(v[DIAG])
            Lc[k][TRI] = v
        return W, E, Lc

    def f(theta):
        W, E, Lc = unpack(theta)
        a = Fs @ W
        a = a - a.max(axis=1, keepdims=True)
        logq = a - np.log(np.exp(a).sum(axis=1, keepdims=True))
        H = (D @ E.transpose(1, 0, 2).reshape(Dd, K * M)).reshape(n, K, M)
        R = Y[:, None, :] - H                                        # residuals (n,K,M)
        U = np.empty_like(R)
        logdet = np.empty(K)
        for k in range(K):
            U[:, k] = np.linalg.solve(Lc[k], R[:, k].T).T            # u = L^{-1} e
            logdet[k] = np.log(np.diag(Lc[k])).sum()
        ll = logq - logdet[None] - 0.5 * (U ** 2).sum(-1) - 0.5 * M * np.log(2 * np.pi)
        lse = logsumexp(ll, axis=1)
        r = np.exp(ll - lse[:, None])                                # posterior of k given (x, y)
        J = float(-lse.mean() + 0.5 * lam * (W[1:] ** 2).sum())
        q = np.exp(logq)
        dW = Fs.T @ (q - r) / n
        dW[1:] += lam * W[1:]
        if fixed is not None:
            return J, dW.ravel()
        dE = np.empty((K, Dd, M))
        dL = np.empty((K, len(TRI[0])))
        for k in range(K):
            Sinv_e = np.linalg.solve(Lc[k].T, U[:, k].T).T          # S^{-1} e = L^{-T} u
            dE[k] = -(D * r[:, k:k + 1]).T @ Sinv_e / n
            G = np.linalg.solve(Lc[k].T, (r[:, k].sum() * np.eye(M) - (U[:, k] * r[:, k:k + 1]).T @ U[:, k])) / n
            g = G[TRI]
            g[DIAG] *= np.diag(Lc[k])                                # chain rule for log-diagonal
            dL[k] = g
        return J, np.concatenate((dW.ravel(), dE.ravel(), dL.ravel()))

    return f, unpack


def chol_params(S):
    Lc = np.linalg.cholesky(S)
    v = Lc[TRI].copy()
    v[DIAG] = np.log(v[DIAG])
    return v


def run(n, mode, seed, T):
    X, Y, ids = train_set(seed, n)
    F = gate_features(X)
    st = Standardizer(F)
    Fs = st.apply(F)
    D = expert_design(X)
    mb = bayes_prediction(X, BANK, PI)[0]
    K = KT
    out = {}
    rng = np.random.default_rng([seed, 9090])
    _, E_true = true_moe_params()
    L_true = np.stack([np.linalg.cholesky(b["S"]) for b in BANK])
    fixed = (E_true, L_true) if mode == "gate" else None
    # finite-difference check on a subsample
    fs, _ = nll_objective(Fs[:1500], D[:1500], Y[:1500], K, fixed=fixed)
    nth = Fs.shape[1] * K + (0 if fixed else K * D.shape[1] * M + K * len(TRI[0]))
    th = rng.normal(scale=0.1, size=nth)
    if not fixed:
        th[Fs.shape[1] * K + K * D.shape[1] * M:] = np.tile(chol_params(0.6 * np.eye(M)), K) + rng.normal(scale=0.05, size=K * len(TRI[0]))
    out["fd_check"] = dict(directional=fd_check(fs, th, rng), coordinate=fd_check_coords(fs, th, rng, n_coords=10))
    assert out["fd_check"]["directional"] < 1e-5, out["fd_check"]
    f, unpack = nll_objective(Fs, D, Y, K, fixed=fixed)
    inits = {}
    if mode == "gate":
        inits["zero"] = np.zeros(Fs.shape[1] * K)
        inits["truth"] = st.to_std(true_moe_params()[0]).ravel()
    else:
        p = np.load(os.path.join(PAR, f"c_gmm_K{K}_n{n}_s{seed}.npz"))
        Sc = []
        for k in range(K):
            C = p["covs"][k]
            Sc.append(C[L:, L:] - C[L:, :L] @ np.linalg.solve(C[:L, :L], C[:L, L:]))
        inits["gmm"] = np.concatenate((st.to_std(p["W"]).ravel(), p["E"].ravel(),
                                       np.concatenate([chol_params(S) for S in Sc])))
        ols = np.linalg.lstsq(D, Y, rcond=None)[0]
        Sres = np.cov((Y - D @ ols).T)
        for r_ in range(2):
            rg = np.random.default_rng([seed, r_, 5151])
            inits[f"rand{r_}"] = np.concatenate((rg.normal(scale=1 / np.sqrt(Fs.shape[1]), size=Fs.shape[1] * K),
                                                 (ols[None] + rg.normal(scale=0.1, size=(K, D.shape[1], M))).ravel(),
                                                 np.tile(chol_params(Sres), K)))
    V = val_set()
    for name, th0 in inits.items():
        thx, info = lbfgs(f, th0, maxiter=1000 if mode == "full" else 3000)
        W, E, Lc = unpack(thx)
        Wr = st.to_raw(W)
        g = moe_predict(T.X, Wr, E)
        ev = evaluate(g, T)
        gv = moe_predict(V.X, Wr, E)
        gtr = moe_predict(X, Wr, E)
        info.update(train_approx=float(np.mean((gtr - mb) ** 2)), val_mse=float(np.mean((V.Y - gv) ** 2)),
                    val_approx=float(np.mean((gv - V.m) ** 2)))
        out[name] = dict(test=ev, optimizer=info)
        np.savez_compressed(os.path.join(PAR, f"f_nll_{mode}_{name}_n{n}_s{seed}.npz"), W=Wr, E=E, Lchol=Lc)
        log(f"(f) {mode} init={name} n={n} s={seed}: NLL={info['fun']:.5f} test approx={ev['approx']:.5f} "
            f"excess={ev['excess']:.5f}+-{ev['excess_se']:.5f} train approx={info['train_approx']:.5f} nit={info['nit']} {info['seconds']}s")
    return out


if __name__ == "__main__":
    n, mode = int(sys.argv[1]), sys.argv[2]
    T = test_set()
    for s in [int(x) for x in sys.argv[3:]]:
        save_json(dict(method="f_nll", mode=mode, n_train=n, seed=s, results=run(n, mode, s, T)),
                  os.path.join(RES, f"f_nll_{mode}_n{n}_s{s}.json"))
