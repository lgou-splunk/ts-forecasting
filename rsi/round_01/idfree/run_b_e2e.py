"""Method (b): end-to-end MSE training of the prototype architecture without IDs.

Quadratic-feature softmax gate (153 standardized features x K) and K affine experts (17 x 8), all trained
jointly on the training MSE by L-BFGS with the analytic gradient of common.moe_objective (checked by central
finite differences at the start of every run).  LAM = ridge on the standardized non-intercept gate weights
only: LAM = 1e-8 is the "plain" variant (keeps the softmax-gauge direction well posed, negligible otherwise);
a larger LAM chosen on the VALIDATION set (diag_b_curves.py) is the "regularised" variant.

Initialisations
  rand0..rand4 : gate W_std ~ N(0, 1/F); experts = pooled OLS + N(0, 0.1^2)
  gmm          : the GMR predictor of method (c) for the same (K, n, seed) (exactly representable)
  truth        : (K=7 only, DIAGNOSTIC, privileged) exact Bayes coefficients -> statistical floor of MSE training
Selection rules (both legitimate, neither uses test data): (i) lowest final training objective among
rand0..4 + gmm; (ii) lowest MSE on the separate 50k validation set.  Test results of every initialisation are
reported (spread).

usage: python run_b_e2e.py N_TRAIN K SEED ARCH(full|reduced) MAXITER LAM INIT [INIT ...]
"""
import sys
from common import *  # noqa: F401,F403

def run_one(X, Y, K, init, seed, arch, maxiter, T, st, Fs, D, f, unpack, mb_train, ols):
    lin = icp = (arch == "full")
    Fd = Fs.shape[1]
    Dd = D.shape[1]
    if init.startswith("rand"):
        r = int(init[4:])
        rng = np.random.default_rng([seed, K, r, 4242])
        Ws = rng.normal(scale=1 / np.sqrt(Fd), size=(Fd, K))
        E = ols[None] + rng.normal(scale=0.1, size=(K, Dd, M))
    elif init == "gmm":
        tag = "c_gmm" if arch == "full" else "c_gmm0"
        p = np.load(os.path.join(PAR, f"{tag}_K{K}_n{len(X)}_s{seed}.npz"))
        Ws, E = st.to_std(p["W"]), p["E"]
    elif init == "truth":
        Wr, E = true_moe_params(lin, icp)
        Ws = st.to_std(Wr)
    else:
        raise ValueError(init)
    if arch == "reduced":                      # gauge fix: last column 0
        Ws = Ws - Ws[:, -1:]
        theta0 = np.concatenate((Ws[:, :-1].ravel(), E.ravel()))
    else:
        theta0 = np.concatenate((Ws.ravel(), E.ravel()))
    J0 = f(theta0)[0]
    traj = []

    def cb(intermediate_result):
        traj.append(float(intermediate_result.fun))

    t0 = time.time()
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", callback=cb,
                   options=dict(maxiter=maxiter, maxfun=int(1.25 * maxiter) + 10,
                                ftol=1e-12, gtol=1e-9, maxcor=20))
    info = dict(success=bool(res.success), message=str(res.message), nit=int(res.nit), nfev=int(res.nfev),
                fun=float(res.fun), grad_max_abs=float(np.max(np.abs(res.jac))),
                seconds=round(time.time() - t0, 1), J_init=float(J0),
                traj_every_100=[traj[i] for i in range(0, len(traj), 100)] + ([traj[-1]] if traj else []))
    Ws, E = unpack(res.x)
    Wr = st.to_raw(Ws)
    g_test = moe_predict(T.X, Wr, E, lin, icp)
    ev = evaluate(g_test, T)
    V = val_set()
    gv = moe_predict(V.X, Wr, E, lin, icp)
    info.update(val_mse=float(np.mean((V.Y - gv) ** 2)), val_approx=float(np.mean((gv - V.m) ** 2)))
    g_tr = moe_predict(X, Wr, E, lin, icp)
    train_mse = float(np.mean((Y - g_tr) ** 2))
    info.update(train_mse=train_mse,
                train_excess_vs_bayes=train_mse - float(np.mean((Y - mb_train) ** 2)),
                train_approx=float(np.mean((g_tr - mb_train) ** 2)))
    return dict(init=init, optimizer=info, test=ev), Wr, E


def main():
    n, K, seed, arch, maxiter = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    LAM = float(sys.argv[6])
    inits = sys.argv[7:]
    lin = icp = (arch == "full")
    T = test_set()
    X, Y, ids = train_set(seed, n)
    F = gate_features(X, lin)
    st = Standardizer(F)
    Fs = st.apply(F)
    D = expert_design(X, icp)
    f, unpack, nW = moe_objective(Fs, D, Y, K, lam=LAM, gauge_fix=(arch == "reduced"))
    # finite-difference gradient check on a subsample at a random point
    sub = slice(0, 1500)
    fs, _, nWs = moe_objective(Fs[sub], D[sub], Y[sub], K, lam=LAM, gauge_fix=(arch == "reduced"))
    rng = np.random.default_rng(5)
    th = rng.normal(scale=0.2, size=nWs + K * D.shape[1] * M)
    fd = dict(directional=fd_check(fs, th, rng), coordinate=fd_check_coords(fs, th, rng))
    assert fd["directional"] < 1e-5 and fd["coordinate"] < 1e-4, fd
    mb = bayes_prediction(X, BANK, PI)[0]
    bayes_train_mse = float(np.mean((Y - mb) ** 2))
    ols = np.linalg.lstsq(D, Y, rcond=None)[0]
    tag = f"b_e2e_{arch}_lam{LAM:g}_K{K}_n{n}_s{seed}"
    path = os.path.join(RES, tag + ".json")
    out = load_json(path) if os.path.exists(path) else dict(method="b_e2e", arch=arch, n_train=n, K=K, seed=seed,
                                                           lam=LAM, runs={})
    out["fd_check"] = fd
    out["bayes_train_mse"] = bayes_train_mse
    out["n_params"] = n_params_moe(K, lin, icp, gauge_fixed=(arch == "reduced"))
    for init in inits:
        r, Wr, E = run_one(X, Y, K, init, seed, arch, maxiter, T, st, Fs, D, f, unpack, mb, ols)
        out["runs"][init] = r
        np.savez_compressed(os.path.join(PAR, f"{tag}_{init}.npz"), W=Wr, E=E, linear=lin, intercept=icp)
        o = r["optimizer"]
        log(f"(b) {arch} lam={LAM:g} K={K} n={n} s={seed} init={init}: J={o['fun']:.6f} trainExcess={o['train_excess_vs_bayes']:.5f} "
            f"test excess={r['test']['excess']:.5f}+-{r['test']['excess_se']:.5f} approx={r['test']['approx']:.5f} "
            f"nit={o['nit']} {o['seconds']}s {o['message'][:40]}")
        save_json(out, path)


if __name__ == "__main__":
    main()
