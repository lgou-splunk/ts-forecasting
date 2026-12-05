"""Diagnostic for method (b): how does end-to-end MSE training behave along the L-BFGS path?

Tracks, every 20 iterations, the training objective, the training excess over the Bayes predictor, and the
VALIDATION excess (50k independent validation windows; the test set is not touched).  Used only to
understand over-fitting and to design the early-stopped variant; it selects nothing that is reported on test.

usage: python diag_b_curves.py N_TRAIN K SEED LAM MAXITER INIT [INIT ...]
"""
import sys
from common import *  # noqa: F401,F403


def main():
    n, K, seed, lam, maxiter = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    V = val_set()
    X, Y, _ = train_set(seed, n)
    F = gate_features(X)
    st = Standardizer(F)
    Fs = st.apply(F)
    D = expert_design(X)
    f, unpack, nW = moe_objective(Fs, D, Y, K, lam=lam)
    mb = bayes_prediction(X, BANK, PI)[0]
    bayes_tr = float(np.mean((Y - mb) ** 2))
    ols = np.linalg.lstsq(D, Y, rcond=None)[0]
    out = {}
    for init in sys.argv[6:]:
        if init.startswith("rand"):
            rng = np.random.default_rng([seed, K, int(init[4:]), 4242])
            Ws = rng.normal(scale=1 / np.sqrt(Fs.shape[1]), size=(Fs.shape[1], K))
            E = ols[None] + rng.normal(scale=0.1, size=(K, D.shape[1], M))
        elif init == "gmm":
            p = np.load(os.path.join(PAR, f"c_gmm_K{K}_n{n}_s{seed}.npz"))
            Ws, E = st.to_std(p["W"]), p["E"]
        else:
            Wr, E = true_moe_params()
            Ws = st.to_std(Wr)
        curve = []
        it = [0]

        def cb(xk):
            it[0] += 1
            if it[0] % 20 == 0 or it[0] == 1:
                W, Ex = unpack(xk)
                Wr = st.to_raw(W)
                gv = moe_predict(V.X, Wr, Ex)
                J = f(xk)[0]
                curve.append(dict(it=it[0], J=J, train_excess=J - bayes_tr,
                                  val_excess=float(np.mean((V.Y - gv) ** 2) - V.loss_bayes.mean()),
                                  val_approx=float(np.mean((gv - V.m) ** 2))))

        t0 = time.time()
        minimize(f, np.concatenate((Ws.ravel(), E.ravel())), jac=True, method="L-BFGS-B", callback=cb,
                 options=dict(maxiter=maxiter, maxfun=int(1.25 * maxiter), ftol=1e-12, gtol=1e-9, maxcor=20))
        best = min(curve, key=lambda c: c["val_excess"])
        log(f"{init} lam={lam}: start val_approx={curve[0]['val_approx']:.5f}  best val_approx={best['val_approx']:.5f} at it={best['it']}"
            f"  final val_approx={curve[-1]['val_approx']:.5f} train_excess={curve[-1]['train_excess']:.5f} {time.time()-t0:.0f}s")
        out[init] = curve
    save_json(dict(n=n, K=K, seed=seed, lam=lam, bayes_train_mse=bayes_tr, curves=out),
              os.path.join(RES, f"diag_b_curves_K{K}_n{n}_s{seed}_lam{lam:g}.json"))


if __name__ == "__main__":
    main()
