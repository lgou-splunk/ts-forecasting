"""Method (d): prediction-weighted gate.  Experts are held FIXED and only the softmax gate is trained, on the
forecasting MSE instead of the cross-entropy on IDs.

By orthogonality E||y-g||^2 = E||y-m||^2 + E||g-m||^2, and with the true experts h_k,
g - m = sum_k (q_k - w_k)(h_k - m): the MSE gate loss is exactly the P2 gate term, i.e. posterior errors
weighted by expert disagreement.  No IDs are used.

Expert sets
  true : the exact experts A_k x (PRIVILEGED knowledge of the prior; isolates the gate-learning problem)
         compared with the ID-supervised CE gate + true experts (recorded by run_a_idsup.py)
  gmm  : the 7 GMR experts of method (c) (ID-free), compared with the GMR generative gate
Gate inits: zero (uniform softmax) and, for gmm experts, the GMR gate itself; for true experts also rand0.

usage: python run_d_gate.py N_TRAIN SEED [SEED ...]
       python run_d_gate.py N_TRAIN truthinit SEED [SEED ...]   (diagnostic: true experts, gate started at the
                                                                  exact Bayes gate; privileged, not a method)
       python run_d_gate.py N_TRAIN trueonly SEED [SEED ...]    (only true experts + zero init; n-scaling probe)
"""
import sys
from common import *  # noqa: F401,F403

LAM = 1e-8


def fit_gate(Fs, D, Y, E_fixed, Ws0, maxiter=3000):
    K = E_fixed.shape[0]
    f, unpack, nW = moe_objective(Fs, D, Y, K, lam=LAM, E_fixed=E_fixed)
    th, info = lbfgs(f, Ws0.ravel(), maxiter=maxiter)
    return unpack(th)[0], info, f


def run(n, seed, T, mode="all"):
    X, Y, ids = train_set(seed, n)
    F = gate_features(X)
    st = Standardizer(F)
    Fs = st.apply(F)
    D = expert_design(X)
    mb = bayes_prediction(X, BANK, PI)[0]
    out = {}
    _, E_true = true_moe_params(True, True)
    pc = np.load(os.path.join(PAR, f"c_gmm_K{KT}_n{n}_s{seed}.npz")) if mode == "all" else None
    rng = np.random.default_rng([seed, 31337])
    # FD check of the gate-only gradient on a subsample
    fsub, _, _ = moe_objective(Fs[:1500], D[:1500], Y[:1500], KT, lam=LAM, E_fixed=E_true)
    th = rng.normal(scale=0.3, size=Fs.shape[1] * KT)
    out["fd_check"] = dict(directional=fd_check(fsub, th, rng), coordinate=fd_check_coords(fsub, th, rng))
    if mode == "truthinit":
        configs = [("true", "truth", E_true, st.to_std(true_moe_params()[0]))]
    elif mode == "trueonly":
        configs = [("true", "zero", E_true, np.zeros((Fs.shape[1], KT)))]
    else:
        configs = [("true", "zero", E_true, np.zeros((Fs.shape[1], KT))),
                   ("true", "rand0", E_true, rng.normal(scale=1 / np.sqrt(Fs.shape[1]), size=(Fs.shape[1], KT))),
                   ("gmm", "zero", pc["E"], np.zeros((Fs.shape[1], KT))),
                   ("gmm", "gmr_gate", pc["E"], st.to_std(pc["W"]))]
    for experts, init, Ef, W0 in configs:
        Ws, info, f = fit_gate(Fs, D, Y, Ef, W0)
        Wr = st.to_raw(Ws)
        g = moe_predict(T.X, Wr, Ef)
        ev = evaluate(g, T)
        gtr = moe_predict(X, Wr, Ef)
        info["train_approx"] = float(np.mean((gtr - mb) ** 2))
        key = f"{experts}_experts__init_{init}"
        out[key] = dict(test=ev, optimizer=info)
        np.savez_compressed(os.path.join(PAR, f"d_gate_{key}_n{n}_s{seed}.npz"), W=Wr, E=Ef)
        log(f"(d) {key} n={n} s={seed}: excess={ev['excess']:.5f}+-{ev['excess_se']:.5f} approx={ev['approx']:.5f} "
            f"nit={info['nit']} {info['seconds']}s")
    return out


if __name__ == "__main__":
    n = int(sys.argv[1])
    T = test_set()
    mode = sys.argv[2] if sys.argv[2] in ("truthinit", "trueonly") else "all"
    for s in [int(x) for x in sys.argv[(3 if mode != "all" else 2):]]:
        tag = "d_gate" if mode == "all" else f"d_gate_{mode}"
        save_json(dict(method="d_gate_mse", n_train=n, seed=s, results=run(n, s, T, mode)),
                  os.path.join(RES, f"{tag}_n{n}_s{s}.json"))
