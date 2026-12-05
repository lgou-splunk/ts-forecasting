"""Diagnostic for method (a): why is the ID-supervised CE gate worse than the plug-in (QDA) gate?

Trains the CE gate on true IDs with (i) the prototype routine train_gate (uncentred scaling, lam=1e-5,
max_iter=800, ftol=1e-8) and (ii) a re-implementation with centred standardisation, lam in a grid and
L-BFGS run to tight tolerance.  Each gate is combined with the TRUE experts (isolates the gate term) and with
the per-mechanism OLS experts (prototype student).  Reports train CE, the regularised objective, and test
E||g-m||^2/M.  Test numbers are reported for every configuration; nothing is selected on them.

usage: python diag_a_ce_scan.py N_TRAIN SEED [SEED ...]
"""
import sys
from common import *  # noqa: F401,F403


def ce_objective(Fs, ids, K, lam):
    n = len(Fs)
    Yoh = np.eye(K)[ids]

    def f(theta):
        W = theta.reshape(Fs.shape[1], K)
        a = Fs @ W
        lp = a - logsumexp(a, axis=1, keepdims=True)
        J = -(Yoh * lp).sum() / n + 0.5 * lam * (W[1:] ** 2).sum()
        G = Fs.T @ (np.exp(lp) - Yoh) / n
        G[1:] += lam * W[1:]
        return float(J), G.ravel()
    return f


def run(n, seed, T):
    X, Y, ids = train_set(seed, n)
    F = gate_features(X)
    st = Standardizer(F)
    Fs = st.apply(F)
    _, E_true = true_moe_params()
    E_ols = np.stack([fit_linear(X[ids == k], Y[ids == k]) for k in range(KT)])
    W_exact = true_moe_params()[0]
    out = {}

    def report(tag, Wr, extra):
        a = F @ Wr
        lp = a - logsumexp(a, axis=1, keepdims=True)
        ce = float(-lp[np.arange(n), ids].mean())
        ev_t = evaluate(moe_predict(T.X, Wr, E_true), T, by_mechanism=False)
        ev_o = evaluate(moe_predict(T.X, Wr, E_ols), T, by_mechanism=False)
        Wc = st.to_std(Wr)
        Wc = Wc - Wc.mean(1, keepdims=True)
        out[tag] = dict(train_CE=ce, norm2_std_centered=float((Wc[1:] ** 2).sum()),
                        approx_true_experts=ev_t["approx"], approx_true_experts_se=ev_t["approx_se"],
                        approx_ols_experts=ev_o["approx"], approx_ols_experts_se=ev_o["approx_se"], **extra)
        log(f"(a-scan) n={n} s={seed} {tag}: trainCE={ce:.5f} gate+trueExperts={ev_t['approx']:.5f} "
            f"gate+OLS={ev_o['approx']:.5f} {extra.get('message', '')[:30]} nit={extra.get('nit', '')}")

    report("exact_gate", W_exact, {})
    W, opt = train_gate(F, ids, KT, 800)
    report("prototype_train_gate_lam1e-5_it800", W, dict(nit=opt["iterations"], message=opt["message"]))
    for lam in (1e-5, 1e-6, 1e-7, 0.0):
        f = ce_objective(Fs, ids, KT, lam)
        th, info = lbfgs(f, np.zeros(Fs.shape[1] * KT), maxiter=4000, ftol=1e-14, gtol=1e-10)
        Wr = st.to_raw(th.reshape(Fs.shape[1], KT))
        report(f"centred_lam{lam:g}_tight", Wr, dict(nit=info["nit"], message=info["message"], fun=info["fun"]))
    return out


if __name__ == "__main__":
    n = int(sys.argv[1])
    T = test_set()
    for s in [int(x) for x in sys.argv[2:]]:
        save_json(dict(n_train=n, seed=s, results=run(n, s, T)), os.path.join(RES, f"diag_a_ce_scan_n{n}_s{s}.json"))
