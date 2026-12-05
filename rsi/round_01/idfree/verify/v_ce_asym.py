"""Claim 04 check: CE-on-IDs gate error vs the local-asymptotic prediction tr(H I_CE^{-1})/(nM).

The asymptotic formula describes the UNREGULARISED multinomial-logistic MLE.  We fit (i) the unregularised MLE
(own implementation, centred+scaled features, L-BFGS to tight tolerance) and (ii) the prototype's train_gate
(lambda=1e-5), combine each gate with the TRUE experts, and report E||g-m||^2/M on the verifier test set.
usage: python v_ce_asym.py N SEED [SEED ...]
"""
import sys
from scipy.optimize import minimize
from v_common import *  # noqa

sys.path.insert(0, os.path.join(ROOT, "original"))
from closed_form_pipeline import train_gate, quadratic_features


def ce_mle(F, ids, lam=0.0):
    mu, sd = F.mean(0), F.std(0)
    mu[0], sd[0] = 0.0, 1.0
    Phi = (F - mu) / sd
    n, P = Phi.shape
    Yoh = np.eye(K0)[ids]

    def f(th):
        W = np.zeros((P, K0))
        W[:, 1:] = th.reshape(P, K0 - 1)
        a = Phi @ W
        lp = a - logsumexp(a, axis=1, keepdims=True)
        J = -(Yoh * lp).sum() / n + 0.5 * lam * (W[1:] ** 2).sum()
        G = Phi.T @ (np.exp(lp) - Yoh) / n
        G[1:] += lam * W[1:]
        return float(J), G[:, 1:].ravel()
    res = minimize(f, np.zeros(P * (K0 - 1)), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=6000, maxfun=8000, ftol=1e-15, gtol=1e-11, maxcor=30))
    W = np.zeros((P, K0))
    W[:, 1:] = res.x.reshape(P, K0 - 1)
    Wr = W / sd[:, None]
    Wr[0] = W[0] - (mu[1:, None] * W[1:] / sd[1:, None]).sum(0)
    return Wr, dict(nit=int(res.nit), msg=str(res.message), gmax=float(np.abs(res.jac).max()), fun=float(res.fun))


def main():
    n = int(sys.argv[1])
    T = test_set()
    Ht = np.stack([T.X @ p["A"].T for p in PARTS], axis=1)
    Ft = qfeat(T.X)
    for seed in [int(s) for s in sys.argv[2:]]:
        X, Y, ids = train_set(seed, n)
        F, _ = quadratic_features(X)
        out = dict(n=n, seed=seed)
        t0 = time.time()
        Wm, info = ce_mle(F, ids, 0.0)
        g = np.einsum("nk,nkm->nm", softmax(Ft @ Wm), Ht)
        out["mle_lam0"] = dict(test=evaluate(g, T), opt=info, seconds=round(time.time() - t0, 1))
        t0 = time.time()
        Wp, opt = train_gate(F, ids, K0, 800)
        g = np.einsum("nk,nkm->nm", softmax(Ft @ Wp), Ht)
        out["proto_lam1e-5"] = dict(test=evaluate(g, T), nit=opt["iterations"], seconds=round(time.time() - t0, 1))
        log(f"CE n={n} s={seed}: MLE(lam=0) gate+true experts approx={out['mle_lam0']['test']['approx']:.6f} "
            f"(nit {info['nit']}, {info['msg'][:25]}); prototype lam=1e-5: {out['proto_lam1e-5']['test']['approx']:.6f}")
        save_json(out, f"ce_asym_n{n}_s{seed}.json")


if __name__ == "__main__":
    main()
