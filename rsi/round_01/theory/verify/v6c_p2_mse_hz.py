"""Verifier: gate trained on MSE against h_Z(X) (true-mechanism conditional mean; uses the ID), prototype training set,
prototype experts fixed, zero init, strict L-BFGS; paired vs the prototype CE gate on the fresh test set (rng 97531)."""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
L, M = 16, 8
bank = pattern_bank(L, M); K = len(bank); pi = np.full(K, 1 / K)
sv = np.load("/home/user/ts-forecasting/original/artifacts/trained_model.npz")
W_proto, EX = sv["gate"], sv["experts"]
tr, lab = sample(bank, pi, 24000, np.random.default_rng(np.random.SeedSequence(20261204).spawn(3)[0]))
X = tr[:, :L]
F, idx = quadratic_features(X)
hh = np.einsum("ni,kih->nkh", np.column_stack((np.ones(len(X)), X)), EX)
T = np.stack([X @ b["A"].T for b in bank], axis=1)[np.arange(len(X)), lab]       # h_Z(X)
sc = F.std(axis=0); sc[sc < 1e-8] = 1.0
Dm = F / sc; n, d = Dm.shape


def obj(flat):
    Wm = flat.reshape(d, K)
    lg = Dm @ Wm
    q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    gg = np.einsum("nk,nkh->nh", q, hh)
    r = gg - T
    dl = 2 * q * (np.einsum("nh,nkh->nk", r, hh) - np.sum(r * gg, axis=1, keepdims=True)) / n
    pen = Wm.copy(); pen[0] = 0.0
    return np.sum(r * r) / n + 1e-5 * np.sum(pen * pen) / 2, (Dm.T @ dl + 1e-5 * pen).ravel()


res = minimize(obj, np.zeros(d * K), jac=True, method="L-BFGS-B", options=dict(maxiter=6000, ftol=1e-12, gtol=1e-7))
W = res.x.reshape(d, K) / sc[:, None]
Zt, _ = sample(bank, pi, 200_000, np.random.default_rng(97531))
Xt = Zt[:, :L]
mt = bayes_prediction(Xt, bank, pi)[0]
Ft, _ = quadratic_features(Xt, idx)
hht = np.einsum("ni,kih->nkh", np.column_stack((np.ones(len(Xt)), Xt)), EX)


def excess(Wg):
    lg = Ft @ Wg
    q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    return np.sum((np.einsum("nk,nkh->nh", q, hht) - mt) ** 2, axis=1) / M


e1, e0 = excess(W), excess(W_proto)
d_ = e1 - e0
out = dict(nit=int(res.nit), msg=str(res.message), excess=[float(e1.mean()), float(e1.std(ddof=1) / np.sqrt(len(e1)))],
           paired_minus_CE=[float(d_.mean()), float(d_.std(ddof=1) / np.sqrt(len(d_)))], elapsed_s=time.time() - t0)
json.dump(out, open(os.path.join(HERE, "out_v6c_p2_mse_hz.json"), "w"), indent=1)
print(json.dumps(out))
