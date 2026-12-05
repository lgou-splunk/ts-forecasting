"""Verifier: the two negative results of 5.4 with own code on a fresh test set (rng 97531, 2e5):
  (i) disagreement-weighted ID-CE  E[Dhat(X)(-log q_Z(X))] (Dhat = squared diameter of the learned experts), and
  (ii) gate trained on the forecast MSE against noisy Y (zero init),
both on the prototype 24k training set with the prototype experts fixed; compared (paired) with the prototype CE gate.
Also: in-sample training MSE of (ii) vs R_Bayes.
"""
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
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
sv = np.load("/home/user/ts-forecasting/original/artifacts/trained_model.npz")
W_proto, EX = sv["gate"], sv["experts"]
REG = 1e-5
tr, lab = sample(bank, pi, 24000, np.random.default_rng(np.random.SeedSequence(20261204).spawn(3)[0]))
X, Y = tr[:, :L], tr[:, L:]
F, idx = quadratic_features(X)
hh = np.einsum("ni,kih->nkh", np.column_stack((np.ones(len(X)), X)), EX)
Dhat = np.zeros(len(X))
for k in range(K):
    for j in range(k + 1, K):
        Dhat = np.maximum(Dhat, np.sum((hh[:, k] - hh[:, j]) ** 2, axis=1))


def fit(kind, maxiter=6000):
    sc = F.std(axis=0); sc[sc < 1e-8] = 1.0
    Dm = F / sc
    n, d = Dm.shape
    Y1 = np.eye(K)[lab]
    wts = Dhat / Dhat.mean()

    def obj(flat):
        Wm = flat.reshape(d, K)
        lg = Dm @ Wm
        logq = lg - logsumexp(lg, axis=1, keepdims=True)
        q = np.exp(logq)
        if kind == "wCE":
            loss = -np.sum(wts[:, None] * Y1 * logq) / n
            dl = wts[:, None] * (q - Y1) / n
        else:
            gg = np.einsum("nk,nkh->nh", q, hh)
            r = gg - Y
            loss = np.sum(r * r) / n
            dl = 2 * q * (np.einsum("nh,nkh->nk", r, hh) - np.sum(r * gg, axis=1, keepdims=True)) / n
        pen = Wm.copy(); pen[0] = 0.0
        return loss + REG * np.sum(pen * pen) / 2, (Dm.T @ dl + REG * pen).ravel()

    rng = np.random.default_rng(3)
    pt = rng.normal(scale=0.01, size=d * K); dr = rng.normal(size=d * K); dr /= np.linalg.norm(dr)
    fd = (obj(pt + 1e-6 * dr)[0] - obj(pt - 1e-6 * dr)[0]) / 2e-6
    res = minimize(obj, np.zeros(d * K), jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, ftol=1e-12, gtol=1e-7))
    W = res.x.reshape(d, K) / sc[:, None]
    info = dict(fd_relerr=float(abs(fd - obj(pt)[1] @ dr) / abs(fd)), nit=int(res.nit), msg=str(res.message), fun=float(res.fun))
    if kind == "mseY":
        info["train_mse_per_step"] = float(res.fun / M)   # includes the (tiny) ridge term
    return W, info


Zt, _ = sample(bank, pi, 200_000, np.random.default_rng(97531))
Xt = Zt[:, :L]
mt, _, wt, ht = bayes_prediction(Xt, bank, pi)
Ft, _ = quadratic_features(Xt, idx)
hht = np.einsum("ni,kih->nkh", np.column_stack((np.ones(len(Xt)), Xt)), EX)


def excess(W):
    lg = Ft @ W
    q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    return np.sum((np.einsum("nk,nkh->nh", q, hht) - mt) ** 2, axis=1) / M


ms = lambda v: [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]
base = excess(W_proto)
out = dict(CE_proto_excess=ms(base))
for kind in ("wCE", "mseY"):
    W, info = fit(kind)
    ex = excess(W)
    out[kind] = dict(info=info, excess=ms(ex), paired_minus_CE=ms(ex - base))
    print(f"[{time.time() - t0:.0f}s] {kind}: {json.dumps(out[kind])}", flush=True)
out["R_Bayes_reference"] = 0.60870
out["elapsed_s"] = time.time() - t0
json.dump(out, open(os.path.join(HERE, "out_v6b_p2_negative.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
