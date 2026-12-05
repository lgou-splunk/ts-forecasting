"""Meta-check M1: would a label-free criterion (held-out log-likelihood, BIC) pick K=7 for the
ID-free generative route of item idfree without oracle knowledge of the number of mechanisms?
Uses the implementer's saved GMM parameters (params/c_gmm*_n24000_s*.npz) and the implementer's
own validation set (SeedSequence 2026120502, 50k windows). Never touches the test set."""
import os, sys, json
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/idfree")
import common as C

Xv, Yv, _ = C.make_set(C.VAL_ENTROPY, C.N_VAL)
Zv = np.hstack([Xv, Yv])
Xt, Yt, _ = C.train_set(0, 24000)

def loglik(Z, w, mu, S):
    n, d = Z.shape
    out = np.empty((n, len(w)))
    for k in range(len(w)):
        Lc = np.linalg.cholesky(S[k])
        D = np.linalg.solve(Lc, (Z - mu[k]).T)
        out[:, k] = np.log(w[k]) - 0.5 * (D * D).sum(0) - np.log(np.diag(Lc)).sum() - 0.5 * d * np.log(2 * np.pi)
    return logsumexp(out, axis=1)

res = {}
P = "/home/user/ts-forecasting/rsi/round_01/idfree/params/"
for s in (0, 1, 2):
    Xs, Ys, _ = C.train_set(s, 24000)
    Zs = np.hstack([Xs, Ys])
    for tag in ("c_gmm_K4", "c_gmm_K7", "c_gmm_K10", "c_gmmoracle_K7", "c_gmm0_K7"):
        f = P + f"{tag}_n24000_s{s}.npz"
        if not os.path.exists(f):
            continue
        d = np.load(f)
        if "covs" not in d.files:
            continue
        w, S = d["weights"], d["covs"]
        mu = d["means"] if "means" in d.files else np.zeros((len(w), S.shape[1]))
        K, D = mu.shape
        zero_mean = tag.startswith("c_gmm0")
        p = (K - 1) + K * D * (D + 1) // 2 + (0 if zero_mean else K * D)
        llv = loglik(Zv, w, mu, S)
        llt = loglik(Zs, w, mu, S)
        n = Zs.shape[0]
        res[f"{tag}_s{s}"] = dict(K=int(K), n_params=int(p), val_ll_mean=float(llv.mean()),
                                  val_ll_se=float(llv.std(ddof=1) / np.sqrt(len(llv))),
                                  train_ll_mean=float(llt.mean()),
                                  bic=float(-2 * llt.sum() + p * np.log(n)))
        print(tag, s, res[f"{tag}_s{s}"], flush=True)
json.dump(res, open("/home/user/ts-forecasting/rsi/round_01/meta/m1_idfree_K_selection.json", "w"), indent=1)

# ---- paired validation log-likelihood differences (per window, nats) ----
paired = {}
for s in (0, 1, 2):
    arrs = {}
    for tag in ("c_gmm_K7", "c_gmm_K10", "c_gmmoracle_K7", "c_gmm0_K7", "c_gmm_K4"):
        d = np.load(P + f"{tag}_n24000_s{s}.npz")
        w, S = d["weights"], d["covs"]
        mu = d["means"] if "means" in d.files else np.zeros((len(w), S.shape[1]))
        arrs[tag] = loglik(Zv, w, mu, S)
    for a, b in (("c_gmmoracle_K7", "c_gmm_K10"), ("c_gmm_K7", "c_gmm_K10"), ("c_gmm0_K7", "c_gmm_K10"), ("c_gmm_K7", "c_gmm_K4")):
        dlt = arrs[a] - arrs[b]
        paired[f"s{s}:{a}-{b}"] = dict(mean=float(dlt.mean()), se=float(dlt.std(ddof=1) / np.sqrt(len(dlt))))
        print(s, a, "-", b, paired[f"s{s}:{a}-{b}"], flush=True)
res["paired_val_ll_differences"] = paired
json.dump(res, open("/home/user/ts-forecasting/rsi/round_01/meta/m1_idfree_K_selection.json", "w"), indent=1)
