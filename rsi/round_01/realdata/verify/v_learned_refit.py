"""Verifier: independent re-fit of family i (learned mechanisms by maximum right-Haar marginal
likelihood = ACG-mixture MLE) with a different contrast basis (anchored differences instead of a
Helmert basis), different initialisation (Dirichlet soft responsibilities, new seeds), a different
stopping rule, no ridge, and the verifier's own closed-form forecaster.  Fits on TRAIN windows only
(same subset as the implementer: non-constant histories, stride 2 for 15-minute data), K=1 and K=4
per series; evaluates val and test.  Writes v_learned_losses.npz and v_learned_results.json."""
import json
import sys
import time

sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
import numpy as np
from scipy.special import logsumexp
from v_common import DATASETS, L, M, T, anchor_matrix, load_z, windows

VD = "/home/user/ts-forecasting/rsi/round_01/realdata/verify"
D = T - 1
AM = anchor_matrix()
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


def acg_ll(U, S):
    Si = np.linalg.inv(S)
    q = np.einsum("ni,ni->n", U @ Si, U)
    return -0.5 * np.linalg.slogdet(S)[1] - 0.5 * D * np.log(q), q


def fit_acg_mix(U, K, seed, restarts, max_iter=1500, tol=1e-8, ridge=1e-6):
    best = None
    n = len(U)
    for r in range(restarts):
        rng = np.random.default_rng(seed + 7919 * r)
        R = rng.dirichlet(np.ones(K), size=n) if K > 1 else np.ones((n, 1))
        S = np.stack([np.cov(U.T) * D] * K)        # data-scatter start (not identity)
        prev = -np.inf
        for it in range(max_iter):
            for k in range(K):
                _, q = acg_ll(U, S[k])
                wts = R[:, k] / q
                Sk = (U * wts[:, None]).T @ U * D / R[:, k].sum()
                Sk = 0.5 * (Sk + Sk.T)
                S[k] = Sk / np.trace(Sk) * D + ridge * np.eye(D)
            pi = R.mean(0)
            lp = np.stack([np.log(pi[k]) + acg_ll(U, S[k])[0] for k in range(K)], 1)
            lse = logsumexp(lp, 1)
            f = float(lse.mean())
            R = np.exp(lp - lse[:, None])
            if f - prev < tol and it > 30:
                break
            prev = f
        if best is None or f > best[0]:
            best = (f, S.copy(), pi.copy(), it + 1)
    return best


class ZBank:
    """Closed-form Haar forecaster from covariances of the anchored-difference vector z (D x D)."""
    def __init__(self, Sz, pi):
        self.G, self.Pxx, self.ld = [], [], []
        for S in Sz:
            Sxx, Syx = S[:L - 1, :L - 1], S[L - 1:, :L - 1]
            P = np.linalg.inv(Sxx)
            self.G.append(Syx @ P); self.Pxx.append(0.5 * (P + P.T)); self.ld.append(np.linalg.slogdet(Sxx)[1])
        self.lp = np.log(np.maximum(pi, 1e-300))
        self.K = len(Sz)

    def mean(self, X, mre=False):
        zx = X[:, :L - 1] - X[:, L - 1:L]
        deg = np.ptp(X, axis=1) == 0
        Q = np.stack([np.einsum("ni,ni->n", zx @ self.Pxx[k], zx) for k in range(self.K)], 1)
        Qs = np.where(deg[:, None], 1.0, Q)
        lg = self.lp[None] - 0.5 * np.array(self.ld)[None] - 0.5 * (L - 1 + (2 if mre else 0)) * np.log(Qs)
        lg = np.where(deg[:, None], self.lp[None], lg)
        w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
        mu = np.stack([X[:, L - 1:L] + zx @ self.G[k].T for k in range(self.K)], 1)
        return np.einsum("nk,nkm->nm", w, mu)


RIDGE = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
TAG = sys.argv[2] if len(sys.argv) > 2 else "r6"
save, res = {}, {}
for ds in DATASETS:
    z = load_z(ds)
    Xtr, Ytr, _ = windows(ds, "train", z)
    ntr = Xtr.shape[0]
    Wtr = np.concatenate([Xtr, Ytr], 2).reshape(-1, T)
    col = np.tile(np.arange(7), ntr)
    stride = 1 if ds.startswith("ETTh") else 2
    sub = np.repeat(np.arange(ntr) % stride == 0, 7) & (np.ptp(Wtr[:, :L], axis=1) > 0)
    banks = {}
    for c in range(7):
        Zc = (Wtr[sub & (col == c)] @ AM.T)
        nr = np.linalg.norm(Zc, axis=1)
        U = Zc[nr > 0] / nr[nr > 0, None]
        for K, restarts in ((1, 1), (4, 2)):
            f, S, pi, its = fit_acg_mix(U, K, seed=20261205 + 100 * c + K, restarts=restarts, ridge=RIDGE)
            banks[(K, c)] = ZBank(S, pi)
            mins = [float(np.linalg.eigvalsh(s_).min()) for s_ in S]
            res[f"{ds}|c{c}|K{K}"] = dict(meanloglik=f, iters=its, pi=np.round(pi, 3).tolist(), n=int(len(U)),
                                          min_eig=mins, collapsed_mass=float(sum(p_ for p_, m_ in zip(pi, mins)
                                                                                 if m_ < 10 * RIDGE)))
        log(ds, c, res[f"{ds}|c{c}|K1"], res[f"{ds}|c{c}|K4"])
    for split in ("val", "test"):
        X, Y, day = windows(ds, split, z)
        n_tau = X.shape[0]
        Xf, Yf = X.reshape(-1, L), Y.reshape(-1, M)
        colf = np.tile(np.arange(7), n_tau)
        for K in (1, 4):
            for mre in (False, True):
                P = np.empty_like(Yf)
                for c in range(7):
                    r = colf == c
                    P[r] = banks[(K, c)].mean(Xf[r], mre=mre)
                e = (Yf - P).reshape(n_tau, 7, M)
                nm = f"irefit{TAG}_K{K}series" + ("_star_MRE" if mre else "")
                save[f"{ds}|{split}|{nm}|mse"] = np.mean(e ** 2, axis=(1, 2))
                save[f"{ds}|{split}|{nm}|mae"] = np.mean(np.abs(e), axis=(1, 2))
        log(ds, split, {k.split("|")[2]: round(float(v.mean()), 4) for k, v in save.items()
                        if k.startswith(f"{ds}|{split}|") and k.endswith("|mse")})
np.savez_compressed(VD + f"/v_learned_losses_{TAG}.npz", **save)
json.dump(res, open(VD + f"/v_learned_results_{TAG}.json", "w"), indent=2)
log("done")
