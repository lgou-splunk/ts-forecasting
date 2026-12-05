"""Method (c): unsupervised generative training.  EM for a K-component full-covariance Gaussian mixture on
the joint 24-dim window z=[x;y] (no IDs), then its closed-form Gaussian-mixture-regression (GMR) predictor,
which lies exactly in the prototype QMoE architecture (quadratic+linear gate, affine experts).

Per (K, seed): 5 EM restarts with k-means++ initialisation (sklearn); the reported model is the restart with
the highest TRAINING log-likelihood (no test or validation data used for selection).
Diagnostics (not legitimate ID-free methods, flagged as such):
  * log-likelihood of the TRUE parameters on the same training set (is EM stuck in a local optimum?)
  * EM started at the true parameters ("oracle-init"): the statistical floor of the generative route
Variant (K=7 only): zero-mean EM (means fixed at 0, justified by the sign symmetry z -> -z of the prior),
  5 restarts from k-means++ seeding with sign-invariant assignment (selected by training LL); also recorded:
  2 random-soft starts and a start from the selected free-mean solution. Gives the reduced 1718-parameter
  architecture.
Recovery vs true IDs on the test set: ARI of MAP assignments from the joint z and from x only, with the
true-parameter MAP classifier as the ceiling; confusion matrix.

usage: python run_c_gmm.py N_TRAIN K SEED [SEED ...]
"""
import sys
import warnings
from scipy.optimize import linear_sum_assignment
from sklearn.mixture import GaussianMixture
from sklearn.cluster import kmeans_plusplus
from sklearn.metrics import adjusted_rand_score
from sklearn.exceptions import ConvergenceWarning
from common import *  # noqa: F401,F403

warnings.filterwarnings("ignore", category=ConvergenceWarning)
N_RESTART = 5
TRUE_COVS = np.stack([b["covariance"] for b in BANK])


def mix_loglik(Z, weights, means, covs):
    """Average log-likelihood of a Gaussian mixture (full covariances)."""
    n, d = Z.shape
    lp = np.empty((n, len(weights)))
    for k in range(len(weights)):
        c = np.linalg.cholesky(covs[k])
        r = np.linalg.solve(c, (Z - means[k]).T)
        lp[:, k] = (np.log(weights[k]) - np.log(np.diag(c)).sum()
                    - 0.5 * (r * r).sum(0) - 0.5 * d * np.log(2 * np.pi))
    lse = logsumexp(lp, axis=1)
    return float(lse.mean()), np.exp(lp - lse[:, None])


def em_zero_mean(Z, K, R, max_iter=3000, tol=1e-7, reg=1e-6):
    """EM for a zero-mean full-covariance Gaussian mixture, started from responsibilities R (n x K)."""
    n, d = Z.shape
    prev = -np.inf
    for it in range(max_iter):
        Nk = R.sum(0) + 1e-12
        w = Nk / n
        covs = np.stack([(Z * R[:, k:k + 1]).T @ Z / Nk[k] + reg * np.eye(d) for k in range(K)])
        ll, R = mix_loglik(Z, w, np.zeros((K, d)), covs)
        if ll - prev < tol:
            break
        prev = ll
    return w, covs, ll, it + 1


def init_kmpp_signinv(Z, K, seed):
    """k-means++ seeding, then sign-invariant nearest-seed hard assignment (model is symmetric in z -> -z)."""
    centers, _ = kmeans_plusplus(Z, K, random_state=seed)
    d2 = np.minimum(((Z[:, None, :] - centers[None]) ** 2).sum(-1), ((Z[:, None, :] + centers[None]) ** 2).sum(-1))
    R = np.zeros((len(Z), K))
    R[np.arange(len(Z)), d2.argmin(1)] = 1.0
    return R


def recovery(T, assign_z, assign_x, K):
    conf = np.zeros((KT, K), dtype=int)
    np.add.at(conf, (T.ids, assign_z), 1)
    return dict(ARI_joint_z=float(adjusted_rand_score(T.ids, assign_z)),
                ARI_x_only=float(adjusted_rand_score(T.ids, assign_x)),
                confusion_joint_z=conf.tolist())


def describe(T, weights, means, covs, label):
    W, E = gmr_params(weights, means, covs)
    g, q = moe_predict(T.X, W, E, return_q=True)
    ev = evaluate(g, T)
    Zt = np.column_stack((T.X, T.Y))
    _, Rz = mix_loglik(Zt, weights, means, covs)
    rec = recovery(T, Rz.argmax(1), q.argmax(1), len(weights))
    return dict(label=label, test=ev, recovery=rec,
                mean_norms=[float(np.linalg.norm(mu)) for mu in means],
                weights=[float(x) for x in weights]), (W, E)


def run(n, K, seed, T):
    X, Y, ids = train_set(seed, n)
    Z = np.column_stack((X, Y))
    out = dict(n_train=n, K=K, seed=seed, restarts=[])
    ll_true = mix_loglik(Z, PI, np.zeros((KT, L + M)), TRUE_COVS)[0]
    out["train_loglik_true_params"] = ll_true
    best = None
    for r in range(N_RESTART):
        t0 = time.time()
        gm = GaussianMixture(n_components=K, covariance_type="full", init_params="k-means++",
                             n_init=1, max_iter=3000, tol=1e-6, reg_covar=1e-6,
                             random_state=1000 * seed + 10 * K + r)
        gm.fit(Z)
        ll = float(gm.score(Z))
        info, (W, E) = describe(T, gm.weights_, gm.means_, gm.covariances_, f"kmeans++ restart {r}")
        info.update(train_loglik=ll, converged=bool(gm.converged_), n_iter=int(gm.n_iter_),
                    seconds=round(time.time() - t0, 1))
        out["restarts"].append(info)
        log(f"(c) K={K} n={n} s={seed} r={r}: trainLL={ll:.4f} (true {ll_true:.4f}) it={gm.n_iter_} "
            f"approx={info['test']['approx']:.5f} ARIz={info['recovery']['ARI_joint_z']:.3f}")
        if best is None or ll > best[0]:
            best = (ll, r, W, E, gm)
    out["selected_restart"] = best[1]
    out["selected"] = out["restarts"][best[1]]
    np.savez_compressed(os.path.join(PAR, f"c_gmm_K{K}_n{n}_s{seed}.npz"), W=best[2], E=best[3],
                        weights=best[4].weights_, means=best[4].means_, covs=best[4].covariances_)
    if K == KT:
        # oracle-init EM (diagnostic): starts from the true parameters
        t0 = time.time()
        gm = GaussianMixture(n_components=K, covariance_type="full", max_iter=3000, tol=1e-6,
                             reg_covar=1e-6, weights_init=PI, means_init=np.zeros((KT, L + M)),
                             precisions_init=np.linalg.inv(TRUE_COVS))
        gm.fit(Z)
        info, (W, E) = describe(T, gm.weights_, gm.means_, gm.covariances_, "oracle-init (diagnostic)")
        info.update(train_loglik=float(gm.score(Z)), n_iter=int(gm.n_iter_), seconds=round(time.time() - t0, 1))
        out["oracle_init"] = info
        np.savez_compressed(os.path.join(PAR, f"c_gmmoracle_K{K}_n{n}_s{seed}.npz"), W=W, E=E,
                            weights=gm.weights_, means=gm.means_, covs=gm.covariances_)
        log(f"(c) oracle-init: trainLL={info['train_loglik']:.4f} approx={info['test']['approx']:.5f} "
            f"ARIz={info['recovery']['ARI_joint_z']:.3f}")
        # zero-mean EM variant: 5 restarts from k-means++ seeding with sign-invariant assignment (selected by
        # training LL); extra recorded starts: 2 random soft assignments and the selected free-mean solution
        zm = []
        bestz = None
        starts = [(f"kmpp_signinv {r}", lambda r=r: init_kmpp_signinv(Z, K, 5000 * seed + r)) for r in range(N_RESTART)]
        starts += [(f"random_soft {r}", lambda r=r: np.random.default_rng([seed, r, 77]).dirichlet(np.ones(K), size=len(Z)))
                   for r in range(2)]
        starts += [("from_free_mean_selected", lambda: mix_loglik(Z, best[4].weights_, best[4].means_, best[4].covariances_)[1])]
        for label, init_fn in starts:
            t0 = time.time()
            w, covs, ll, it = em_zero_mean(Z, K, init_fn())
            info, (W, E) = describe(T, w, np.zeros((K, L + M)), covs, f"zero-mean {label}")
            info.update(train_loglik=ll, n_iter=it, seconds=round(time.time() - t0, 1))
            zm.append(info)
            log(f"(c0) zero-mean {label}: trainLL={ll:.4f} it={it} approx={info['test']['approx']:.5f} "
                f"ARIz={info['recovery']['ARI_joint_z']:.3f}")
            if label.startswith("kmpp") and (bestz is None or ll > bestz[0]):
                bestz = (ll, label, w, covs)
        out["zero_mean_restarts"] = zm
        out["zero_mean_selected_restart"] = bestz[1]
        Wr, Er = gmr_params(bestz[2], np.zeros((K, L + M)), bestz[3], linear=False, intercept=False)
        np.savez_compressed(os.path.join(PAR, f"c_gmm0_K{K}_n{n}_s{seed}.npz"), W=Wr, E=Er,
                            weights=bestz[2], covs=bestz[3])
    return out


def true_param_recovery(T):
    """ARI ceilings: MAP classifier with the TRUE parameters (joint z and x only)."""
    Zt = np.column_stack((T.X, T.Y))
    _, Rz = mix_loglik(Zt, PI, np.zeros((KT, L + M)), TRUE_COVS)
    return recovery(T, Rz.argmax(1), T.w.argmax(1), KT)


if __name__ == "__main__":
    n, K = int(sys.argv[1]), int(sys.argv[2])
    seeds = [int(s) for s in sys.argv[3:]]
    T = test_set()
    if K == KT and not os.path.exists(os.path.join(RES, "c_true_param_recovery.json")):
        save_json(true_param_recovery(T), os.path.join(RES, "c_true_param_recovery.json"))
    for s in seeds:
        res = run(n, K, s, T)
        save_json(res, os.path.join(RES, f"c_gmm_K{K}_n{n}_s{s}.json"))
