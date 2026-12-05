"""Method (c), extended: 20 k-means++ EM restarts (the 5 of run_c_gmm.py plus 15 more, same random_state
formula) for the free-mean K=7 GMM.  Estimates the per-restart probability of reaching the maximum-likelihood
basin (train LL within 1e-3 of EM started at the truth) and reports the model selected by TRAINING
log-likelihood over all 20 restarts.

usage: python run_c_more_restarts.py N_TRAIN SEED [SEED ...]
"""
import sys
from run_c_gmm import *  # noqa: F401,F403

N_EXTRA = 20


def run(n, seed, T, K=KT):
    X, Y, ids = train_set(seed, n)
    Z = np.column_stack((X, Y))
    prev = load_json(os.path.join(RES, f"c_gmm_K{K}_n{n}_s{seed}.json"))
    ll_oracle = prev["oracle_init"]["train_loglik"]
    rows = [dict(restart=i, train_loglik=r["train_loglik"], approx=r["test"]["approx"],
                 excess=r["test"]["excess"], ARI_joint_z=r["recovery"]["ARI_joint_z"])
            for i, r in enumerate(prev["restarts"])]
    best = None
    for r in range(len(rows), N_EXTRA):
        gm = GaussianMixture(n_components=K, covariance_type="full", init_params="k-means++",
                             n_init=1, max_iter=3000, tol=1e-6, reg_covar=1e-6,
                             random_state=1000 * seed + 10 * K + r)
        gm.fit(Z)
        ll = float(gm.score(Z))
        info, (W, E) = describe(T, gm.weights_, gm.means_, gm.covariances_, f"kmeans++ restart {r}")
        rows.append(dict(restart=r, train_loglik=ll, approx=info["test"]["approx"], excess=info["test"]["excess"],
                         ARI_joint_z=info["recovery"]["ARI_joint_z"]))
        if best is None or ll > best[0]:
            best = (ll, r, W, E)
        log(f"(c20) s={seed} r={r}: trainLL={ll:.4f} (oracle-init {ll_oracle:.4f}) approx={info['test']['approx']:.5f}")
    sel = max(rows, key=lambda x: x["train_loglik"])
    if best is not None and sel["restart"] == best[1]:
        W, E = best[2], best[3]
    else:
        p = np.load(os.path.join(PAR, f"c_gmm_K{K}_n{n}_s{seed}.npz"))
        assert sel["restart"] == prev["selected_restart"]
        W, E = p["W"], p["E"]
    np.savez_compressed(os.path.join(PAR, f"c_gmm20_K{K}_n{n}_s{seed}.npz"), W=W, E=E)
    hit = [abs(r_["train_loglik"] - ll_oracle) < 1e-3 or r_["train_loglik"] > ll_oracle for r_ in rows]
    return dict(n_train=n, K=K, seed=seed, oracle_init_train_loglik=ll_oracle, restarts=rows,
                n_reaching_ML_basin=int(sum(hit)), n_restarts=len(rows),
                selected_restart=sel["restart"], selected=sel)


if __name__ == "__main__":
    n = int(sys.argv[1])
    T = test_set()
    for s in [int(x) for x in sys.argv[2:]]:
        save_json(run(n, s, T), os.path.join(RES, f"c_gmm20_K7_n{n}_s{s}.json"))
