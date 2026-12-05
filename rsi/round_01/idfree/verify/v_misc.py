"""Claims 07 (recovery, merges/splits) and 17 (E2E divergence): evaluate the IMPLEMENTER's saved models on the
VERIFIER's independent test set with the verifier's own GMR / evaluation code; ARI ceilings with true parameters;
Bhattacharyya coefficients between mechanisms (own formula)."""
from sklearn.metrics import adjusted_rand_score
from v_common import *  # noqa

IPAR = os.path.join(ROOT, "rsi", "round_01", "idfree", "params")


def mix_logp(Z, w, mu, cov):
    lp = np.empty((len(Z), len(w)))
    for k in range(len(w)):
        c = np.linalg.cholesky(cov[k])
        r = solve_triangular(c, (Z - mu[k]).T, lower=True)
        lp[:, k] = np.log(w[k]) - np.log(np.diag(c)).sum() - 0.5 * (r * r).sum(0)
    return lp


def bc_gauss(S1, S2):
    S = 0.5 * (S1 + S2)
    return float(np.exp(-(0.5 * np.linalg.slogdet(S)[1] - 0.25 * np.linalg.slogdet(S1)[1] - 0.25 * np.linalg.slogdet(S2)[1])))


def per_mech(g, T):
    a = np.mean((g - T.m) ** 2, axis=1)
    return {NAMES[k]: float(a[T.ids == k].mean()) for k in range(K0)}


def qmoe_predict(X, W, E):
    lin = W.shape[0] == 1 + L + len(QI[0])
    icp = E.shape[1] == L + 1
    out = []
    for s in range(0, len(X), 50_000):
        Xc = X[s:s + 50_000]
        q = softmax(qfeat(Xc, lin) @ W)
        Dx = np.column_stack((np.ones(len(Xc)), Xc)) if icp else Xc
        out.append(np.einsum("nk,nkm->nm", q, np.einsum("nd,kdm->nkm", Dx, E)))
    return np.concatenate(out)


def main():
    T = test_set()
    Zt = np.column_stack((T.X, T.Y))
    out = {}
    az = mix_logp(Zt, PI, np.zeros((K0, D)), COV).argmax(1)
    out["ARI_ceiling_true_params"] = dict(joint_z=float(adjusted_rand_score(T.ids, az)),
                                          x_only=float(adjusted_rand_score(T.ids, T.w.argmax(1))))
    out["BC"] = {f"{NAMES[i]}~{NAMES[j]}": dict(joint=bc_gauss(COV[i], COV[j]), x_only=bc_gauss(COV[i][:L, :L], COV[j][:L, :L]))
                 for i in range(K0) for j in range(i + 1, K0)}
    top = sorted(out["BC"].items(), key=lambda kv: -kv[1]["joint"])[:5]
    log("ARI ceiling", out["ARI_ceiling_true_params"], "top BC (joint)", [(k, round(v["joint"], 3), round(v["x_only"], 3)) for k, v in top])
    # implementer's saved GMMs, re-evaluated with the verifier's own GMR code on the verifier test set
    gm = {}
    for tag in ("c_gmm_K7_n24000_s0", "c_gmm_K7_n24000_s1", "c_gmm_K7_n24000_s2", "c_gmmoracle_K7_n24000_s1",
                "c_gmm_K4_n24000_s0", "c_gmm_K4_n24000_s1", "c_gmm_K4_n24000_s2",
                "c_gmm_K10_n24000_s0", "c_gmm_K10_n24000_s1", "c_gmm_K10_n24000_s2"):
        p = np.load(os.path.join(IPAR, tag + ".npz"))
        w, mu, cov = p["weights"], p["means"], p["covs"]
        g = gmr_predict(T.X, w, mu, cov)
        lp = mix_logp(Zt, w, mu, cov)
        assign = lp.argmax(1)
        conf = np.zeros((K0, len(w)), dtype=int)
        np.add.at(conf, (T.ids, assign), 1)
        share = conf / conf.sum(1, keepdims=True)
        merges = []
        for c in range(len(w)):
            mech = [NAMES[k] for k in range(K0) if share[k, c] > 0.15]
            if len(mech) > 1:
                merges.append(dict(component=c, mechanisms=mech, shares=[float(share[k, c]) for k in range(K0) if share[k, c] > 0.15]))
        min_eig_xx = [float(np.linalg.eigvalsh(cv[:L, :L]).min()) for cv in cov]
        gm[tag] = dict(test=evaluate(g, T), per_mech=per_mech(g, T), weights=[float(x) for x in w],
                       ARI_z=float(adjusted_rand_score(T.ids, assign)), merges=merges, min_eig_Sxx=min_eig_xx)
        log(tag, "approx", round(gm[tag]["test"]["approx"], 5), "ARIz", round(gm[tag]["ARI_z"], 3), "merges", merges,
            "w", np.round(w, 4).tolist())
    out["implementer_gmms_on_verifier_test"] = gm
    # E2E K=10 seed-1 divergence (claim 17)
    e2e = {}
    for tag in ("b_e2e_full_lam1e-08_K10_n24000_s1_gmm", "b_e2e_full_lam1e-08_K7_n24000_s0_truth",
                "b_e2e_full_lam1e-08_K7_n24000_s1_gmm"):
        p = np.load(os.path.join(IPAR, tag + ".npz"))
        g = qmoe_predict(T.X, p["W"], p["E"])
        e2e[tag] = dict(test=evaluate(g, T), max_abs_expert_coef=float(np.abs(p["E"]).max()))
        log(tag, e2e[tag])
    out["implementer_e2e_on_verifier_test"] = e2e
    save_json(out, "misc_implementer_models.json")


if __name__ == "__main__":
    main()
