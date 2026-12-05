"""Claim 03 adversarial check: is the CE gate's 33% inefficiency partly a ridge-tuning artefact?
The implementer scanned only lambda <= 1e-5 (prototype value).  Here lambda in {1e-5, 1e-4, 1e-3, 3e-3, 1e-2} (own
CE implementation, centred+scaled features), chosen per seed by VALIDATION MSE of the resulting student
(CE gate + per-mechanism OLS experts); test approx reported for every lambda.
usage: python v_ce_lam.py N SEED [SEED ...]
"""
import sys
from v_common import *  # noqa
from v_ce_asym import ce_mle

sys.path.insert(0, os.path.join(ROOT, "original"))
from closed_form_pipeline import fit_linear, quadratic_features

LAMS = (1e-5, 1e-4, 1e-3, 3e-3, 1e-2)


def main():
    n = int(sys.argv[1])
    T, V = test_set(), val_set()
    Ht = np.stack([T.X @ p["A"].T for p in PARTS], axis=1)
    Ft, Fv = qfeat(T.X), qfeat(V.X)
    for seed in [int(s) for s in sys.argv[2:]]:
        X, Y, ids = train_set(seed, n)
        F, _ = quadratic_features(X)
        E = np.stack([fit_linear(X[ids == k], Y[ids == k]) for k in range(K0)])
        Hols_t = np.einsum("nd,kdm->nkm", np.column_stack((np.ones(len(T.X)), T.X)), E)
        Hols_v = np.einsum("nd,kdm->nkm", np.column_stack((np.ones(len(V.X)), V.X)), E)
        rows = []
        for lam in LAMS:
            t0 = time.time()
            W, info = ce_mle(F, ids, lam)
            qt, qv = softmax(Ft @ W), softmax(Fv @ W)
            g_true = np.einsum("nk,nkm->nm", qt, Ht)
            g_ols = np.einsum("nk,nkm->nm", qt, Hols_t)
            gv = np.einsum("nk,nkm->nm", qv, Hols_v)
            rows.append(dict(lam=lam, test_gate_true_experts=evaluate(g_true, T)["approx"],
                             test_student=evaluate(g_ols, T)["approx"], val_mse_student=float(np.mean((V.Y - gv) ** 2)),
                             nit=info["nit"], seconds=round(time.time() - t0, 1)))
            log(f"n={n} s={seed} lam={lam:g}: gate+true {rows[-1]['test_gate_true_experts']:.5f} student {rows[-1]['test_student']:.5f} "
                f"valMSE {rows[-1]['val_mse_student']:.5f} nit={info['nit']}")
        best = min(rows, key=lambda r: r["val_mse_student"])
        save_json(dict(n=n, seed=seed, rows=rows, val_selected=best), f"ce_lam_n{n}_s{seed}.json")


if __name__ == "__main__":
    main()
