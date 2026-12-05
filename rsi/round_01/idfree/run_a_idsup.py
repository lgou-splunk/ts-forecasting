"""Method (a): ID-supervised reference = prototype recipe (CE gate on true IDs + per-mechanism OLS experts).

Variants
  full     : prototype architecture, 153 gate features x 7 + 7 x 17 x 8 experts = 2023 parameters
  reduced  : no linear gate terms, no expert intercepts, gauge-fixed softmax = 1718 parameters (item 3)
Also records the P2 decomposition g-m = E1 (expert term) + E2 (gate term) and the hybrid
"CE gate + TRUE experts" used as the reference for method (d).

usage: python run_a_idsup.py N_TRAIN SEED [SEED ...]
"""
import sys
from common import *  # noqa: F401,F403


def run(n, seed, T):
    X, Y, ids = train_set(seed, n)
    out = {}
    W_true, E_true = true_moe_params(True, True)
    for variant, lin, icp in (("full", True, True), ("reduced", False, False)):
        t0 = time.time()
        F = gate_features(X, lin)
        Wg, opt = train_gate(F, ids, KT, 800)
        if variant == "reduced":
            Wg = Wg - Wg[:, -1:]                     # gauge fix: last column = 0 (same function)
        E = np.stack([(fit_linear(X[ids == k], Y[ids == k]) if icp else
                       np.linalg.lstsq(X[ids == k], Y[ids == k], rcond=None)[0]) for k in range(KT)])
        g, q = moe_predict(T.X, Wg, E, lin, icp, return_q=True)
        ev = evaluate(g, T)
        # P2 decomposition with labelled experts (expert k <-> mechanism k)
        Etrue = E_true if icp else true_moe_params(False, False)[1]
        H = np.einsum("nd,kdm->nkm", expert_design(T.X, icp), E)
        Ht = np.einsum("nd,kdm->nkm", expert_design(T.X, icp), Etrue)
        E1 = np.einsum("nk,nkm->nm", q, H - Ht)
        E2 = np.einsum("nk,nkm->nm", q - T.w, Ht - T.m[:, None, :])
        assert np.allclose(g - T.m, E1 + E2, atol=1e-9)
        logq = np.log(np.clip(q, 1e-300, None))
        dce = float(np.mean(np.sum(T.w * (np.log(np.clip(T.w, 1e-300, None)) - logq), axis=1)))
        # hybrid: CE gate + TRUE experts (reference for method d)
        g_hyb = np.einsum("nk,nkm->nm", q, Ht)
        ev_h = evaluate(g_hyb, T, by_mechanism=False)
        nparam = int(Wg.size + E.size) if variant == "full" else int(Wg[:, :-1].size + E.size)
        out[variant] = dict(test=ev, n_params=nparam, gate_optimizer=opt,
                            P2_expert_term=float(np.mean(np.sum(E1 ** 2, 1)) / M),
                            P2_gate_term=float(np.mean(np.sum(E2 ** 2, 1)) / M),
                            dCE_KL_w_q=dce, ce_gate_true_experts=ev_h,
                            seconds=round(time.time() - t0, 1))
        np.savez_compressed(os.path.join(PAR, f"a_{variant}_n{n}_s{seed}.npz"), W=Wg, E=E,
                            linear=lin, intercept=icp)
        log(f"(a) {variant} n={n} seed={seed}: excess={ev['excess']:.5f}+-{ev['excess_se']:.5f} "
            f"approx={ev['approx']:.5f}  E1={out[variant]['P2_expert_term']:.5f} "
            f"E2={out[variant]['P2_gate_term']:.5f}  CEgate+true experts approx={ev_h['approx']:.5f}")
    return out


if __name__ == "__main__":
    n = int(sys.argv[1])
    seeds = [int(s) for s in sys.argv[2:]]
    T = test_set()
    for s in seeds:
        res = run(n, s, T)
        save_json(dict(method="a_idsup", n_train=n, seed=s, results=res),
                  os.path.join(RES, f"a_idsup_n{n}_s{s}.json"))
