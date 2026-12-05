"""Item 3: how many parameters are needed to represent the Bayes predictor of the prototype prior EXACTLY?

Every reduction below is checked numerically on the 200k test histories (max |g - m| of the reduced exact
representation) and, where it is an algebraic identity, the identity is stated in the report.

  2023  prototype QMoE: gate 153x7 (1, x, x_i x_j) + experts 7 x 17 x 8
  -153  softmax shift (gauge) redundancy: logits_k -> logits_k + c(x) for a common c in the feature span
  1870  = generic K=7 Gaussian-mixture-regression predictors with free means
  -96   linear gate terms: zero because every mechanism has mean 0 (sign symmetry x -> -x)
  -56   expert intercepts: zero for the same reason
  1718  = generic K=7 ZERO-MEAN Gaussian-mixture-regression predictors (prior-induced count agrees, see report)
Bank-specific exact structure (uses knowledge of WHICH mechanisms are in the bank):
  -128  white-noise expert is identically 0 (diagonal covariance => B = 0)
  low-rank latent covariance (periodic: rank 2; linear trend: rank 2) => A_k has rank 2 and, with white as the
        softmax reference, P_k - P_white = alpha_k I - (rank-2 PSD), so the gate column needs 1 + 1 + 31 params
Prior-hyper-parameter count: the predictor is a fixed function of (noise var, AR coefficient(s), period,
  length-scales, trend coefficients, pi) -- a dozen numbers -- once the kernel FAMILIES are fixed.

usage: python count_params.py
"""
from common import *  # noqa: F401,F403


def main():
    T = test_set()
    out = {}
    W, E = true_moe_params(True, True)                      # 153 x 7, 7 x 17 x 8
    g = moe_predict(T.X, W, E)
    out["prototype_architecture"] = dict(n_params=int(W.size + E.size), max_abs_g_minus_m=float(np.abs(g - T.m).max()))
    out["exact_zeros"] = dict(linear_gate_terms_max_abs=float(np.abs(W[1:1 + L]).max()),
                              expert_intercepts_max_abs=float(np.abs(E[:, 0]).max()))
    # gauge fix (reference = white noise, column 0)
    Wg = W - W[:, :1]
    g = moe_predict(T.X, Wg, E)
    out["gauge_fixed_free_mean_class"] = dict(n_params=int((W.shape[0]) * (KT - 1) + E.size),
                                              max_abs_g_minus_m=float(np.abs(g - T.m).max()))
    Wr, Er = true_moe_params(False, False)
    Wrg = Wr - Wr[:, :1]
    g = moe_predict(T.X, Wrg, Er, False, False)
    out["zero_mean_class"] = dict(n_params=int(Wrg.shape[0] * (KT - 1) + Er.size),
                                  max_abs_g_minus_m=float(np.abs(g - T.m).max()))
    # ---- bank-specific EXACT structure (analytic facts, each verified numerically) ---------------------
    sig2 = 0.1 + 1e-10
    alpha = 1 / sig2 - 1 / (1.0 + sig2)                       # P_k - P_white = alpha I - R_k for rank-2 latents
    Jr = np.eye(L)[::-1]
    t = np.arange(-L + 1, M + 1)
    Dp, Df = np.diag((-1.0) ** t[:L]), np.diag((-1.0) ** t[L:])
    by = {b["name"]: b for b in BANK}
    checks = {}
    sv = {b["name"]: np.linalg.svd(b["A"], compute_uv=False) for b in BANK}
    checks["white_expert_max_abs"] = float(np.abs(by["white"]["A"]).max())
    for nm in ("AR_positive_OU", "AR_negative"):              # Markov: future | past through a scalar state
        checks[f"{nm}_A_sv2_over_sv1"] = float(sv[nm][1] / sv[nm][0])
    for nm in ("periodic", "linear_trend"):                   # latent covariance has rank 2
        checks[f"{nm}_A_sv3_over_sv1"] = float(sv[nm][2] / sv[nm][0])
        R = alpha * np.eye(L) - (by[nm]["precision"] - by["white"]["precision"])
        e = np.sort(np.abs(np.linalg.eigvalsh(R)))[::-1]
        checks[f"{nm}_alphaI_minus_Pdiff_eig3_over_eig1"] = float(e[2] / e[0])
    for nm in ("AR_positive_OU", "AR_negative", "periodic", "local_periodic", "RBF"):   # Toeplitz C -> J P J = P
        P = by[nm]["precision"]
        checks[f"{nm}_centrosymmetry_rel_err"] = float(np.abs(Jr @ P @ Jr - P).max() / np.abs(P).max())
    checks["AR_sign_flip_P_rel_err"] = float(np.abs(Dp @ by["AR_positive_OU"]["precision"] @ Dp
                                                    - by["AR_negative"]["precision"]).max())
    checks["AR_sign_flip_A_rel_err"] = float(np.abs(Df @ by["AR_positive_OU"]["A"] @ Dp - by["AR_negative"]["A"]).max())
    checks["AR_sign_flip_logdet_diff"] = float(by["AR_positive_OU"]["logdet"] - by["AR_negative"]["logdet"])
    out["bank_exact_structure_checks"] = checks
    n_cs = L * (L + 2) // 4                                     # free entries of a symmetric centrosymmetric 16x16
    sym_rank = lambda r: r * L - r * (r - 1) // 2               # symmetric rank-r 16x16
    mat_rank = lambda r: r * (L + M) - r * r                    # rank-r 8x16
    ladder = [
        ("prototype QMoE (gate 153x7 + experts 7x17x8)", 2023),
        ("- softmax gauge (one gate column fixed)", 2023 - 153),
        ("- linear gate terms and expert intercepts (zero means): generic zero-mean K=7 class", 1718),
        ("- white expert identically 0", 1718 - 128),
        ("- AR+/AR- experts rank 1 (23 each instead of 128)", 1718 - 128 - 2 * (128 - mat_rank(1))),
        ("- periodic/trend: rank-2 experts (44) and gate columns 1+1+31 (=33) instead of 128/137",
         1718 - 128 - 2 * (128 - mat_rank(1)) - 2 * (128 - mat_rank(2)) - 2 * (137 - (2 + sym_rank(2)))),
    ]
    g_cs = 1 + n_cs                                             # constant + centrosymmetric quadratic form
    gate = {"white": 0, "AR_positive_OU": g_cs, "AR_negative": 0, "periodic": 2 + sym_rank(2),
            "local_periodic": g_cs, "RBF": g_cs, "linear_trend": 2 + sym_rank(2)}
    expert = {"white": 0, "AR_positive_OU": mat_rank(1), "AR_negative": 0, "periodic": mat_rank(2),
              "local_periodic": L * M, "RBF": L * M, "linear_trend": mat_rank(2)}
    ladder.append(("- centrosymmetric gate quadratic forms for stationary AR/local_periodic/RBF (73 instead of 137) "
                   "and AR- tied to AR+ by the sign flip x_t -> (-1)^t x_t", sum(gate.values()) + sum(expert.values())))
    out["count_ladder"] = [dict(step=a, n_params=int(b)) for a, b in ladder]
    out["bank_structured_detail"] = dict(gate=gate, expert=expert)
    # rebuild the low-rank pieces from their reduced parameters and check exactness on the test histories
    Wl, El = Wrg.copy(), Er.copy()
    for k, b in enumerate(BANK):
        r = {"AR_positive_OU": 1, "AR_negative": 1, "periodic": 2, "linear_trend": 2}.get(b["name"])
        if r is None:
            continue
        U, s_, Vt = np.linalg.svd(b["A"])
        El[k] = ((U[:, :r] * s_[:r]) @ Vt[:r]).T
        if b["name"] in ("periodic", "linear_trend"):
            R = alpha * np.eye(L) - (b["precision"] - BANK[0]["precision"])
            ev, V = np.linalg.eigh(R)
            idx = np.argsort(-np.abs(ev))[:2]
            Pd = alpha * np.eye(L) - (V[:, idx] * ev[idx]) @ V[:, idx].T
            Wl[1:, k] = np.where(QIDX[0] == QIDX[1], -0.5 * Pd[QIDX], -Pd[QIDX])
    El[0] = 0.0
    g = moe_predict(T.X, Wl, El, False, False)
    out["low_rank_rebuild_max_abs_g_minus_m"] = float(np.abs(g - T.m).max())

    # prior-induced zero-mean class dimension: pi (K-1) + C_k (136) + A_k (128) - gauge (136) [see report]
    out["prior_induced_zero_mean_class"] = dict(n_params=(KT - 1) + KT * (NQ + L * M) - NQ)
    out["stationary_autocovariance_parameterisation"] = dict(
        note="6 stationary mechanisms are fixed by gamma(0..23) (24 numbers each), trend by its 24x24 covariance "
             "(here 2 numbers: 0.6, 0.4); P_k, log|C_k| and A_k are functions of these",
        n_params=6 * 24 + 2 + (KT - 1))
    out["generating_hyperparameters"] = dict(
        list=["noise variance 0.1", "AR coefficient 0.85 (sign gives 2 mechanisms)", "period 8",
              "local-periodic envelope length-scale 12", "RBF length-scale 3", "trend 0.6", "trend 0.4",
              "pi (6 free)"], n_params=7 + 6)
    save_json(out, os.path.join(RES, "count_params.json"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
