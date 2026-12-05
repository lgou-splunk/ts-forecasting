"""Exp 2 (R05): mechanism identification is neither necessary nor sufficient.

Part A  exact two-mechanism constructions (pi = 1/2 each):
  A1 scale twins      Sigma_2 = c^2 Sigma_1  -> identical experts, ID accuracy -> 1
  A2 break at origin  Sigma_2 = blockdiag(C_1, D_1) -> identical history laws,
                      expert 0 vs A_1, ID accuracy exactly 1/2
  A3 rho-family       Sigma_2 = [[C, rho B'], [rho B, D]] (same history law, expert rho*A)
  A4 combined         Sigma_2 = c^2 [[C, rho B'], [rho B, D]]
  For each: exact or MC ID accuracy of the Bayes classifier and the exact / MC
  identification cost  IC = R_Bayes - R_oracle = E[w1 w2 ||h1-h2||^2]/M.
Part B  all 21 pairs of the 7-bank (pi = 1/2 within the pair): pairwise ID
  accuracy, IC, Bhattacharyya distance of the history laws, expert disagreement;
  rank correlation between ID error and IC.
Part C  canonical reduction ("coarsest predictive partition") on a 9-mechanism
  bank = 7-bank + {2xAR+ (scale twin)} + {AR- with a break at the origin}:
  the reduced 7-block gated-affine predictor equals the 9-mechanism Bayes
  predictor to machine precision, although 9-label ID accuracy is capped.
Seed: SeedSequence(20261208). Usage: python exp2_identification.py
"""
import json

import numpy as np
from scipy.special import logsumexp
from scipy.stats import chi2, spearmanr, kendalltau

from common import (get_bank, component, sample, bayes_prediction, L, M, SHORT, HERE,
                    mse_se, row_mse)

SEED = 20261208
N_PER = 20000
bank, pi = get_bank()
seqs = iter(np.random.SeedSequence(SEED).spawn(64))


def rng_next():
    return np.random.default_rng(next(seqs))


def two_mix_stats(c1, c2, n_per=N_PER, rng=None):
    """MC over the 50/50 mixture: Bayes ID accuracy, IC (Rao-Blackwellised), MSEs."""
    rng = rng or rng_next()
    comps = [c1, c2]
    probs = np.array([0.5, 0.5])
    Xf, ids = sample(comps, probs, 2 * n_per, rng)
    X, Y = Xf[:, :L], Xf[:, L:]
    mean, var, W, experts = bayes_prediction(X, comps, probs)
    ic_int = W[:, 0] * W[:, 1] * np.sum((experts[:, 0] - experts[:, 1]) ** 2, axis=1) / M
    acc = float((W.argmax(1) == ids).mean())
    oracle = experts[np.arange(len(X)), ids]
    swapped = np.einsum("nk,nkh->nh", W[:, ::-1], experts)          # anti-gate (labels swapped)
    return dict(id_accuracy=acc, id_accuracy_se=float(np.sqrt(acc * (1 - acc) / len(X))),
                IC=float(ic_int.mean()), IC_se=float(ic_int.std(ddof=1) / np.sqrt(len(X))),
                mse_bayes=mse_se(Y, mean), mse_oracle=mse_se(Y, oracle),
                mse_antigate=mse_se(Y, swapped),
                antigate_id_accuracy=float((W.argmax(1) != ids).mean()),
                max_abs_pred_diff_bayes_vs_antigate=float(np.abs(mean - swapped).max()))


def bhattacharyya(Ca, Cb):
    Cm = 0.5 * (Ca + Cb)
    return 0.5 * (np.linalg.slogdet(Cm)[1] - 0.5 * np.linalg.slogdet(Ca)[1] - 0.5 * np.linalg.slogdet(Cb)[1])


def expert_disagreement(a, b):
    """0.5 * (E_a + E_b) ||(A_a - A_b) x||^2 / M  (exact)."""
    dA = a["A"] - b["A"]
    return 0.5 * (np.trace(dA @ a["C"] @ dA.T) + np.trace(dA @ b["C"] @ dA.T)) / M


def main():
    out = {}
    base = bank[1]                                       # AR+0.85 (with noise)
    Sig = base["covariance"]
    C, B, D = Sig[:L, :L], Sig[L:, :L], Sig[L:, L:]
    A = base["A"]
    sig_x = np.trace(A @ C @ A.T) / M                    # E||A x||^2 / M
    print(f"AR+ reference: tr(S)/M = {np.trace(base['S']) / M:.6f}, E||Ax||^2/M = {sig_x:.6f}")

    # ---------------- A1: scale twins (exact accuracy via chi-square) -------------
    print("\nA1 scale twins  Sigma_2 = c^2 Sigma_1 (AR+): experts identical, IC = 0 exactly")
    rows = []
    for c in (1.25, 1.5, 2.0, 3.0):
        twin = component(c ** 2 * Sig)
        dA = np.abs(twin["A"] - A).max()
        # LLR(2 vs 1) = -L log c + (1 - 1/c^2) Q / 2,  Q = x'P_1 x ~ chi2_L (H1) or c^2 chi2_L (H2)
        thr = 2 * L * np.log(c) / (1 - 1 / c ** 2)
        acc_exact = 0.5 * (chi2.cdf(thr, L) + chi2.sf(thr / c ** 2, L))
        mc = two_mix_stats(base, twin)
        rows.append(dict(c=c, max_abs_dA=float(dA), id_accuracy_exact=float(acc_exact), **mc))
        print(f"  c={c:4.2f}: max|A2-A1|={dA:.1e}  ID acc exact={acc_exact:.4f} MC={mc['id_accuracy']:.4f}"
              f"  IC(MC)={mc['IC']:.2e}  MSE Bayes={mc['mse_bayes'][0]:.4f} oracle(ID)={mc['mse_oracle'][0]:.4f}"
              f"  anti-gate (ID acc {mc['antigate_id_accuracy']:.3f}) MSE={mc['mse_antigate'][0]:.4f}"
              f"  max|pred diff|={mc['max_abs_pred_diff_bayes_vs_antigate']:.1e}")
    out["A1_scale_twins"] = rows

    # ---------------- A2/A3: identical history law, different experts ------------
    print("\nA3 rho-family  Sigma_2 = [[C, rho B'],[rho B, D]] (identical history laws; expert rho*A)")
    print("   exact: ID accuracy = 1/2 for every classifier; IC = (1-rho)^2 E||Ax||^2 / (4M)")
    rows = []
    for rho in (1.0, 0.5, 0.0, -0.5, -1.0):
        S2 = np.block([[C, rho * B.T], [rho * B, D]])
        if abs(rho) == 1.0:
            S2 = S2 + 1e-9 * np.eye(L + M) if rho == -1.0 else S2
        twin = component(S2)
        ic_exact = (1 - rho) ** 2 * sig_x / 4
        mc = two_mix_stats(base, twin)
        r_or_exact = 0.5 * (np.trace(base["S"]) + np.trace(twin["S"])) / M
        rows.append(dict(rho=rho, IC_exact=float(ic_exact), R_oracle_exact=float(r_or_exact),
                         R_bayes_exact=float(r_or_exact + ic_exact), **mc))
        print(f"  rho={rho:+.1f}: ID acc MC={mc['id_accuracy']:.4f}  IC exact={ic_exact:.4f} MC={mc['IC']:.4f}"
              f"  R_oracle={r_or_exact:.4f} R_Bayes={r_or_exact + ic_exact:.4f}"
              f" (MC MSE Bayes {mc['mse_bayes'][0]:.4f}±{mc['mse_bayes'][1]:.4f},"
              f" oracle {mc['mse_oracle'][0]:.4f}±{mc['mse_oracle'][1]:.4f})")
    out["A3_rho_family"] = rows

    # ---------------- A4: combined (c, rho) grid ----------------------------------
    print("\nA4 combined grid Sigma_2 = c^2 [[C, rho B'],[rho B, D]]: ID accuracy depends on c only,")
    print("   IC on both; value of ID = R_Bayes - R_oracle = IC")
    rows = []
    for c in (1.0, 1.5, 3.0):
        for rho in (1.0, 0.0, -1.0):
            S2 = c ** 2 * np.block([[C, rho * B.T], [rho * B, D]]) + (1e-9 * np.eye(L + M) if rho == -1 else 0)
            mc = two_mix_stats(base, component(S2))
            rows.append(dict(c=c, rho=rho, **mc))
            print(f"  c={c:3.1f} rho={rho:+.0f}: ID acc={mc['id_accuracy']:.3f}  IC={mc['IC']:.4f}±{mc['IC_se']:.4f}")
    out["A4_grid"] = rows

    # ---------------- B: all 21 bank pairs ----------------------------------------
    print("\nB  7-bank pairs (pi=1/2 within pair): ID accuracy vs identification cost")
    rows = []
    for i in range(7):
        for j in range(i + 1, 7):
            mc = two_mix_stats(bank[i], bank[j], n_per=10000)
            rows.append(dict(pair=f"{SHORT[i]}|{SHORT[j]}", id_accuracy=mc["id_accuracy"],
                             IC=mc["IC"], IC_se=mc["IC_se"],
                             bhattacharyya=float(bhattacharyya(bank[i]["C"], bank[j]["C"])),
                             disagreement=float(expert_disagreement(bank[i], bank[j]))))
    rows.sort(key=lambda r: r["id_accuracy"])
    for r in rows:
        print(f"  {r['pair']:14s} ID acc={r['id_accuracy']:.4f}  D_B={r['bhattacharyya']:7.3f}"
              f"  disagreement={r['disagreement']:.4f}  IC={r['IC']:.5f}±{r['IC_se']:.5f}")
    err = np.array([1 - r["id_accuracy"] for r in rows])
    ic = np.array([r["IC"] for r in rows])
    dis = np.array([r["disagreement"] for r in rows])
    rs = spearmanr(err, ic)
    kt = kendalltau(err, ic)
    rs2 = spearmanr(err * dis, ic)
    print(f"  Spearman(ID error, IC) = {rs.statistic:.3f} (p={rs.pvalue:.3f}); Kendall tau = {kt.statistic:.3f};"
          f" Spearman(ID error x disagreement, IC) = {rs2.statistic:.3f}")
    out["B_pairs"] = dict(rows=rows, spearman_err_ic=[float(rs.statistic), float(rs.pvalue)],
                          kendall_err_ic=[float(kt.statistic), float(kt.pvalue)],
                          spearman_err_times_dis_ic=[float(rs2.statistic), float(rs2.pvalue)])

    # ---------------- C: canonical reduction on a 9-mechanism bank ---------------
    print("\nC  canonical reduction: 9 mechanisms -> 8 history laws -> 7 affine experts")
    arm = bank[2]
    S_arm = arm["covariance"]
    brk = component(np.block([[S_arm[:L, :L], np.zeros((L, M))], [np.zeros((M, L)), S_arm[L:, L:]]]),
                    "AR-_break")
    tw = component(4.0 * Sig, "AR+_x2")
    bank9 = list(bank) + [tw, brk]
    names9 = SHORT + ["AR+x2", "AR-brk"]
    pi9 = np.full(9, 1 / 9)
    rng = rng_next()
    Xf, ids = sample(bank9, pi9, 90000, rng)
    X, Y = Xf[:, :L], Xf[:, L:]
    m9, v9, W9, E9 = bayes_prediction(X, bank9, pi9)
    # step 1: merge observationally equivalent {AR-, AR-brk}: one history law, weight 2/9,
    #         expert = pi-weighted average of the two experts
    hist = [bank[0], bank[1], bank[2], bank[3], bank[4], bank[5], bank[6], tw]   # 8 distinct laws
    pih = np.array([1, 1, 2, 1, 1, 1, 1, 1]) / 9.0
    experts_h = [it["A"] for it in hist]
    experts_h[2] = 0.5 * (arm["A"] + brk["A"])
    logits = np.stack([np.log(p) - 0.5 * it["logdet"]
                       - 0.5 * np.einsum("ni,ij,nj->n", X, it["precision"], X)
                       for p, it in zip(pih, hist)], axis=1)
    Wh = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    # step 2: merge expert-equivalent laws {AR+, AR+x2} into one block (gate = sum of weights)
    blocks = [[0], [1, 7], [2], [3], [4], [5], [6]]
    Wb = np.stack([Wh[:, b].sum(1) for b in blocks], axis=1)
    Eb = np.stack([X @ experts_h[b[0]].T for b in blocks], axis=1)
    m_red = np.einsum("nk,nkh->nh", Wb, Eb)
    gap = float(np.abs(m9 - m_red).max())
    label_to_block = np.array([0, 1, 2, 3, 4, 5, 6, 1, 2])
    acc9 = float((W9.argmax(1) == ids).mean())
    accb = float((Wb.argmax(1) == label_to_block[ids]).mean())
    acc9_sub = {names9[k]: float((W9.argmax(1)[ids == k] == k).mean()) for k in (1, 2, 7, 8)}
    mse9 = mse_se(Y, m9)
    mser = mse_se(Y, m_red)
    oracle9 = np.einsum("nhi,ni->nh", np.stack([it["A"] for it in bank9])[ids], X)
    print(f"  max |m_9(x) - m_reduced(x)| over 90000 histories = {gap:.2e}")
    print(f"  9-label MAP ID accuracy = {acc9:.4f};  7-block MAP accuracy = {accb:.4f}")
    print(f"  per-label accuracy (9-label gate): " + ", ".join(f"{k}={v:.3f}" for k, v in acc9_sub.items()))
    print(f"  MSE 9-mech Bayes = {mse9[0]:.5f}±{mse9[1]:.5f};  reduced 7-block = {mser[0]:.5f}±{mser[1]:.5f};"
          f"  ID oracle (9 labels) = {mse_se(Y, oracle9)[0]:.5f}")
    n_par_9 = 9 * (L * M)
    n_par_7 = 7 * (L * M)
    print(f"  affine expert parameters (no intercepts): 9 experts {n_par_9} -> 7 experts {n_par_7}")
    out["C_canonical_reduction"] = dict(max_abs_gap=gap, acc9=acc9, acc_blocks=accb, acc9_sub=acc9_sub,
                                        mse9=mse9, mse_reduced=mser)
    path = HERE / "results" / "exp2_identification.json"
    path.write_text(json.dumps(out, indent=1, default=float))
    print("wrote", path)


if __name__ == "__main__":
    main()
