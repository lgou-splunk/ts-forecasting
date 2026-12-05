"""CHECK 2: fresh Monte Carlo (seed different from the verifier's) for
  * R_Bayes by three estimators (stratified E[trV]/M, control variate R_oracle + E[ident], plain mixture),
  * the pairwise identification-cost breakdown (findings 14, 15),
  * the trained gated student: approximation term, population CE excess E[KL(w||q)] (finding 09),
    the effect of zeroing the 'structural-zero' parameters and of odd symmetrisation (finding 10),
    the P1 / P1b bounds (new propositions),
  * the trained 136-parameter linear model (finding 08) by Monte Carlo.
Independent code (ck_lib); the saved trained student is read from original/artifacts/trained_model.npz
as data.  Run: python ck2_bayes_mc.py   (~1-2 min on 2 BLAS threads, < 1 GB)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

import ck_lib as c

ROOT = Path(__file__).resolve().parents[3]
SEED = int(os.environ.get("CK_SEED", 97531))
N_PER = int(os.environ.get("CK_NPER", 400_000))
N_PLAIN = int(os.environ.get("CK_NPLAIN", 700_000))
CHUNK = 50_000
L, M, K = c.L, c.M, c.K
PAIRS = list(combinations(range(K), 2))

mix = c.Mix(c.all_sigmas())
CF = mix.closed_forms()
R_OR = CF["R_oracle"]
saved = np.load(ROOT / "original/artifacts/trained_model.npz")
WG = saved["gate"]                     # (153, 7), raw-feature coefficients
EXP = saved["experts"]                 # (7, 17, 8): row 0 intercept, rows 1..16 slopes
LIN = saved["linear"]                  # (17, 8)
BHAT = EXP[:, 0, :]                    # (7, 8)
AHAT_T = EXP[:, 1:, :]                 # (7, 16, 8)

STATS = (["trV", "within", "ident", "sqerr_bayes", "sqerr_oracle", "sqerr_gated", "apx_gated", "KL_w_q",
          "apx_gate_lin0", "apx_int0", "apx_both0", "apx_odd", "apx_exactgate_trainedexp",
          "apx_trainedgate_exactexp", "P1b_l1bound", "P1b_klbound", "P1b_holds",
          "sqerr_lin_trained", "apx_lin_trained", "d_both0_minus_gated", "d_odd_minus_gated",
          "d_sqerr_minus_trV"] + [f"pair_{a}_{b}" for a, b in PAIRS] + [f"w_{j}" for j in range(K)])
IDX = {s: i for i, s in enumerate(STATS)}


def chunk_stats(X, Y, z):
    n = len(X)
    out = np.empty((n, len(STATS)))
    p = mix.predict(X)
    w, E, m = p["w"], p["E"], p["m"]
    out[:, IDX["trV"]] = p["within"] + p["ident"]
    out[:, IDX["within"]] = p["within"]
    out[:, IDX["ident"]] = p["ident"]
    out[:, IDX["sqerr_bayes"]] = ((Y - m) ** 2).sum(1) / M
    out[:, IDX["sqerr_oracle"]] = ((Y - E[np.arange(n), z]) ** 2).sum(1) / M
    # trained gated student
    F = c.quad_features(X)
    lg = F @ WG
    linpart = X @ WG[1:1 + L]
    q = c.softmax(lg)
    q0 = c.softmax(lg - linpart)                       # linear gate rows set to 0
    qm = c.softmax(lg - 2 * linpart)                   # gate evaluated at -x
    slope = np.einsum("ni,kih->nkh", X, AHAT_T)        # A_k x (trained)
    g = np.einsum("nk,nkh->nh", q, slope + BHAT[None])
    g_gate0 = np.einsum("nk,nkh->nh", q0, slope + BHAT[None])
    g_int0 = np.einsum("nk,nkh->nh", q, slope)
    g_both0 = np.einsum("nk,nkh->nh", q0, slope)
    g_minus = np.einsum("nk,nkh->nh", qm, BHAT[None] - slope)
    g_odd = 0.5 * (g - g_minus)
    g_eg = np.einsum("nk,nkh->nh", w, slope + BHAT[None])
    g_ee = np.einsum("nk,nkh->nh", q, E)
    apx = lambda gg: ((gg - m) ** 2).sum(1) / M
    out[:, IDX["sqerr_gated"]] = ((Y - g) ** 2).sum(1) / M
    out[:, IDX["apx_gated"]] = apx(g)
    lgw = mix.logits(X)
    lw = lgw - logsumexp(lgw, axis=1, keepdims=True)          # log w (stable)
    lq = lg - logsumexp(lg, axis=1, keepdims=True)            # log q (stable)
    kl = (w * (lw - lq)).sum(1)
    out[:, IDX["KL_w_q"]] = kl
    out[:, IDX["apx_gate_lin0"]] = apx(g_gate0)
    out[:, IDX["apx_int0"]] = apx(g_int0)
    out[:, IDX["apx_both0"]] = apx(g_both0)
    out[:, IDX["apx_odd"]] = apx(g_odd)
    out[:, IDX["apx_exactgate_trainedexp"]] = apx(g_eg)
    out[:, IDX["apx_trainedgate_exactexp"]] = apx(g_ee)
    spread = (((E - m[:, None, :]) ** 2).sum(-1)).max(1) / M          # max_k ||m_k - m||^2 / M
    l1 = np.abs(q - w).sum(1)
    out[:, IDX["P1b_l1bound"]] = l1 ** 2 * spread
    out[:, IDX["P1b_klbound"]] = 2 * kl * spread
    # mathematically exact inequalities; tolerance 1e-13 absorbs round-off in KL = sum w (log w - log q),
    # which can come out ~ -1e-14 when w and q are both numerically one-hot
    out[:, IDX["P1b_holds"]] = ((out[:, IDX["apx_trainedgate_exactexp"]] <= out[:, IDX["P1b_l1bound"]] + 1e-13)
                                & (l1 ** 2 <= 2 * kl + 1e-13))
    glin = LIN[0] + X @ LIN[1:]
    out[:, IDX["sqerr_lin_trained"]] = ((Y - glin) ** 2).sum(1) / M
    out[:, IDX["apx_lin_trained"]] = apx(glin)
    out[:, IDX["d_both0_minus_gated"]] = out[:, IDX["apx_both0"]] - out[:, IDX["apx_gated"]]
    out[:, IDX["d_odd_minus_gated"]] = out[:, IDX["apx_odd"]] - out[:, IDX["apx_gated"]]
    out[:, IDX["d_sqerr_minus_trV"]] = out[:, IDX["sqerr_bayes"]] - out[:, IDX["trV"]]
    for a, b in PAIRS:
        out[:, IDX[f"pair_{a}_{b}"]] = w[:, a] * w[:, b] * ((E[:, a] - E[:, b]) ** 2).sum(1) / M
    out[:, IDX["w_0"]:IDX["w_0"] + K] = w
    return out


def main():
    t0 = time.time()
    ss = np.random.SeedSequence(SEED)
    strat_seeds = ss.spawn(K + 1)
    s1 = np.zeros((K, len(STATS)))
    s2 = np.zeros((K, len(STATS)))
    for k, nm in enumerate(c.NAMES):
        rng = np.random.default_rng(strat_seeds[k])
        done = 0
        while done < N_PER:
            n = min(CHUNK, N_PER - done)
            Xf = c.simulate(nm, n, rng)
            st = chunk_stats(Xf[:, :L], Xf[:, L:], np.full(n, k))
            s1[k] += st.sum(0)
            s2[k] += (st ** 2).sum(0)
            done += n
        print(f"   ... stratum {nm} done ({time.time() - t0:.0f}s)", flush=True)
    mean_k = s1 / N_PER
    var_k = s2 / N_PER - mean_k ** 2
    var_k *= N_PER / (N_PER - 1)
    pi = c.PI
    est = lambda s: (float(pi @ mean_k[:, IDX[s]]), float(np.sqrt((pi ** 2 * var_k[:, IDX[s]] / N_PER).sum())))

    # plain mixture sampling (independent stream)
    rng = np.random.default_rng(strat_seeds[K])
    pl = []
    done = 0
    while done < N_PLAIN:
        n = min(CHUNK, N_PLAIN - done)
        z = rng.choice(K, size=n, p=pi)
        Xf = np.empty((n, L + M))
        for k, nm in enumerate(c.NAMES):
            rows = np.flatnonzero(z == k)
            if len(rows):
                Xf[rows] = c.simulate(nm, len(rows), rng)
        st = chunk_stats(Xf[:, :L], Xf[:, L:], z)
        pl.append(st[:, [IDX["trV"], IDX["ident"], IDX["sqerr_bayes"]]])
        done += n
    pl = np.concatenate(pl)

    print("=" * 96)
    print(f"CK2  R_Bayes with fresh histories: stratified {K} x {N_PER} = {K * N_PER} + plain {N_PLAIN}; seed {SEED}")
    print("=" * 96)
    rb_s, se_s = est("trV")
    id_m, id_se = est("ident")
    rb_cv = R_OR + id_m
    print(f"   R_oracle (closed form)                        = {R_OR:.6f}")
    print(f"   R_Bayes stratified E[trV]/M                   = {rb_s:.6f} +- {se_s:.6f}")
    print(f"   R_Bayes control variate R_oracle + E[ident]   = {rb_cv:.6f} +- {id_se:.6f}")
    pm, psd = pl[:, 0].mean(), pl[:, 0].std(ddof=1)
    print(f"   R_Bayes plain E[trV]/M                        = {pm:.6f} +- {psd / np.sqrt(len(pl)):.6f}"
          f"   (per-history SD {psd:.4f}; implied SE at n=20000: {psd / np.sqrt(20000):.5f})")
    idsd_plain = pl[:, 1].std(ddof=1)
    print(f"   per-history SD of ident (plain sample) = {idsd_plain:.4f}; variance ratio trV/ident = {(psd / idsd_plain) ** 2:.1f};"
          f" CV SE at n=20000: {idsd_plain / np.sqrt(20000):.5f}")
    sq, sqse = est("sqerr_bayes")
    dd, ddse = est("d_sqerr_minus_trV")
    print(f"   realized E||y - m||^2/M (stratified)          = {sq:.6f} +- {sqse:.6f}; paired sqerr - trV = {dd:+.2e} +- {ddse:.2e}")
    w_m, w_se = est("within")
    print(f"   within part E[sum w_k trS_k]/M                = {w_m:.6f} +- {w_se:.6f} (closed form {R_OR:.6f}, z = {(w_m - R_OR) / w_se:+.2f})")
    for lab, val, sev in (("doc history-integral estimate", 0.6099048003969645, 0.002451525101295453),
                          ("doc Bayes test MSE", 0.6023532811101708, 0.004722481997609036)):
        print(f"   {lab:30s} {val:.6f} +- {sev:.6f}: minus R_Bayes(CV) = {val - rb_cv:+.6f}, z = {(val - rb_cv) / sev:+.2f}")
    print(f"   verifier's R_Bayes 0.608656 +- 0.000021 vs this run {rb_cv:.6f} +- {id_se:.6f}: "
          f"z = {(rb_cv - 0.608656) / np.hypot(id_se, 0.000021):+.2f}")
    print(f"   identification cost = {id_m:.6f} +- {id_se:.6f}  ({id_m / rb_cv:.1%} of R_Bayes; "
          f"{id_m / (CF['R_lin'] - R_OR):.1%} of R_lin - R_oracle)")

    print("\n   pairwise identification cost E[w_k w_j ||m_k - m_j||^2]/M (sorted):")
    rows = []
    for a, b in PAIRS:
        v, s = est(f"pair_{a}_{b}")
        rows.append((v, s, a, b))
    rows.sort(reverse=True)
    tot = sum(r[0] for r in rows)
    cum = 0.0
    for v, s, a, b in rows[:8]:
        cum += v
        print(f"     {c.NAMES[a]:15s}-{c.NAMES[b]:15s} {v:.6f} +- {s:.6f}  share {v / tot:6.1%}  cum {cum / tot:6.1%}")
    print(f"     sum of 21 pairs = {tot:.6f}  (ident = {id_m:.6f}; |diff| = {abs(tot - id_m):.1e})")
    print("   per-stratum E[ident | Z=k] (+- SE) and E[trV/M | Z=k]:")
    for k, nm in enumerate(c.NAMES):
        print(f"     {nm:15s} ident {mean_k[k, IDX['ident']]:.5f} +- {np.sqrt(var_k[k, IDX['ident']] / N_PER):.5f}"
              f"   trV {mean_k[k, IDX['trV']]:.5f} +- {np.sqrt(var_k[k, IDX['trV']] / N_PER):.5f}")
    print("   confusion E[w_j | Z=k] (rows k):")
    for k, nm in enumerate(c.NAMES):
        print(f"     {nm:15s} " + " ".join(f"{v:.3f}" for v in mean_k[k, IDX['w_0']:IDX['w_0'] + K]))

    print("\n" + "=" * 96)
    print("CK2  trained students (saved coefficients) on the same fresh histories")
    print("=" * 96)
    for s in ("apx_gated", "apx_gate_lin0", "apx_int0", "apx_both0", "apx_odd",
              "apx_exactgate_trainedexp", "apx_trainedgate_exactexp", "KL_w_q"):
        v, e = est(s)
        print(f"   {s:28s} = {v:.6f} +- {e:.6f}")
    a0, a0se = est("apx_gated")
    for s in ("d_both0_minus_gated", "d_odd_minus_gated"):
        v, e = est(s)
        print(f"   paired {s:24s} = {v:+.3e} +- {e:.1e}  ({v / a0:+.1%} of the approximation term;"
              f" {v / (rb_cv + a0):+.3%} of the student's population risk)")
    rg = rb_cv + a0
    print(f"   R(gated) = R_Bayes + apx = {rg:.6f}; realized {est('sqerr_gated')[0]:.6f} +- {est('sqerr_gated')[1]:.6f};"
          f" share of (R_lin - R_Bayes) closed = {(CF['R_lin'] - rg) / (CF['R_lin'] - rb_cv):.4f}")
    print(f"   gate rows: linear-row RMS {np.sqrt((WG[1:17] ** 2).mean()):.3f} (max {np.abs(WG[1:17]).max():.3f}); "
          f"quadratic-row RMS {np.sqrt((WG[17:] ** 2).mean()):.3f}; max |b_hat| {np.abs(BHAT).max():.3f}; "
          f"max_row |sum_k W| = {np.abs(WG.sum(1)).max():.1e}")
    # P1 certificate (closed form) for exact gate + trained experts, zero means:
    cert = sum(c.PI[k] * ((BHAT[k] ** 2).sum() + np.trace((AHAT_T[k].T - mix.A[k]) @ mix.C[k] @ (AHAT_T[k].T - mix.A[k]).T))
               for k in range(K)) / M
    print(f"   P1 certificate (closed form) {cert:.6f} >= MC apx(exact gate + trained experts) {est('apx_exactgate_trainedexp')[0]:.6f}")
    print(f"   P1b: E apx(trained gate + exact experts) {est('apx_trainedgate_exactexp')[0]:.6f} <= E l1-bound "
          f"{est('P1b_l1bound')[0]:.6f} <= E KL-bound {est('P1b_klbound')[0]:.6f}; pointwise holds on all (abs tol 1e-13 for KL round-off): "
          f"{bool(np.all(mean_k[:, IDX['P1b_holds']] == 1.0))}")
    sl, sle = est("sqerr_lin_trained")
    al, ale = est("apx_lin_trained")
    print(f"   trained linear: MC risk {sl:.6f} +- {sle:.6f} vs 7.1 closed form 0.774608281 (z = {(sl - 0.774608281) / sle:+.2f});"
          f" apx {al:.6f} +- {ale:.6f} vs R(g_hat) - R_Bayes = {0.774608281 - rb_cv:.6f}")
    print(f"\n   elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
