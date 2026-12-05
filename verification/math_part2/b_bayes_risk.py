"""Part B2-B5 (+ A6 prototype-specific counts): independent Bayes predictor, closed-form risks
at full precision, R_Bayes with >= 1M fresh histories, identification-cost breakdown,
positive-definiteness margins, jitter sensitivity, and exact parameter counts.

Independence: covariances come from mechanisms.py (generative definitions), the predictor
from gmix.py (own code), histories from the generative simulator mechanisms.simulate.
The prototype module is imported ONLY in the final comparison section.

Run:  python b_bayes_risk.py     (seeds fixed; ~2-4 min on 2 threads, < 2 GB RAM)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import mpmath as mp
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import mechanisms as mech  # noqa: E402
from gmix import GaussMixForecaster, quad_features, softmax_rows  # noqa: E402

L, M, K = mech.L_HIST, mech.M_FUT, len(mech.NAMES)
PI = np.full(K, 1.0 / K)
N_PER_MECH = int(os.environ.get("MP2_NPER", 600_000))   # stratified: 7 x 600k = 4.2M fresh histories
N_PLAIN = int(os.environ.get("MP2_NPLAIN", 1_000_000))   # plain mixture sampling, independent stream
CHUNK = 100_000
SEED = 20261206
REPORTED = dict(R_0=1.0493333334333332, R_lin=0.7739203192753175, R_oracle=0.5883205228602485,
                R_Bayes_integral=0.6099048003969645, R_Bayes_integral_se=0.002451525101295453,
                bayes_test_mse=0.6023532811101708, bayes_test_se=0.004722481997609036,
                gated_test_mse=0.6061627454335415, gated_test_se=0.004766555407863405,
                trained_linear_risk=0.7746082813085876, trained_linear_excess=0.0006879620332701299,
                approx_gated=0.0040814775314293355, approx_linear=0.1687680258056387,
                oracle_test_mse=0.582481638287965, oracle_test_se=0.004604934494428364)


def hdr(s):
    print("\n" + "=" * 90 + "\n" + s + "\n" + "=" * 90)


def build_model(noise=mech.NOISE, jitter=mech.JITTER):
    Sig = np.stack([mech.covariance(n, noise=noise, jitter=jitter) for n in mech.NAMES])
    return GaussMixForecaster(PI, np.zeros((K, L + M)), Sig, L)


# ------------------------------------------------------------------------------------------
def closed_forms_mp(dps=50):
    """R_0, R_lin, R_oracle with mpmath at `dps` digits, matrices built from the definitions."""
    mp.mp.dps = dps
    t = [mp.mpf(v) for v in range(-15, 9)]
    n = len(t)
    noise = mp.mpf("0.1") + mp.mpf("1e-10")
    w = 2 * mp.pi / 8

    def kern(name, a, b):
        d = a - b
        if name == "white":
            return mp.mpf(1) if a == b else mp.mpf(0)
        if name == "AR_positive_OU":
            return mp.mpf("0.85") ** abs(d)
        if name == "AR_negative":
            return mp.mpf("-0.85") ** int(abs(d))
        if name == "periodic":
            return mp.cos(w * d)
        if name == "local_periodic":
            return mp.cos(w * d) * mp.exp(-d ** 2 / (2 * 144))
        if name == "RBF":
            return mp.exp(-d ** 2 / (2 * 9))
        if name == "linear_trend":
            return mp.mpf("0.6") + mp.mpf("0.4") * (a / 15) * (b / 15)
        raise KeyError(name)

    covs = []
    for name in mech.NAMES:
        S = mp.matrix(n, n)
        for i in range(n):
            for j in range(n):
                S[i, j] = kern(name, t[i], t[j]) + (noise if i == j else 0)
        covs.append(S)

    def blocks(S):
        C = S[0:L, 0:L]
        B = S[L:n, 0:L]
        D = S[L:n, L:n]
        return C, B, D

    def tr(A):
        return mp.fsum(A[i, i] for i in range(A.rows))

    trS = []
    for S in covs:
        C, B, D = blocks(S)
        trS.append(tr(D - B * mp.inverse(C) * B.T))
    R_oracle = mp.fsum(trS) / (K * M)
    Sbar = covs[0] * 0
    for S in covs:
        Sbar += S
    Sbar /= K
    C, B, D = blocks(Sbar)
    Cinv = mp.inverse(C)
    R_lin = tr(D - B * Cinv * B.T) / M
    R_0 = tr(D) / M
    return dict(R_0=R_0, R_lin=R_lin, R_oracle=R_oracle, trS=[s / M for s in trS], Cbar=C, Bbar=B, Cinv=Cinv)


# ------------------------------------------------------------------------------------------
def pd_margins(model, label):
    print(f"-- {label}")
    print(f"   {'mechanism':15s} {'lmin(C)':>10s} {'lmax(C)':>9s} {'cond(C)':>10s} {'lmin(S)':>9s} "
          f"{'lmax(S)':>8s} {'cond(S)':>9s} {'lmin(Sigma)':>12s} {'tr S/M':>8s}")
    for k, name in enumerate(mech.NAMES):
        ec = np.linalg.eigvalsh(model.C[k])
        es = np.linalg.eigvalsh(model.S[k])
        eS = np.linalg.eigvalsh(model.Sigma[k])
        print(f"   {name:15s} {ec[0]:10.3e} {ec[-1]:9.3f} {ec[-1] / ec[0]:10.3e} {es[0]:9.4f} {es[-1]:8.4f} "
              f"{es[-1] / es[0]:9.2f} {eS[0]:12.3e} {model.trS[k] / M:8.5f}")
    bl = model.best_linear()
    ec = np.linalg.eigvalsh(bl["Cbar"])
    Sl = bl["Dbar"] - bl["A"] @ bl["Bbar"].T
    es = np.linalg.eigvalsh(0.5 * (Sl + Sl.T))
    print(f"   {'mixture (bar)':15s} {ec[0]:10.3e} {ec[-1]:9.3f} {ec[-1] / ec[0]:10.3e} {es[0]:9.4f} {es[-1]:8.4f} "
          f"{es[-1] / es[0]:9.2f}")


# ------------------------------------------------------------------------------------------
def reduced_exact_predictor(model, X):
    """Exact Bayes mean with the redundant parameters removed (zero means, white as reference
    class, no gate linear terms, no expert intercepts, no white expert). Returns m(x), count."""
    iu = np.triu_indices(L)
    ref = mech.NAMES.index("white")
    others = [k for k in range(K) if k != ref]
    feats = np.column_stack((np.ones(len(X)), X[:, iu[0]] * X[:, iu[1]]))      # 1 + 136
    W = np.zeros((feats.shape[1], len(others)))
    for col, k in enumerate(others):
        W[0, col] = (np.log(PI[k]) - np.log(PI[ref]) - 0.5 * (model.logdetC[k] - model.logdetC[ref]))
        Q = -0.5 * (model.P[k] - model.P[ref])
        W[1:, col] = np.where(iu[0] == iu[1], Q[iu], 2 * Q[iu])
    logits = np.column_stack((np.zeros(len(X)), feats @ W))
    w = softmax_rows(logits)
    m = sum(w[:, 1 + col, None] * (X @ model.A[k].T) for col, k in enumerate(others))
    count = W.size + sum(model.A[k].size for k in others)
    return m, count, W


def structured_counts(model, X):
    print("-- exact ranks of the cross-covariances B_k (= rank of expert A_k = B_k C_k^-1):")
    ranks = {}
    for k, name in enumerate(mech.NAMES):
        sv = np.linalg.svd(model.B[k], compute_uv=False)
        r = int(np.sum(sv > 1e-10 * max(sv[0], 1e-300))) if sv[0] > 0 else 0
        ranks[name] = r
        print(f"   {name:15s} singular values of B_k: {np.array2string(sv[:4], precision=2)} ... "
              f"smallest {sv[-1]:.1e}; numerical rank (tol 1e-10 rel) = {r}")
    sig2 = mech.NOISE + mech.JITTER
    ref = mech.NAMES.index("white")
    alpha = 1 / sig2 - 1 / (1 + sig2)
    print(f"-- gate quadratic forms relative to white: P_k - P_white - alpha I, alpha = 1/s2 - 1/(1+s2) = {alpha:.6f}")
    gate_rank = {}
    for k, name in enumerate(mech.NAMES):
        if k == ref:
            continue
        ev = np.linalg.eigvalsh(model.P[k] - model.P[ref] - alpha * np.eye(L))
        r = int(np.sum(np.abs(ev) > 1e-9 * np.abs(ev).max()))
        gate_rank[name] = r
        print(f"   {name:15s} rank(P_k - P_white - alpha I) = {r:2d} (|eig| sorted top/3rd/min: "
              f"{np.sort(np.abs(ev))[::-1][[0, 2, -1]]})")
    # structured reconstruction: truncated SVD experts + (alpha I + low-rank) gates where exact
    iu = np.triu_indices(L)
    exp_count = 0
    A_struct = {}
    for k, name in enumerate(mech.NAMES):
        r = ranks[name]
        if r == 0:
            A_struct[k] = np.zeros((M, L))
            continue
        U, s, Vt = np.linalg.svd(model.A[k])
        A_struct[k] = (U[:, :r] * s[:r]) @ Vt[:r]
        exp_count += r * (M + L - r)
    gate_count = 0
    Pd = {}
    for k, name in enumerate(mech.NAMES):
        if k == ref:
            continue
        D = model.P[k] - model.P[ref]
        r = gate_rank[name]
        if r <= 2:
            ev, V = np.linalg.eigh(D - alpha * np.eye(L))
            idx = np.argsort(np.abs(ev))[::-1][:r]
            Pd[k] = alpha * np.eye(L) + (V[:, idx] * ev[idx]) @ V[:, idx].T
            gate_count += 1 + 1 + (r * L - r * (r - 1) // 2)      # const + alpha + rank-r symmetric
        else:
            Pd[k] = D
            gate_count += 1 + L * (L + 1) // 2
    logits = np.zeros((len(X), K))
    for k in range(K):
        if k == ref:
            continue
        c = np.log(PI[k]) - np.log(PI[ref]) - 0.5 * (model.logdetC[k] - model.logdetC[ref])
        logits[:, k] = c - 0.5 * np.einsum("ni,ij,nj->n", X, Pd[k], X)
    w = softmax_rows(logits)
    m = sum(w[:, k, None] * (X @ A_struct[k].T) for k in range(K))
    return m, exp_count, gate_count, ranks, gate_rank


# ------------------------------------------------------------------------------------------
def student_predictions(X, saved):
    aug = np.column_stack((np.ones(len(X)), X))
    lin = aug @ saved["linear"]
    feats, _ = quad_features(X)
    wq = softmax_rows(feats @ saved["gate"])
    ex = np.einsum("ni,kih->nkh", aug, saved["experts"])
    gated = np.einsum("nk,nkh->nh", wq, ex)
    return lin, gated


PAIRS = list(combinations(range(K), 2))
COLS = (["trV", "within", "ident", "sqerr_bayes", "sqerr_oracle", "sqerr_zero", "sqerr_lin_an",
         "sqerr_lin_tr", "sqerr_gated", "apx_lin_an", "apx_lin_tr", "apx_gated", "trV+apx_gated",
         "trV+apx_lin_tr", "sqerr_bayes-trV"]
        + [f"pair_{a}_{b}" for a, b in PAIRS] + [f"w_{j}" for j in range(K)])
CI = {c: i for i, c in enumerate(COLS)}


def chunk_quantities(model, Xw, z, bl, saved):
    x, y = Xw[:, :L], Xw[:, L:]
    trV, within, ident, w, E, m = model.risk_terms(x)
    n = len(x)
    Q = np.empty((n, len(COLS)))
    Q[:, CI["trV"]] = trV
    Q[:, CI["within"]] = within
    Q[:, CI["ident"]] = ident
    Q[:, CI["sqerr_bayes"]] = ((y - m) ** 2).mean(1)
    Q[:, CI["sqerr_oracle"]] = ((y - E[np.arange(n), z]) ** 2).mean(1)
    Q[:, CI["sqerr_zero"]] = (y ** 2).mean(1)
    glin = x @ bl["A"].T + bl["b"]
    Q[:, CI["sqerr_lin_an"]] = ((y - glin) ** 2).mean(1)
    lin_tr, gated = student_predictions(x, saved)
    Q[:, CI["sqerr_lin_tr"]] = ((y - lin_tr) ** 2).mean(1)
    Q[:, CI["sqerr_gated"]] = ((y - gated) ** 2).mean(1)
    Q[:, CI["apx_lin_an"]] = ((glin - m) ** 2).mean(1)
    Q[:, CI["apx_lin_tr"]] = ((lin_tr - m) ** 2).mean(1)
    Q[:, CI["apx_gated"]] = ((gated - m) ** 2).mean(1)
    Q[:, CI["trV+apx_gated"]] = trV + Q[:, CI["apx_gated"]]
    Q[:, CI["trV+apx_lin_tr"]] = trV + Q[:, CI["apx_lin_tr"]]
    Q[:, CI["sqerr_bayes-trV"]] = Q[:, CI["sqerr_bayes"]] - trV
    for a, b in PAIRS:
        Q[:, CI[f"pair_{a}_{b}"]] = w[:, a] * w[:, b] * ((E[:, a] - E[:, b]) ** 2).sum(1) / M
    for j in range(K):
        Q[:, CI[f"w_{j}"]] = w[:, j]
    return Q


def main():
    np.set_printoptions(linewidth=160, precision=6, suppress=False)
    t_start = time.time()
    model = build_model()
    bl = model.best_linear()
    saved = dict(np.load(ROOT / "original" / "artifacts" / "trained_model.npz"))

    # ================================================================ B3 closed forms
    hdr("B3  closed-form risks: float64 (independent code) vs mpmath (50 digits) vs reported")
    mpres = closed_forms_mp(50)
    f64 = dict(R_0=bl["R_0"], R_lin=bl["R_lin"], R_oracle=model.R_oracle())
    for key in ("R_0", "R_lin", "R_oracle"):
        mpv = mpres[key]
        print(f"   {key:9s} mpmath {mp.nstr(mpv, 25):>28s}   float64 {f64[key]:.16f}   reported {REPORTED[key]:.16f}"
              f"   |f64-mp| {float(abs(f64[key] - mpv)):.1e}   |rep-mp| {float(abs(REPORTED[key] - mpv)):.1e}")
    print(f"   R_0 exact rational check: 787/750 + 1e-10 = {mp.nstr(mp.mpf(787) / 750 + mp.mpf('1e-10'), 25)}")
    print("   per-mechanism oracle risk tr(S_k)/M (mpmath): " +
          ", ".join(f"{n}={mp.nstr(v, 10)}" for n, v in zip(mech.NAMES, mpres["trS"])))
    # trained linear (saved coefficients) closed form, both float64 and mpmath
    Ahat = saved["linear"][1:].T
    bhat = saved["linear"][0]
    r_tr = model.affine_risk_formula(Ahat, bhat)
    r_tr_raw = model.affine_risk_raw_moments(Ahat, bhat)
    mp.mp.dps = 50
    Am = mp.matrix(Ahat.tolist())
    bm = mp.matrix(bhat.tolist())
    Alin_mp = mpres["Bbar"] * mpres["Cinv"]
    dA = Am - Alin_mp
    pen = (mp.fsum(bm[i] ** 2 for i in range(M))
           + mp.fsum((dA * mpres["Cbar"] * dA.T)[i, i] for i in range(M))) / M
    print(f"   trained linear (saved coefficients): formula 7.1 float64 {r_tr:.16f}; raw-moment route {r_tr_raw:.16f}; "
          f"mpmath {mp.nstr(mpres['R_lin'] + pen, 20)}; reported {REPORTED['trained_linear_risk']:.16f}")
    print(f"   finite-sample excess (mpmath) {mp.nstr(pen, 15)} vs reported {REPORTED['trained_linear_excess']:.15f}; "
          f"of which intercept ||b||^2/M = {bhat @ bhat / M:.3e} and slope term = {float(pen) - bhat @ bhat / M:.3e}")
    print(f"   certified relative gain 1 - R(g_hat)/R_0 = {1 - r_tr / bl['R_0']:.9f} (reported 0.261809134782622)")
    print(f"   identity R_0 - R_lin = tr(Bbar Cbar^-1 Bbar^T)/M: {bl['R_0'] - bl['R_lin']:.15f} vs {bl['gain']:.15f}")

    # ================================================================ B5 PD margins & jitter
    hdr("B5  positive-definiteness margins and the 1e-10 jitter")
    pd_margins(model, "prototype setting: noise 0.1 + jitter 1e-10 (all 24x24 Sigma_k >= 0.1 I by construction)")
    model_nj = build_model(jitter=0.0)
    bl_nj = model_nj.best_linear()
    print(f"   jitter removed: dR_0 = {bl['R_0'] - bl_nj['R_0']:.3e}, dR_lin = {bl['R_lin'] - bl_nj['R_lin']:.3e}, "
          f"dR_oracle = {model.R_oracle() - model_nj.R_oracle():.3e}")
    rng = np.random.default_rng([SEED, 5])
    Xh = np.vstack([mech.simulate(n, 30_000, rng)[:, :L] for n in mech.NAMES])
    m1, v1, w1, _ = model.predict(Xh)
    m2, v2, w2, _ = model_nj.predict(Xh)
    print(f"   on {len(Xh)} histories: max|dm| = {np.max(np.abs(m1 - m2)):.2e}, max|dV| = {np.max(np.abs(v1 - v2)):.2e}, "
          f"max|dw| = {np.max(np.abs(w1 - w2)):.2e}, mean d(trV/M) = {np.mean(v1 - v2):.3e}")
    pd_margins(build_model(noise=0.0, jitter=mech.JITTER),
               "counterfactual: measurement noise removed, jitter 1e-10 only (shows what guarantees PD)")

    # ================================================================ A6 parameter counts
    hdr("A6  parameter counts: doc model vs what the exact Bayes predictor needs (this zero-mean prototype)")
    n_feat = 1 + L + L * (L + 1) // 2
    print(f"   doc: features {n_feat}; gate {n_feat * K}; experts {K * (L + 1) * M}; total {n_feat * K + K * (L + 1) * M}")
    print(f"   exact gate linear terms P_k mu_k = 0 and expert intercepts b_k = 0 here: "
          f"max|b_k| = {np.max(np.abs(model.b)):.1e}; white expert max|A_white| = {np.max(np.abs(model.A[0])):.1e}")
    m_ref, _, _, _ = model.predict(Xh)
    m_red, count, Wred = reduced_exact_predictor(model, Xh)
    print(f"   reduced exact predictor (no linear gate terms, no intercepts, white = softmax reference, no white "
          f"expert): {count} parameters = 6 x 137 + 6 x 128; max|m_reduced - m_Bayes| = {np.max(np.abs(m_red - m_ref)):.2e}")
    print(f"   redundancy in 2023: 7x16 gate-linear = {7 * 16}, 7x8 intercepts = {7 * 8}, softmax shift "
          f"(one 137-row column) = 137, white expert = 128; total {7 * 16 + 7 * 8 + 137 + 128} -> {2023 - (112 + 56 + 137 + 128)}")
    m_st, exp_count, gate_count, ranks, gate_rank = structured_counts(model, Xh)
    print(f"   structured exact predictor (low-rank experts, alpha I + rank-2 gates where exact): experts "
          f"{exp_count}, gates {gate_count}, total {exp_count + gate_count}; max|m_struct - m_Bayes| = "
          f"{np.max(np.abs(m_st - m_ref)):.2e}")
    print("   kernel-family parametrization: pi (6 free) + noise var (1) + AR phis (2) + period (1) + RBF ell (1) "
          "+ LP ell (1) + trend variances (2) = 14 scalars determine the exact predictor")
    # Approximate compression with a closed-form certificate (new proposition P1 in the report):
    # replacing experts A_k by A~_k with the SAME exact gate costs
    #   E||g~ - m||^2/M <= sum_k pi_k tr[(A_k - A~_k)(C_k + mu_k mu_k^T)(A_k - A~_k)^T]/M   (Jensen + E[w_k f] = pi_k E[f|k]).
    print("   rank-r truncation of the RBF and local_periodic experts (gate exact): certificate vs actual excess risk")
    for r in (1, 2, 3, 4):
        bound = 0.0
        At = model.A.copy()
        for name in ("RBF", "local_periodic"):
            k = mech.NAMES.index(name)
            U, sv, Vt = np.linalg.svd(model.A[k])
            At[k] = (U[:, :r] * sv[:r]) @ Vt[:r]
            dA_ = model.A[k] - At[k]
            bound += PI[k] * np.trace(dA_ @ model.C[k] @ dA_.T) / M
        w_ = model.weights(Xh)
        g_t = np.einsum("nk,nkm->nm", w_, np.einsum("ni,kmi->nkm", Xh, At))
        act = ((g_t - m_ref) ** 2).mean(1)
        # Xh is stratified (30k per mechanism, pi uniform) so the plain mean is the mixture expectation
        print(f"     r={r}: params saved {2 * (128 - r * (M + L - r))}, certificate {bound:.2e}, actual "
              f"{act.mean():.2e} +- {act.std(ddof=1) / np.sqrt(len(act)):.1e}")
    # trained 2023-parameter student: zero-sum gauge, size of the theoretically-zero parameters
    G = saved["gate"]
    print(f"   trained gate: max_row |sum_k W[row,k]| = {np.max(np.abs(G.sum(1))):.1e} (iterates stay in the zero-sum "
          f"subspace, so 153 of 1071 gate parameters are pinned by the gauge; 918 effective)")
    lin_rows = G[1:1 + L]
    print(f"   trained gate linear rows (exact value 0): max|W| = {np.max(np.abs(lin_rows)):.3f}, RMS "
          f"{np.sqrt(np.mean(lin_rows ** 2)):.3f} (quadratic rows RMS {np.sqrt(np.mean(G[1 + L:] ** 2)):.3f}); "
          f"expert intercepts (exact 0): max|b| = {np.max(np.abs(saved['experts'][:, 0, :])):.3f}")
    probe = {"as trained": saved,
             "gate linear rows -> 0": {**saved, "gate": np.vstack([G[:1], 0 * lin_rows, G[1 + L:]])},
             "expert intercepts -> 0": {**saved, "experts": np.concatenate([0 * saved["experts"][:, :1], saved["experts"][:, 1:]], 1)},
             "both -> 0": {**saved, "gate": np.vstack([G[:1], 0 * lin_rows, G[1 + L:]]),
                           "experts": np.concatenate([0 * saved["experts"][:, :1], saved["experts"][:, 1:]], 1)}}
    base = None
    for lab, sv in probe.items():
        _, gq = student_predictions(Xh, sv)
        apx = ((gq - m_ref) ** 2).mean(1)
        if base is None:
            base = apx
            print(f"   approximation error E||g-m||^2/M on {len(Xh)} histories, {lab:24s}: {apx.mean():.6f}")
        else:
            d = apx - base
            print(f"   approximation error E||g-m||^2/M on {len(Xh)} histories, {lab:24s}: {apx.mean():.6f} "
                  f"(paired change {d.mean():+.2e} +- {d.std(ddof=1) / np.sqrt(len(d)):.1e})")

    # ================================================================ B4 R_Bayes Monte Carlo
    hdr(f"B4  R_Bayes = E_x[tr V(x)]/M with fresh generative histories: stratified {N_PER_MECH} per mechanism "
        f"({K * N_PER_MECH} total) + plain mixture {N_PLAIN}")
    root = np.random.SeedSequence(SEED)
    streams = root.spawn(K + 1)
    s1 = np.zeros((K, len(COLS)))
    s2 = np.zeros((K, len(COLS)))
    for k, name in enumerate(mech.NAMES):
        rng = np.random.default_rng(streams[k])
        for start in range(0, N_PER_MECH, CHUNK):
            Xw = mech.simulate(name, CHUNK, rng)
            Q = chunk_quantities(model, Xw, np.full(CHUNK, k), bl, saved)
            s1[k] += Q.sum(0)
            s2[k] += (Q ** 2).sum(0)
        print(f"   ... {name} done ({time.time() - t_start:.0f}s)")
    n_k = N_PER_MECH
    mean_k = s1 / n_k
    var_k = (s2 - n_k * mean_k ** 2) / (n_k - 1)
    est = PI @ mean_k
    se = np.sqrt((PI ** 2) @ (var_k / n_k))
    E = {c: (est[CI[c]], se[CI[c]]) for c in COLS}
    # plain mixture run
    rng = np.random.default_rng(streams[K])
    zs = rng.choice(K, size=N_PLAIN, p=PI)
    p1 = np.zeros(len(COLS))
    p2 = np.zeros(len(COLS))
    for k, name in enumerate(mech.NAMES):
        nk = int(np.sum(zs == k))
        for start in range(0, nk, CHUNK):
            nn = min(CHUNK, nk - start)
            Xw = mech.simulate(name, nn, rng)
            Q = chunk_quantities(model, Xw, np.full(nn, k), bl, saved)
            p1 += Q.sum(0)
            p2 += (Q ** 2).sum(0)
    pm = p1 / N_PLAIN
    pse = np.sqrt((p2 / N_PLAIN - pm ** 2) / (N_PLAIN - 1))
    Rb, Rb_se = E["trV"]
    print(f"\n   R_Bayes (stratified, E[trV]/M)       = {Rb:.6f} +- {Rb_se:.6f}")
    cv = model.R_oracle() + E["ident"][0]
    print(f"   R_Bayes (R_oracle exact + E[ident])  = {cv:.6f} +- {E['ident'][1]:.6f}")
    print(f"   R_Bayes (plain mixture, E[trV]/M)    = {pm[CI['trV']]:.6f} +- {pse[CI['trV']]:.6f}  "
          f"(realized E||y-m||^2/M: {pm[CI['sqerr_bayes']]:.6f} +- {pse[CI['sqerr_bayes']]:.6f})")
    print(f"   realized squared error of Bayes mean (stratified) = {E['sqerr_bayes'][0]:.6f} +- {E['sqerr_bayes'][1]:.6f}; "
          f"paired E[sqerr - trV/M] = {E['sqerr_bayes-trV'][0]:+.2e} +- {E['sqerr_bayes-trV'][1]:.2e}")
    print(f"   within part E[sum_k w_k trS_k]/M = {E['within'][0]:.6f} +- {E['within'][1]:.6f} (exact R_oracle {model.R_oracle():.6f})")
    sd_plain = pse[CI['trV']] * np.sqrt(N_PLAIN)
    sd_strat = Rb_se * np.sqrt(K * N_PER_MECH)
    sd_cv = E['ident'][1] * np.sqrt(K * N_PER_MECH)
    print(f"   per-history SD of the estimators: plain trV/M {sd_plain:.4f}; stratified trV/M {sd_strat:.4f}; "
          f"stratified control variate (R_oracle + ident) {sd_cv:.4f}  -> variance ratio plain/CV = {(sd_plain / sd_cv) ** 2:.0f}; "
          f"implied SE at n=20000: {sd_plain / np.sqrt(20000):.5f} / {sd_strat / np.sqrt(20000):.5f} / {sd_cv / np.sqrt(20000):.5f}")
    for lab, val, sev in (("reported history-integral estimate", REPORTED["R_Bayes_integral"], REPORTED["R_Bayes_integral_se"]),
                          ("reported Bayes test MSE", REPORTED["bayes_test_mse"], REPORTED["bayes_test_se"])):
        z = (val - Rb) / np.sqrt(sev ** 2 + Rb_se ** 2)
        print(f"   {lab:36s} {val:.6f} +- {sev:.6f}: difference {val - Rb:+.6f}, z = {z:+.2f}")
    print(f"   identification cost R_Bayes - R_oracle = {E['ident'][0]:.6f} +- {E['ident'][1]:.6f} "
          f"({E['ident'][0] / Rb:.1%} of R_Bayes; {E['ident'][0] / (bl['R_lin'] - model.R_oracle()):.1%} of R_lin - R_oracle)")
    print(f"   chain: R_oracle {model.R_oracle():.6f} <= R_Bayes {Rb:.6f} <= R_lin {bl['R_lin']:.6f} <= R_0 {bl['R_0']:.6f}")

    print("\n   pairwise identification cost  E[w_k w_j ||m_k - m_j||^2]/M  (sum over pairs = identification cost):")
    rows = []
    for a, b in PAIRS:
        v, s = E[f"pair_{a}_{b}"]
        rows.append((v, s, a, b))
    rows.sort(reverse=True)
    tot = sum(r[0] for r in rows)
    cum = 0.0
    for v, s, a, b in rows:
        cum += v
        print(f"     {mech.NAMES[a]:15s} - {mech.NAMES[b]:15s} {v:.6f} +- {s:.6f}  share {v / tot:6.1%}  cum {cum / tot:6.1%}")
    print(f"     sum of pairs = {tot:.6f} (ident column {E['ident'][0]:.6f})")

    print("\n   per-true-mechanism decomposition (conditional on Z=k; stratified samples):")
    print(f"     {'Z=k':15s} {'E[trV]/M':>9s} {'tr S_k/M':>9s} {'ident':>8s} {'sqerr_or':>9s} {'bayes':>8s} {'gated':>8s} {'lin_an':>8s}   E[w_j | Z=k] (confusion row)")
    for k, name in enumerate(mech.NAMES):
        conf = mean_k[k, [CI[f"w_{j}"] for j in range(K)]]
        print(f"     {name:15s} {mean_k[k, CI['trV']]:9.5f} {model.trS[k] / M:9.5f} {mean_k[k, CI['ident']]:8.5f} "
              f"{mean_k[k, CI['sqerr_oracle']]:9.5f} {mean_k[k, CI['sqerr_bayes']]:8.5f} {mean_k[k, CI['sqerr_gated']]:8.5f} "
              f"{mean_k[k, CI['sqerr_lin_an']]:8.5f}   {np.array2string(conf, precision=3, suppress_small=True)}")
    real_cols = [CI[c] for c in ("sqerr_oracle", "sqerr_bayes", "sqerr_gated", "sqerr_lin_an")]
    max_se = np.max(np.sqrt(var_k[:, real_cols] / n_k))
    max_se_trv = np.max(np.sqrt(var_k[:, [CI["trV"], CI["ident"]]] / n_k))
    print(f"     (E[trV]/M is the posterior-expected loss; 'bayes','gated','lin_an','sqerr_or' are realized MSEs given Z=k; "
          f"max SE of realized entries {max_se:.4f}, of E[trV]/M and ident entries {max_se_trv:.5f})")

    print("\n   other predictors on the same fresh histories (population estimates, stratified):")
    for c, lab, ref in (("sqerr_zero", "zero-mean baseline (R_0)", bl["R_0"]),
                        ("sqerr_lin_an", "analytic best linear (R_lin)", bl["R_lin"]),
                        ("sqerr_oracle", "ID oracle (R_oracle)", model.R_oracle()),
                        ("sqerr_lin_tr", "trained linear (exact via 7.1)", r_tr)):
        v, s = E[c]
        print(f"     {lab:32s} MC {v:.6f} +- {s:.6f} vs closed form {ref:.6f}  z = {(v - ref) / s:+.2f}")
    v, s = E["trV+apx_gated"]
    v2, s2_ = E["sqerr_gated"]
    print(f"     trained gated student R(g) = R_Bayes + E||g-m||^2/M = {v:.6f} +- {s:.6f};  realized {v2:.6f} +- {s2_:.6f};"
          f"  reported test MSE {REPORTED['gated_test_mse']:.6f} +- {REPORTED['gated_test_se']:.6f}")
    r_g = cv + E["apx_gated"][0]
    print(f"     R(gated) via control-variate R_Bayes + approximation term = {r_g:.6f}; share of the gap R_lin - R_Bayes "
          f"closed by the trained gated student: {(bl['R_lin'] - r_g) / (bl['R_lin'] - cv):.4f}  "
          f"(R_lin - R_Bayes = {bl['R_lin'] - cv:.6f}; gated excess over Bayes = {E['apx_gated'][0]:.6f})")
    print(f"     approximation term E||g-m||^2/M: gated {E['apx_gated'][0]:.6f} +- {E['apx_gated'][1]:.6f} "
          f"(reported on test set {REPORTED['approx_gated']:.6f}); trained linear {E['apx_lin_tr'][0]:.6f} +- "
          f"{E['apx_lin_tr'][1]:.6f} (reported {REPORTED['approx_linear']:.6f}; closed form R(g_hat) - R_Bayes = "
          f"{r_tr - Rb:.6f} +- {Rb_se:.6f}); analytic linear {E['apx_lin_an'][0]:.6f} (R_lin - R_Bayes = {bl['R_lin'] - Rb:.6f})")

    # ================================================================ B2 + final prototype comparison
    hdr("B2  comparison with the PROTOTYPE (imported only now)")
    sys.path.insert(0, str(ROOT / "original"))
    import closed_form_pipeline as proto
    bank = proto.pattern_bank(16, 8)
    for key, mine in (("covariance", model.Sigma), ("C", model.C), ("A", model.A), ("S", model.S),
                      ("precision", model.P)):
        diff = max(np.max(np.abs(item[key] - mine[k])) for k, item in enumerate(bank))
        print(f"   max |{key}_proto - {key}_indep| over 7 mechanisms = {diff:.2e}")
    print(f"   max |logdet_proto - logdet_indep| = {max(abs(item['logdet'] - model.logdetC[k]) for k, item in enumerate(bank)):.2e}")
    print(f"   saved trained_model.npz covariance vs independent: {np.max(np.abs(saved['covariance'] - model.Sigma)):.2e}")
    rng = np.random.default_rng([SEED, 9])
    Xs = np.vstack([mech.simulate(n, 30_000, rng)[:, :L] for n in mech.NAMES])
    Xs = np.vstack([Xs, 3.0 * rng.standard_normal((10_000, L))])     # plus off-distribution inputs
    mp_, vp_, wp_, ep_ = proto.bayes_prediction(Xs, bank, PI)
    mi, vi, wi, ei = model.predict(Xs)
    print(f"   bayes_prediction on {len(Xs)} shared histories (incl. 10k off-distribution): max|dm| = "
          f"{np.max(np.abs(mp_ - mi)):.2e}, max|dV| = {np.max(np.abs(vp_ - vi)):.2e}, max|dw| = "
          f"{np.max(np.abs(wp_ - wi)):.2e}, max|d experts| = {np.max(np.abs(ep_ - ei)):.2e}")
    triu = np.triu_indices(L)
    Wp = proto.exact_gate_coefficients(bank, PI, L, triu)
    feats, _ = quad_features(Xs)
    print(f"   prototype exact_gate_coefficients (mu=0 special case) vs independent posterior on the same inputs: "
          f"max|dw| = {np.max(np.abs(softmax_rows(feats @ Wp) - wi)):.2e}")
    seed_train, seed_test, _ = np.random.SeedSequence(20261204).spawn(3)
    test, labels = proto.sample(bank, PI, 20000, np.random.default_rng(seed_test))
    Xt, Yt = test[:, :L], test[:, L:]
    mt, vt, _, _ = model.predict(Xt)
    loss = ((Yt - mt) ** 2).mean(1)
    print(f"   prototype test set (regenerated with its own sampler, seed 20261204): independent Bayes predictor "
          f"MSE {loss.mean():.16f} (reported {REPORTED['bayes_test_mse']:.16f}); history-integral "
          f"{vt.mean():.16f} (reported {REPORTED['R_Bayes_integral']:.16f})")
    print(f"   that test set's own sampling error: its integral estimate deviates from the 4.2M value by "
          f"{vt.mean() - Rb:+.6f} = {(vt.mean() - Rb) / REPORTED['R_Bayes_integral_se']:+.2f} of its reported SE; "
          f"its MSE by {loss.mean() - Rb:+.6f} = {(loss.mean() - Rb) / REPORTED['bayes_test_se']:+.2f} SE")
    import resource
    print(f"\nTotal elapsed {time.time() - t_start:.0f}s; peak RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB; "
          f"machine: {os.cpu_count()} logical CPUs visible, BLAS threads {os.environ.get('OPENBLAS_NUM_THREADS')}")


if __name__ == "__main__":
    main()
