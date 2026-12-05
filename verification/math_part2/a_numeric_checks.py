"""Part A: numeric checks of Part 2 sections 3-8.3 on random NONZERO-mean instances.

K=4 mechanisms, L=5, M=3, random SPD covariances, random nonzero means, random pi.
Every Monte Carlo check prints estimate, standard error (SE) and z-score.
Deterministic identities print max absolute deviations.

Run:  python a_numeric_checks.py   (seeds fixed; ~1-2 min on 2 threads)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
from pathlib import Path

import numpy as np
from scipy.stats import multivariate_normal
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gmix import (GaussMixForecaster, quad_features, exact_gate_general,  # noqa: E402
                  softmax_rows, mse_se)

K, L, M = 4, 5, 3
N_MC = 2_000_000
INSTANCE_SEEDS = (101, 202, 303)


def random_instance(rng, K=K, L=L, M=M, mean_scale=1.0):
    d = L + M
    pi = rng.dirichlet(2.0 * np.ones(K))
    mu = rng.normal(scale=mean_scale, size=(K, d))
    Sig = []
    for _ in range(K):
        G = rng.normal(size=(d, d))
        S = G @ G.T / d + 0.3 * np.eye(d)
        Sig.append(S * rng.uniform(0.5, 2.0))
    return pi, mu, np.array(Sig)


def zstat(est, se, target):
    return (est - target) / se


def post_strat(values, Z, pi):
    """Post-stratified mean sum_k pi_k mean(values | Z=k) and its SE (removes the
    sampling noise of the mechanism counts)."""
    est, var = 0.0, 0.0
    for k in range(len(pi)):
        v = values[Z == k]
        est += pi[k] * v.mean()
        var += pi[k] ** 2 * v.var(ddof=1) / len(v)
    return float(est), float(np.sqrt(var))


def hdr(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


def check_instance(seed):
    rng = np.random.default_rng(seed)
    pi, mu, Sig = random_instance(rng)
    model = GaussMixForecaster(pi, mu, Sig, L)
    hdr(f"INSTANCE seed={seed}: K={K}, L={L}, M={M}; pi={np.round(pi, 3)}; "
        f"|mu_k| = {np.round(np.linalg.norm(mu, axis=1), 2)}")
    out = {}

    # ---------------- A1: single-mechanism conditional (section 3) ---------------
    pts = rng.normal(scale=2.0, size=(2000, L + M)) + mu.mean(0)
    x, y = pts[:, :L], pts[:, L:]
    dev = 0.0
    for k in range(K):
        joint = multivariate_normal(mu[k], Sig[k]).logpdf(pts)
        marg = multivariate_normal(model.mx[k], model.C[k]).logpdf(x)
        cond = np.array([multivariate_normal(model.A[k] @ xi + model.b[k], model.S[k]).logpdf(yi)
                         for xi, yi in zip(x[:300], y[:300])])
        dev = max(dev, np.max(np.abs(joint[:300] - marg[:300] - cond)))
    print(f"[A1] log N(x,y) = log N(x;mu_x,C) + log N(y;A x+b,S): max |diff| over 300 pts x {K} mech = {dev:.2e}")
    out["A1_factorization_maxdiff"] = dev

    zmax = {"mean": 0, "crosscov": 0, "cov": 0}
    for k in range(K):
        lam, U = np.linalg.eigh(Sig[k])
        Xk = mu[k] + rng.standard_normal((N_MC, L + M)) @ (U * np.sqrt(lam)).T
        xk, yk = Xk[:, :L], Xk[:, L:]
        e = yk - xk @ model.A[k].T - model.b[k]
        Sk, Ck = model.S[k], model.C[k]
        zmax["mean"] = max(zmax["mean"], np.max(np.abs(e.mean(0) / np.sqrt(np.diag(Sk) / N_MC))))
        xc = xk - model.mx[k]
        cc = e.T @ xc / N_MC
        se_cc = np.sqrt(np.outer(np.diag(Sk), np.diag(Ck)) / N_MC)
        zmax["crosscov"] = max(zmax["crosscov"], np.max(np.abs(cc / se_cc)))
        ce = e.T @ e / N_MC
        se_ce = np.sqrt((np.outer(np.diag(Sk), np.diag(Sk)) + Sk ** 2) / N_MC)
        zmax["cov"] = max(zmax["cov"], np.max(np.abs((ce - Sk) / se_ce)))
    print(f"[A1] MC (n={N_MC} per mechanism): residual e_k=y-A_k x-b_k: max|z| of E[e] (12 tests) = {zmax['mean']:.2f}, "
          f"Cov(e,x)=0 (60 tests) = {zmax['crosscov']:.2f}, Cov(e)=S_k (24 tests) = {zmax['cov']:.2f}")
    out["A1_mc_zmax"] = zmax

    # joint mixture sample used for the remaining MC checks (separate stream)
    Xj, Z = model.sample(N_MC, np.random.default_rng([seed, 1]))
    x, y = Xj[:, :L], Xj[:, L:]
    E = model.experts(x)
    mZ = E[np.arange(N_MC), Z]
    loss_or = ((y - mZ) ** 2).sum(1) / M
    est, se = mse_se(loss_or)
    pe, ps = post_strat(loss_or, Z, pi)
    print(f"[A1] R_oracle formula (1/M) sum_k pi_k tr S_k = {model.R_oracle():.6f}; "
          f"MC {est:.6f} +- {se:.6f}  z = {zstat(est, se, model.R_oracle()):+.2f}; "
          f"post-stratified {pe:.6f} +- {ps:.6f} z = {zstat(pe, ps, model.R_oracle()):+.2f}")
    out["R_oracle"] = (model.R_oracle(), est, se)

    # ---------------- A2: posterior softmax (section 4) ---------------------------
    xs = x[:20000]
    dens = np.stack([pi[k] * multivariate_normal(model.mx[k], model.C[k]).pdf(xs) for k in range(K)], 1)
    w_direct = dens / dens.sum(1, keepdims=True)
    w_soft = model.weights(xs)
    print(f"[A2] Bayes-rule posterior (normalized pdfs) vs softmax formula: max|dw| = {np.max(np.abs(w_direct - w_soft)):.2e}")
    lg = model.logits(xs)
    lg_with_2pi = lg - 0.5 * L * np.log(2 * np.pi)
    d2pi = np.max(np.abs(softmax_rows(lg_with_2pi) - w_soft))
    lg_nodet = lg + 0.5 * model.logdetC[None, :]
    dnodet = np.max(np.abs(softmax_rows(lg_nodet) - w_soft))
    print(f"[A2] adding the common -(L/2)log(2pi): max|dw| = {d2pi:.1e} (cancels);  "
          f"dropping -1/2 log|C_k|: max|dw| = {dnodet:.3f}, mean|dw| = "
          f"{np.mean(np.abs(softmax_rows(lg_nodet) - w_soft)):.3f} (does NOT cancel; logdetC = {np.round(model.logdetC, 2)})")
    out["A2_posterior_maxdiff"] = float(np.max(np.abs(w_direct - w_soft)))

    # mixture predictive density p(y|x) = p(x,y)/p(x)
    pts = Xj[:2000]
    px = sum(pi[k] * multivariate_normal(model.mx[k], model.C[k]).pdf(pts[:, :L]) for k in range(K))
    pxy = sum(pi[k] * multivariate_normal(mu[k], Sig[k]).pdf(pts) for k in range(K))
    wv = model.weights(pts[:, :L])
    Ev = model.experts(pts[:, :L])
    mix = np.zeros(len(pts))
    for k in range(K):
        mix += wv[:, k] * np.array([multivariate_normal(Ev[i, k], model.S[k]).pdf(pts[i, L:]) for i in range(len(pts))])
    rel = np.max(np.abs(pxy / px - mix) / (pxy / px))
    print(f"[A2] p(y|x)=p(x,y)/p(x) vs sum_k w_k N(y; m_k, S_k): max relative diff (2000 pts) = {rel:.2e}")

    # Conditional-mean / conditional-variance properties by MC
    m, V, w, E = model.predict(x, full_cov=True)
    r = y - m
    zs = []
    tests = {"1": np.ones(N_MC), "x1": x[:, 0], "x5": x[:, 4], "x1^2": x[:, 0] ** 2,
             "sin(x2)": np.sin(x[:, 1]), "w_1(x)": w[:, 0], "w_4(x)": w[:, 3]}
    for name, h in tests.items():
        prod = r * h[:, None]
        zs.append(np.max(np.abs(prod.mean(0) / (prod.std(0, ddof=1) / np.sqrt(N_MC)))))
    print(f"[A2] E[(y-m(x)) h(x)] = 0 for h in {list(tests)}: max|z| over {3 * len(tests)} tests = {max(zs):.2f}")
    zs = []
    for name, h in {"1": np.ones(N_MC), "w_1(x)": w[:, 0], "x1^2": x[:, 0] ** 2}.items():
        Dm = (np.einsum("na,nb->nab", r, r) - V) * h[:, None, None]
        Dm = Dm.reshape(N_MC, -1)
        zs.append(np.max(np.abs(Dm.mean(0) / (Dm.std(0, ddof=1) / np.sqrt(N_MC)))))
    print(f"[A2] E[((y-m)(y-m)^T - V(x)) h(x)] = 0 for h in [1, w_1, x1^2]: max|z| over 27 tests = {max(zs):.2f}")

    trV = np.trace(V, axis1=1, axis2=2) / M
    sqerr = (r ** 2).sum(1) / M
    rb_v, se_v = mse_se(trV)
    rb_e, se_e = mse_se(sqerr)
    dpair, sepair = mse_se(sqerr - trV)
    print(f"[A2] R_Bayes: E[tr V(x)]/M = {rb_v:.6f} +- {se_v:.6f};  E||y-m||^2/M = {rb_e:.6f} +- {se_e:.6f}; "
          f"paired diff z = {dpair / sepair:+.2f}")
    rb_vp, se_vp = post_strat(trV, Z, pi)
    print(f"[A2] R_Bayes post-stratified E[tr V]/M = {rb_vp:.6f} +- {se_vp:.6f}")
    Ew, Ew_se = w.mean(0), w.std(0, ddof=1) / np.sqrt(N_MC)
    print(f"[A2] E_x[w_k(x)] = {np.round(Ew, 5)} vs pi = {np.round(pi, 5)}; z = {np.round((Ew - pi) / Ew_se, 2)}")
    within = w @ model.trS / M
    dev2 = E - m[:, None, :]
    ident = np.einsum("nk,nk->n", w, (dev2 ** 2).sum(-1)) / M
    print(f"[A2] per-x identity trV/M = within + ident: max|diff| = {np.max(np.abs(trV - within - ident)):.2e}")
    wmean, wse = post_strat(within, Z, pi)
    print(f"[A2] E_x[sum_k w_k tr S_k]/M (post-strat) = {wmean:.6f} +- {wse:.6f} vs R_oracle = {model.R_oracle():.6f}, "
          f"z = {zstat(wmean, wse, model.R_oracle()):+.2f}")
    pair = np.zeros(N_MC)
    for a in range(K):
        for b in range(a + 1, K):
            pair += w[:, a] * w[:, b] * ((E[:, a] - E[:, b]) ** 2).sum(1)
    print(f"[A2] pairwise identity sum_k w_k||m_k-m||^2 = sum_(k<j) w_k w_j||m_k-m_j||^2: "
          f"max|diff| = {np.max(np.abs(pair / M - ident)):.2e}")
    idm, idse = mse_se(ident)
    print(f"[A2] R_Bayes = R_oracle + E[ident] = {model.R_oracle() + idm:.6f} (+- {idse:.6f}) vs E[trV]/M = {rb_v:.6f}")

    # optimality decomposition with three arbitrary predictors
    bl = model.best_linear()
    preds = {"best_affine": x @ bl["A"].T + bl["b"],
             "m(x)+0.3 sin(x1)": m + 0.3 * np.sin(x[:, :1]),
             "expert_1_only": E[:, 0]}
    for name, g in preds.items():
        Dg = ((y - g) ** 2).sum(1) / M - sqerr - ((g - m) ** 2).sum(1) / M
        dm, ds = mse_se(Dg)
        print(f"[A2] R(g) - R_Bayes - E||g-m||^2/M for g={name:18s}: {dm:+.2e} +- {ds:.2e} (z={dm / ds:+.2f})")

    # ---------------- A3: quadratic gate expansion (section 6) --------------------
    phi, iu = quad_features(xs)
    Wg = exact_gate_general(model)
    gap = np.max(np.abs(softmax_rows(phi @ Wg) - w_soft))
    print(f"[A3] general quadratic expansion (with q_k = P_k mu_k, c'_k = -1/2 mu_k^T P_k mu_k): "
          f"max|dw| = {gap:.2e}; feature count = {phi.shape[1]} (=1+L+L(L+1)/2 = {1 + L + L * (L + 1) // 2})")
    out["A3_general_gate_gap"] = gap
    # prototype function (zero-mean special case) evaluated on the same instance
    sys.path.insert(0, str(HERE.parent.parent / "original"))
    import closed_form_pipeline as proto  # used ONLY to evaluate its gate/posterior functions
    fake_bank = [dict(logdet=model.logdetC[k], precision=model.P[k], A=model.A[k], S=model.S[k]) for k in range(K)]
    Wp = proto.exact_gate_coefficients(fake_bank, pi, L, iu)
    gap_p = np.abs(softmax_rows(phi @ Wp) - w_soft)
    print(f"[A3] prototype exact_gate_coefficients on this NONZERO-mean instance: max|dw| = {gap_p.max():.3f}, "
          f"mean|dw| = {gap_p.mean():.3f}; linear rows all zero: {np.all(Wp[1:1 + L] == 0)}")
    # same function is exact if the means are zero
    model0 = GaussMixForecaster(pi, np.zeros_like(mu), Sig, L)
    gap0 = np.max(np.abs(softmax_rows(phi @ Wp) - model0.weights(xs)))
    print(f"[A3] same prototype function vs posterior of the SAME covariances with mu_k=0: max|dw| = {gap0:.2e}")
    mp_, vp_, wp_, _ = proto.bayes_prediction(xs, fake_bank, pi)
    m_true = model.predict(xs)[0]
    m_zero = model0.predict(xs)[0]
    print(f"[A3] prototype bayes_prediction on nonzero-mean instance: max|m_proto - m_true| = "
          f"{np.max(np.abs(mp_ - m_true)):.3f}; vs mu=0 model: {np.max(np.abs(mp_ - m_zero)):.2e}")
    out["A3_proto_gate_gap_nonzero_mean"] = float(gap_p.max())

    # ---------------- A4: mixture moments, best affine predictor (section 7) ------
    mbx, mby, Cb, Bb, Db = model.mixture_moments()
    xc = x - mbx
    yc = y - mby
    def zmat(prod, target):
        mean = prod.mean(0)
        se = prod.std(0, ddof=1) / np.sqrt(N_MC)
        return np.max(np.abs((mean - target) / se))
    z_mu = max(zmat(x, mbx), zmat(y, mby))
    z_C = zmat(np.einsum("na,nb->nab", xc, xc).reshape(N_MC, -1), Cb.ravel())
    z_B = zmat(np.einsum("na,nb->nab", yc, xc).reshape(N_MC, -1), Bb.ravel())
    z_D = zmat(np.einsum("na,nb->nab", yc, yc).reshape(N_MC, -1), Db.ravel())
    print(f"[A4] mixture moments vs formulas (law of total covariance): max|z| mean(8) {z_mu:.2f}, "
          f"Cbar(25) {z_C:.2f}, Bbar(15) {z_B:.2f}, Dbar(9) {z_D:.2f}")
    glin = x @ bl["A"].T + bl["b"]
    rl, rls = mse_se(((y - glin) ** 2).sum(1) / M)
    r0, r0s = mse_se(((y - mby) ** 2).sum(1) / M)
    rlp, rlps = post_strat(((y - glin) ** 2).sum(1) / M, Z, pi)
    r0p, r0ps = post_strat(((y - mby) ** 2).sum(1) / M, Z, pi)
    print(f"[A4] R_lin formula {bl['R_lin']:.6f}; MC {rl:.6f} +- {rls:.6f} (z={zstat(rl, rls, bl['R_lin']):+.2f}); "
          f"post-strat {rlp:.6f} +- {rlps:.6f} (z={zstat(rlp, rlps, bl['R_lin']):+.2f})")
    print(f"[A4] R_0   formula {bl['R_0']:.6f}; MC {r0:.6f} +- {r0s:.6f} (z={zstat(r0, r0s, bl['R_0']):+.2f}); "
          f"post-strat {r0p:.6f} +- {r0ps:.6f} (z={zstat(r0p, r0ps, bl['R_0']):+.2f})")
    print(f"[A4] R_0 - R_lin = {bl['R_0'] - bl['R_lin']:.12f}; (1/M) tr(Bbar Cbar^-1 Bbar^T) = {bl['gain']:.12f}")
    print(f"[A4] chain: R_oracle {model.R_oracle():.5f} <= R_Bayes {rb_v:.5f} (+-{se_v:.5f}) <= R_lin "
          f"{bl['R_lin']:.5f} <= R_0 {bl['R_0']:.5f}: "
          f"{model.R_oracle() <= rb_v <= bl['R_lin'] <= bl['R_0']}")
    # code-style mixture covariance (no between-mechanism mean term)
    Sig_code = np.einsum("k,kab->ab", pi, Sig)
    Cc, Bc, Dc = Sig_code[:L, :L], Sig_code[L:, :L], Sig_code[L:, L:]
    R_lin_code = np.trace(Dc - Bc @ np.linalg.solve(Cc, Bc.T)) / M
    print(f"[A4] prototype-style R_lin from sum_k pi_k Sigma_k (no mean terms) = {R_lin_code:.6f} "
          f"vs correct {bl['R_lin']:.6f} (prototype formula valid only when all mu_k are equal/zero)")
    out["chain"] = (model.R_oracle(), rb_v, se_v, bl["R_lin"], bl["R_0"])

    # ---------------- A5: excess risk identity (section 7.1) ----------------------
    ntr = 300
    Xtr, _ = model.sample(ntr, np.random.default_rng(seed + 1))
    design = np.column_stack((np.ones(ntr), Xtr[:, :L]))
    coef = np.linalg.lstsq(design, Xtr[:, L:], rcond=None)[0]
    bhat, Ahat = coef[0], coef[1:].T
    f_doc = model.affine_risk_formula(Ahat, bhat)
    f_raw = model.affine_risk_raw_moments(Ahat, bhat)
    mc, mcs = post_strat(((y - x @ Ahat.T - bhat) ** 2).sum(1) / M, Z, pi)
    print(f"[A5] OLS(n={ntr}) fitted affine predictor: doc 7.1 formula {f_doc:.10f}; raw second-moment route "
          f"{f_raw:.10f} (|diff| {abs(f_doc - f_raw):.1e}); MC (post-strat) {mc:.6f} +- {mcs:.6f} (z={zstat(mc, mcs, f_doc):+.2f})")
    Arnd = rng.normal(size=(M, L))
    brnd = rng.normal(size=M) * 3
    print(f"[A5] arbitrary (A,b): doc formula {model.affine_risk_formula(Arnd, brnd):.10f} vs raw route "
          f"{model.affine_risk_raw_moments(Arnd, brnd):.10f}")
    # code version: d = bhat, C = sum_k pi_k C_k, A_lin from sum_k pi_k Sigma_k
    Alin_code = np.linalg.solve(Cc, Bc.T).T
    dA = Ahat - Alin_code
    f_code = R_lin_code + (bhat @ bhat + np.trace(dA @ Cc @ dA.T)) / M
    print(f"[A5] prototype-style formula (d = bhat only, no mean terms) on this nonzero-mean instance: "
          f"{f_code:.6f} vs true {f_raw:.6f}  -> wrong by {f_code - f_raw:+.4f}")
    # zero-mean instance: code version must coincide with the general formula
    Xtr0, _ = model0.sample(ntr, np.random.default_rng(seed + 2))
    coef0 = np.linalg.lstsq(np.column_stack((np.ones(ntr), Xtr0[:, :L])), Xtr0[:, L:], rcond=None)[0]
    b0, A0 = coef0[0], coef0[1:].T
    dA0 = A0 - Alin_code
    f_code0 = R_lin_code + (b0 @ b0 + np.trace(dA0 @ Cc @ dA0.T)) / M
    print(f"[A5] zero-mean version: prototype-style {f_code0:.12f} vs general {model0.affine_risk_formula(A0, b0):.12f} "
          f"vs raw {model0.affine_risk_raw_moments(A0, b0):.12f}")
    out["A5"] = (f_doc, f_raw, mc, mcs)

    # ---------------- A6: cross-entropy identity (section 8.3) --------------------
    Wq = Wg + rng.normal(scale=0.05, size=Wg.shape)
    phi_all, _ = quad_features(x)
    q = softmax_rows(phi_all @ Wq)
    ce_x = -(w * np.log(q)).sum(1)
    H_x = -(w * np.log(np.clip(w, 1e-300, None))).sum(1)
    kl_x = (w * (np.log(np.clip(w, 1e-300, None)) - np.log(q))).sum(1)
    print(f"[A6] per-x identity CE(x) - H(x) = KL(w||q): max|diff| = {np.max(np.abs(ce_x - H_x - kl_x)):.2e}")
    ce_samples = -np.log(q[np.arange(N_MC), Z])
    dce, dces = mse_se(ce_samples - H_x - kl_x)
    print(f"[A6] MC: E[-log q(Z|x)] = {ce_samples.mean():.6f}; E[H(Z|x)] + E[KL] = {(H_x + kl_x).mean():.6f}; "
          f"paired diff {dce:+.2e} +- {dces:.2e} (z={dce / dces:+.2f}); E[KL] = {kl_x.mean():.5f} >= 0")
    u = rng.normal(size=(Wg.shape[0], 1))
    shift_gap = np.max(np.abs(softmax_rows(phi @ (Wg + u)) - softmax_rows(phi @ Wg)))
    print(f"[A6] softmax shift invariance: W -> W + u 1^T (u in R^{Wg.shape[0]}) changes gate by max {shift_gap:.1e}")
    return out


def main():
    np.set_printoptions(linewidth=150)
    print(f"Part A numeric checks; N_MC={N_MC}; instance seeds {INSTANCE_SEEDS}")
    for s in INSTANCE_SEEDS:
        check_instance(s)
    hdr("A4 K=1 equality and a K>1 equality case (predictively equivalent mechanisms)")
    rng = np.random.default_rng(7)
    pi, mu, Sig = random_instance(rng, K=1)
    m1 = GaussMixForecaster(np.ones(1), mu[:1], Sig[:1], L)
    xx = m1.sample(1000, rng)[0][:, :L]
    bl = m1.best_linear()
    print(f"K=1: max|m(x) - g_lin(x)| = {np.max(np.abs(m1.predict(xx)[0] - (xx @ bl['A'].T + bl['b']))):.2e}; "
          f"R_oracle = {m1.R_oracle():.12f}, R_lin = {bl['R_lin']:.12f}")
    pi, mu, Sig = random_instance(rng, K=1)
    scales = np.array([1.0, 2.5, 0.5])
    common_mu = mu[0]
    m3 = GaussMixForecaster(np.array([0.2, 0.5, 0.3]), np.tile(common_mu, (3, 1)),
                            np.stack([c * Sig[0] for c in scales]), L)
    bl3 = m3.best_linear()
    xx = m3.sample(3000, rng)[0][:, :L]
    print(f"K=3, Sigma_k = c_k Sigma, common mean: max_k |A_k - A_1| = {np.max(np.abs(m3.A - m3.A[0])):.1e}; "
          f"max|m(x)-g_lin(x)| = {np.max(np.abs(m3.predict(xx)[0] - (xx @ bl3['A'].T + bl3['b']))):.1e}; "
          f"R_oracle = {m3.R_oracle():.10f}, R_lin = {bl3['R_lin']:.10f} "
          f"(so R_oracle = R_Bayes = R_lin with K=3: K=1 is sufficient, not necessary)")


if __name__ == "__main__":
    main()
