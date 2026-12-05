"""Adversarial check, part R: model-free re-computations on an INDEPENDENT test set
(SeedSequence(CHECK_ROOT, (10,)), 200k; white-only set (11,), 200k), own code paths.

R1  Bayes / oracle / MAP risks, MAP-Bayes, Bayes-oracle, section-5 identity, per-mechanism
    identification cost and shares, key MAP confusions                      [code_stats-16, -17]
R2  Detection probability of the prototype's 6-SE assertions for the verifier's mutations,
    computed analytically from the document's own SEs (not from one seed)    [code_stats-05]
R3  Baselines re-implemented (normal equations instead of pinv) + STRONGER simple baselines
    the verifier did not run: Yule-Walker AR(p) (always stationary), AIC-selected YW-AR,
    simple exponential smoothing and Holt (grid-fitted per series), and per-series GP with
    ML-II hyperparameters over a GENERIC kernel family (not the true bank)  [code_stats-18, missed]
R4  White-noise hallucination of Bayes / document student / best linear     [code_stats-19]
"""
import json
import time

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

import ccommon as cc

cfp = cc.cfp
t0 = time.time()
out = {"env": cc.env()}
ts = cc.Test()
n, lab, X, Y = ts.n, ts.lab, ts.X, ts.Y
print(f"test set n={n} built in {ts.seconds:.1f}s; counts {np.bincount(lab, minlength=cc.K).tolist()}", flush=True)

# ------------------------------------------------------------------ R1
kmap = ts.logw.argmax(axis=1)
mapP = ts.experts[np.arange(n), kmap]
lmap = ts.loss(mapP)
R1 = dict(bayes_mse=cc.mean_se(ts.loss_m), E_trV_over_M=cc.mean_se(ts.V.mean(axis=1)),
          oracle_mse=cc.mean_se(ts.loss_or), oracle_exact=cc.MOM["Roracle"],
          map_minus_bayes=cc.mean_se(lmap - ts.loss_m),
          map_minus_bayes_identity=cc.mean_se(np.mean((mapP - ts.m) ** 2, axis=1)),
          bayes_minus_oracle=cc.mean_se(ts.loss_m - ts.loss_or),
          sec5_identity=cc.mean_se(np.einsum("nk,nkh->n", ts.w, (ts.experts - ts.m[:, None, :]) ** 2) / cc.H),
          map_accuracy=float(np.mean(kmap == lab)),
          frac_max_w_gt_099=float(np.mean(ts.w.max(axis=1) > 0.99)))
cost = {}
for k, nm in enumerate(cc.NAMES):
    msk = lab == k
    cost[nm] = cc.mean_se(np.mean((ts.experts[msk, k] - ts.m[msk]) ** 2, axis=1))
tot = sum(cc.PI[k] * cost[nm][0] for k, nm in enumerate(cc.NAMES))
R1["id_cost_per_mechanism"] = {nm: dict(cost=cost[nm], share=float(cc.PI[k] * cost[nm][0] / tot))
                               for k, nm in enumerate(cc.NAMES)}
R1["share_RBF_localper_ARpos"] = float(sum(R1["id_cost_per_mechanism"][nm]["share"]
                                           for nm in ("RBF", "local_periodic", "AR_positive_OU")))
conf = np.zeros((cc.K, cc.K))
np.add.at(conf, (lab, kmap), 1)
conf /= conf.sum(axis=1, keepdims=True)
R1["confusion"] = {"ARpos->RBF": conf[1, 5], "RBF->ARpos": conf[5, 1], "locper->per": conf[4, 3]}
R1["bayes_cost_over_R_bayes"] = float(R1["bayes_minus_oracle"][0] / R1["bayes_mse"][0])
R1["map_over_id_cost"] = float(R1["map_minus_bayes"][0] / R1["bayes_minus_oracle"][0])
out["R1"] = R1
print("R1", json.dumps(R1, indent=1, default=float), flush=True)

# ------------------------------------------------------------------ R2  power of the 6-SE checks
REP = json.loads((cc.REPO / "original" / "reported_results_C3.json").read_text())
tm = REP["test_metrics"]
R_bayes = R1["E_trV_over_M"][0]
pen_doc = REP["exact_or_reference"]["trained_linear_finite_sample_excess_risk"]
art = cc.doc_artifact()
dA = art["linear"][1:].T - cc.MOM["A"]
pen_identity = float((np.square(art["linear"][0]).sum() + np.sum(dA ** 2)) / cc.H)


def p_detect(delta, se):
    """P(|delta + se Z| > 6 se), Z ~ N(0,1)."""
    return float(norm.cdf(-6 + delta / se) + norm.cdf(-6 - delta / se))


R2 = {}
for name, delta, se in [
        ("M1 oracle row = Bayes mean", R_bayes - cc.MOM["Roracle"], tm["analytic_Bayes_mixture"]["standard_error"]),
        ("M2 7.1 penalty dropped", pen_doc, tm["trained_linear"]["standard_error"]),
        ("M2b 7.1 penalty x20", 19 * pen_doc, tm["trained_linear"]["standard_error"]),
        ("M2c 7.1 penalty with ||dA||_F^2", pen_identity - pen_doc, tm["trained_linear"]["standard_error"]),
        ("M7 zero-mean row, data noise 0.12 (shift +0.02)", 0.02, tm["zero_mean_baseline"]["standard_error"]),
        ("M7b zero-mean row, data noise 0.13 (shift +0.03)", 0.03, tm["zero_mean_baseline"]["standard_error"])]:
    R2[name] = dict(delta=float(delta), se=float(se), delta_over_6se=float(delta / (6 * se)),
                    p_detect=p_detect(delta, se))
# oracle row under data noise 0.12/0.13: exact shift of E||y - A_k x||^2/M with the model A_k
for nz in (0.12, 0.13):
    bk = cfp.pattern_bank(cc.L, cc.H, noise=nz)
    sh = 0.0
    for p_, itm, itt in zip(cc.PI, cc.BANK, bk):
        Sg = itt["covariance"]
        Gk = np.hstack([-itm["A"], np.eye(cc.H)])
        sh += p_ * np.trace(Gk @ Sg @ Gk.T) / cc.H
    d_ = sh - cc.MOM["Roracle"]
    R2[f"M7 oracle row, data noise {nz} (exact shift)"] = dict(
        delta=float(d_), se=tm["oracle_with_component_ID"]["standard_error"],
        delta_over_6se=float(d_ / (6 * tm["oracle_with_component_ID"]["standard_error"])),
        p_detect=p_detect(d_, tm["oracle_with_component_ID"]["standard_error"]))
out["R2"] = R2
print("R2 detection probabilities of the 6-SE checks (document SEs):")
for k_, v_ in R2.items():
    print(f"   {k_:52s} delta={v_['delta']:.5f} delta/(6SE)={v_['delta_over_6se']:.3f} P(detect)={v_['p_detect']:.3g}")

# ------------------------------------------------------------------ R3  baselines
B = {}
B["zero"] = np.zeros_like(Y)
B["last_value"] = np.repeat(X[:, -1:], cc.H, axis=1)
B["seasonal_naive_8"] = X[:, 8:16].copy()


def iterate_ar(phi, Xh, c0=None):
    """phi (N,p) lag-1 first; iterate H steps from the last p history values."""
    N, p = phi.shape
    hist = [X_ for X_ in Xh[:, -p:].T] if p > 0 else []
    preds = []
    for _ in range(cc.H):
        nxt = np.zeros(N) if c0 is None else c0.copy()
        for i in range(p):
            nxt = nxt + phi[:, i] * hist[-1 - i]
        preds.append(nxt)
        hist.append(nxt)
    return np.column_stack(preds)


def ols_ar(Xh, p):
    """Per-series OLS AR(p) without intercept via normal equations (own implementation)."""
    N, Lx = Xh.shape
    Z = np.stack([Xh[:, p - 1 - i:Lx - 1 - i] for i in range(p)], axis=2)  # (N, Lx-p, p), lag i+1
    yv = Xh[:, p:]
    G = np.einsum("nti,ntj->nij", Z, Z)
    b = np.einsum("nti,nt->ni", Z, yv)
    phi = np.linalg.solve(G + 1e-12 * np.eye(p), b[..., None])[..., 0]
    return phi


def levinson(r, p):
    """Vectorised Levinson-Durbin; r (N, p+1) autocovariances. Returns phi (N,p), innovation var."""
    N = r.shape[0]
    phi = np.zeros((N, p))
    v = r[:, 0].copy()
    for k in range(p):
        acc = r[:, k + 1] - np.sum(phi[:, :k] * r[:, k:0:-1], axis=1) if k > 0 else r[:, 1].copy()
        kap = acc / v
        new = phi.copy()
        new[:, k] = kap
        if k > 0:
            new[:, :k] = phi[:, :k] - kap[:, None] * phi[:, k - 1::-1][:, :k]
        phi = new
        v = v * (1 - kap ** 2)
    return phi, v


def yw_ar(Xh, p, demean=False):
    Z = Xh - Xh.mean(axis=1, keepdims=True) if demean else Xh
    Lx = Z.shape[1]
    r = np.stack([np.sum(Z[:, :Lx - j] * Z[:, j:], axis=1) / Lx for j in range(p + 1)], axis=1)
    return levinson(r, p)


for p in (1, 2, 3):
    phi = ols_ar(X, p)
    B[f"OLS_AR{p}"] = iterate_ar(phi, X)
aic = []
yw_preds = {}
for p in (1, 2, 3, 4, 6):
    phi, v = yw_ar(X, p)
    yw_preds[p] = iterate_ar(phi, X)
    B[f"YW_AR{p}"] = yw_preds[p]
r0 = np.mean(X ** 2, axis=1)
aics = [cc.L * np.log(r0)] + [cc.L * np.log(yw_ar(X, p)[1]) + 2 * p for p in (1, 2, 3, 4)]
sel = np.argmin(np.stack(aics, axis=1), axis=1)
yw_all = [np.zeros_like(Y)] + [yw_preds[p] if p in yw_preds else iterate_ar(yw_ar(X, p)[0], X) for p in (1, 2, 3, 4)]
B["YW_AR_AIC(0..4)"] = np.stack(yw_all, axis=1)[np.arange(n), sel]

# simple exponential smoothing and Holt, alpha/beta grid-fitted per series on one-step SSE
alphas = np.linspace(0.05, 1.0, 20)
lev = np.repeat(X[:, :1], len(alphas), axis=1)
sse = np.zeros((n, len(alphas)))
for t in range(1, cc.L):
    sse += (X[:, t:t + 1] - lev) ** 2
    lev = alphas[None, :] * X[:, t:t + 1] + (1 - alphas[None, :]) * lev
best = sse.argmin(axis=1)
B["SES_grid"] = np.repeat(lev[np.arange(n), best][:, None], cc.H, axis=1)
ag, bg = np.meshgrid(np.linspace(0.05, 1.0, 12), np.linspace(0.02, 0.5, 10), indexing="ij")
ag, bg = ag.ravel(), bg.ravel()
lv = np.repeat(X[:, 1:2], len(ag), axis=1)
tr = np.repeat(X[:, 1:2] - X[:, :1], len(ag), axis=1)
sse = np.zeros((n, len(ag)))
for t in range(2, cc.L):
    f = lv + tr
    sse += (X[:, t:t + 1] - f) ** 2
    lv_new = ag * X[:, t:t + 1] + (1 - ag) * f
    tr = bg * (lv_new - lv) + (1 - bg) * tr
    lv = lv_new
bh = sse.argmin(axis=1)
B["Holt_grid"] = lv[np.arange(n), bh][:, None] + tr[np.arange(n), bh][:, None] * np.arange(1, cc.H + 1)[None, :]

# per-series GP, ML-II over a GENERIC grid (signal variance profiled out), not the true bank
t_all = np.arange(-cc.L + 1, cc.H + 1, dtype=float)
lagm = t_all[:, None] - t_all[None, :]


def gp_grid(family):
    best_ll = np.full(n, -np.inf)
    pred = np.zeros_like(Y)
    for ell in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 32.0):
        d = np.abs(lagm) / ell
        if family == "RBF":
            Kf = np.exp(-0.5 * d ** 2)
        else:  # Matern-3/2
            Kf = (1 + np.sqrt(3) * d) * np.exp(-np.sqrt(3) * d)
        for rho in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
            Kc = Kf[:cc.L, :cc.L] + rho * np.eye(cc.L)
            Kfh = Kf[cc.L:, :cc.L]
            ch = np.linalg.cholesky(Kc)
            z = np.linalg.solve(ch, X.T)
            quad = np.sum(z * z, axis=0)
            s2 = quad / cc.L
            ll = -0.5 * cc.L * np.log(s2) - np.log(np.diag(ch)).sum()
            Am = Kfh @ np.linalg.inv(Kc)
            upd = ll > best_ll
            best_ll = np.where(upd, ll, best_ll)
            pred[upd] = X[upd] @ Am.T
    return pred


B["GP_RBF_ML2_grid"] = gp_grid("RBF")
B["GP_Matern32_ML2_grid"] = gp_grid("Matern")
B["linear_formula (global, needs prior)"] = X @ cc.MOM["A"].T
B["MAP_plugin"] = mapP
B["Bayes"] = ts.m
B["oracle"] = ts.oracle
R3 = {}
for nm, P in B.items():
    lo = ts.loss(P)
    R3[nm] = dict(mse=cc.mean_se(lo), minus_bayes=cc.mean_se(lo - ts.loss_m),
                  median_loss=float(np.median(lo)),
                  per_mechanism={mn: float(lo[lab == k].mean()) for k, mn in enumerate(cc.NAMES)})
simple = [k_ for k_ in B if k_ not in ("linear_formula (global, needs prior)", "MAP_plugin", "Bayes", "oracle")]
best_simple = min(simple, key=lambda k_: R3[k_]["mse"][0])
out["R3"] = dict(results=R3, best_simple=best_simple,
                 yw_aic_order_freq=np.bincount(sel, minlength=5).tolist())
print(f"R3 baselines (MSE +- SE | MSE - Bayes +- paired SE | median loss) [{time.time() - t0:.0f}s]")
for nm, d in R3.items():
    print(f"   {nm:38s} {d['mse'][0]:.4f} +- {d['mse'][1]:.4f} | {d['minus_bayes'][0]:+.4f} +- {d['minus_bayes'][1]:.4f}"
          f" | {d['median_loss']:.4f} | " + " ".join(f"{d['per_mechanism'][mn]:.3f}" for mn in cc.NAMES), flush=True)
print("   best simple (no prior knowledge, no training):", best_simple, "| YW-AIC order freq", out["R3"]["yw_aic_order_freq"])

# ------------------------------------------------------------------ R4  hallucination on white noise
NW = 200_000
wt, _ = cfp.sample([cc.BANK[0]], np.array([1.0]), NW, np.random.default_rng(cc.ss(11)))
Xw, Yw = wt[:, :cc.L], wt[:, cc.L:]
lw = cc.log_posterior(Xw)
ww = np.exp(lw)
exw = np.stack([Xw @ it["A"].T for it in cc.BANK], axis=1)
mw = np.einsum("nk,nkh->nh", ww, exw)
l0 = np.mean(Yw ** 2, axis=1)
lm = np.mean((Yw - mw) ** 2, axis=1)
sq = np.mean(mw ** 2, axis=1)
Fw, _ = cfp.quadratic_features(Xw)
lg = Fw @ art["gate"]
qw = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
augw = np.column_stack((np.ones(NW), Xw))
hw = np.einsum("ni,kih->nkh", augw, art["experts"])
gw = np.einsum("nk,nkh->nh", qw, hw)
bw, Aw = art["experts"][0][0], art["experts"][0][1:].T
white_expert_exact = float((bw @ bw + np.trace(Aw @ cc.BANK[0]["C"] @ Aw.T)) / cc.H)
R4 = dict(bayes_mean_sq=cc.mean_se(sq), bayes_minus_zero=cc.mean_se(lm - l0),
          w_white_mean=float(ww[:, 0].mean()),
          posterior_mass=dict(zip(cc.NAMES, ww.mean(axis=0).round(5).tolist())),
          frac_map_not_white=float(np.mean(lw.argmax(axis=1) != 0)),
          frac_max_abs_m_gt_0p1=float(np.mean(np.abs(mw).max(axis=1) > 0.1)),
          frac_w_white_lt_0p5=float(np.mean(ww[:, 0] < 0.5)),
          share_excess_w_white_lt_0p5=float(sq[ww[:, 0] < 0.5].sum() / sq.sum()),
          student_mean_sq=cc.mean_se(np.mean(gw ** 2, axis=1)),
          student_minus_zero=cc.mean_se(np.mean((Yw - gw) ** 2, axis=1) - l0),
          student_minus_bayes=cc.mean_se(np.mean((Yw - gw) ** 2, axis=1) - lm),
          student_white_expert_exact_mean_sq=white_expert_exact,
          student_white_expert_MC_mean_sq=cc.mean_se(np.mean(hw[:, 0] ** 2, axis=1)),
          student_q_white_mean=float(qw[:, 0].mean()),
          student_if_q_replaced_by_true_w=cc.mean_se(np.mean(np.einsum("nk,nkh->nh", ww, hw) ** 2, axis=1)),
          linear_exact=float(np.trace(cc.MOM["A"] @ cc.BANK[0]["C"] @ cc.MOM["A"].T) / cc.H))
out["R4"] = R4
print("R4", json.dumps(R4, indent=1, default=float))
cc.dump("check_reference.json", out)
print(f"wrote results/check_reference.json ({time.time() - t0:.0f}s)")
