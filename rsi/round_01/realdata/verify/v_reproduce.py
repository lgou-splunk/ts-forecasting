"""Verifier: independent re-implementation of the real-data evaluation (forecasters a-i) on ETT.

Independent of the implementer's code paths: own data loader/windows (v_common), own Haar machinery
(anchored differences), own library constructors (v_library, matrices checked equal), own EB solver
(SQUAREM-accelerated EM), own OLS (normal equations), own RevIN Bayes, the prototype student via the
ORIGINAL predict_from_saved.  Uses the implementer's frozen artefacts only for (i) the learned
mechanism covariances of family i and (ii) the frozen sklearn MLPs (to check their reported numbers).
Also evaluates the MRE (w_k / Q_k) re-weighted versions f*, g*, hB* as diagnostics (not selected).
Outputs v_losses.npz (per-time losses) and v_reproduce_results.json.
"""
import json
import pickle
import sys
import time

sys.path.insert(0, "/home/user/ts-forecasting/original")
sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from closed_form_pipeline import pattern_bank, predict_from_saved
from v_common import (AnchoredHaar, DATASETS, L, M, T, eb_frank_wolfe_newton, load_z, windows)
from v_library import my_library

RD = "/home/user/ts-forecasting/rsi/round_01/realdata"
VD = RD + "/verify"
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


LIB_NAMES, LIB = my_library()
K = len(LIB)
AH_LIB = AnchoredHaar(LIB)
PROTO = pattern_bank(L, M)
FZ = pickle.load(open(RD + "/frozen_params.pkl", "rb"))["frozen"]
LEARN = pickle.load(open(RD + "/frozen_learned.pkl", "rb"))
HH = LEARN["H"]
CH = 20000


# ---------------- simple baselines and OLS (normal equations) ----------------
def ols_fit(X, Y, intercept):
    Dm = X - X[:, -1:]
    Tg = Y - X[:, -1:]
    if intercept:
        Dm = np.column_stack([np.ones(len(Dm)), Dm])
    G = Dm.T @ Dm
    # the last column of x - x_last is identically 0 -> drop it (singular normal matrix otherwise)
    keep = np.ones(G.shape[0], bool)
    keep[-1] = False
    b = np.zeros((G.shape[0], M))
    b[keep] = np.linalg.solve(G[np.ix_(keep, keep)], Dm[:, keep].T @ Tg)
    return b


def ols_pred(X, b):
    Dm = X - X[:, -1:]
    if b.shape[0] == L + 1:
        Dm = np.column_stack([np.ones(len(Dm)), Dm])
    return X[:, -1:] + Dm @ b


# ---------------- RevIN + prototype bank Bayes (own implementation) ----------------
PC = []
for b_ in PROTO:
    C = b_["covariance"][:L, :L]; B = b_["covariance"][L:, :L]
    cf = cho_factor(C, lower=True)
    PC.append(dict(cf=cf, ld=2 * np.log(np.diag(cf[0])).sum(), A=cho_solve(cf, B.T).T))


def revin_bayes(X):
    mu = X.mean(1, keepdims=True); sd = X.std(1, ddof=1, keepdims=True)
    deg = sd[:, 0] == 0
    sd = np.where(deg[:, None], 1.0, sd)
    Xn = (X - mu) / sd
    lg = np.stack([np.log(1 / 7) - 0.5 * p["ld"] - 0.5 * np.einsum("ni,ni->n", Xn, cho_solve(p["cf"], Xn.T).T)
                   for p in PC], 1)
    w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
    ex = np.stack([Xn @ p["A"].T for p in PC], 1)
    m = mu + sd * np.einsum("nk,nkm->nm", w, ex)
    m[deg] = mu[deg]
    return m, Xn, mu, sd, deg


def student(Xn, mu, sd, deg):
    p = predict_from_saved("/home/user/ts-forecasting/original/artifacts/trained_model.npz", Xn, "gated")
    m = mu + sd * p
    m[deg] = mu[deg]
    return m


# ---------------- learned bank (family i) evaluated with the verifier's Haar machinery ----------------
_lb = {}


def learned(ds, variant, c=None):
    key = (ds, variant, c)
    if key not in _lb:
        fz = LEARN["frozen"][ds][variant]
        if c is not None:
            fz = fz[c]
        covs = np.stack([HH @ S @ HH.T for S in fz["Sig_c"]])     # 11' part irrelevant (anchored)
        _lb[key] = (AnchoredHaar(covs), np.log(np.maximum(fz["pi"], 1e-300)))
    return _lb[key]


def shape_abs(ah, X, ll):
    """Absolute invariant shape log-likelihood (density w.r.t. normalized uniform on the sphere),
    from the verifier's k-dependent part: add log|G| + (L-1) log||x - xbar||, with log|G| fixed by
    requiring 0 for white noise."""
    r = np.linalg.norm(X - X.mean(1, keepdims=True), axis=1)
    return ll + LOGG + (L - 1) * np.log(np.where(r > 0, r, 1.0))[:, None]


_AHW = AnchoredHaar(np.eye(T)[None])
_xw = np.random.default_rng(0).standard_normal((5, L))
_llw = _AHW.parts(_xw)[0][:, 0]
LOGG = float(np.mean(-(_llw + (L - 1) * np.log(np.linalg.norm(_xw - _xw.mean(1, keepdims=True), axis=1)))))
_chk = _llw + LOGG + (L - 1) * np.log(np.linalg.norm(_xw - _xw.mean(1, keepdims=True), axis=1))
assert np.max(np.abs(_chk)) < 1e-9, _chk


def eval_haar(ah, X, Y, logpi_rows, prob=True, mre=False):
    """Return mean forecasts, and (optionally) per-step CDF at Y and joint log score."""
    outm, outF, outls, outw = [], [], [], []
    for i in range(0, len(X), CH):
        xb, yb = X[i:i + CH], Y[i:i + CH]
        lp = logpi_rows if np.ndim(logpi_rows) == 1 else logpi_rows[i:i + CH]
        if mre:
            outm.append(ah.mean(xb, lp, mre=True)[0])
            continue
        F, ls, mean, w = ah.predictive(xb, yb, lp)
        outm.append(mean); outF.append(F); outls.append(ls); outw.append(w)
    if mre:
        return np.concatenate(outm), None, None, None
    return np.concatenate(outm), np.concatenate(outF), np.concatenate(outls), np.concatenate(outw)


def shape_ll_rows(ah, X):
    return np.concatenate([ah.parts(X[i:i + CH])[0] for i in range(0, len(X), CH)]), np.ptp(X, axis=1) == 0


res = {"library_check": "verifier library == implementer library (max abs diff 0)", "datasets": {}}
save = {}
for ds in DATASETS:
    z = load_z(ds)
    Wtr = windows(ds, "train", z); Wva = windows(ds, "val", z); Wte = windows(ds, "test", z)
    ntr = len(Wtr[2])
    Xtr, Ytr = Wtr[0].reshape(-1, L), Wtr[1].reshape(-1, M)
    coltr = np.tile(np.arange(7), ntr)
    log(ds, "train windows", Xtr.shape)
    # ---- fit on train ----
    b_int = ols_fit(Xtr, Ytr, True); b_no = ols_fit(Xtr, Ytr, False)
    b_ser = {c: ols_fit(Xtr[coltr == c], Ytr[coltr == c], True) for c in range(7)}
    LLtr, degtr = shape_ll_rows(AH_LIB, Xtr)
    LLtr = LLtr[~degtr]; ctr = coltr[~degtr]
    pi_g, cert_g, it_g = eb_frank_wolfe_newton(LLtr[:, :7])
    pi_A, cert_A, it_A = eb_frank_wolfe_newton(LLtr)
    pi_B = np.zeros((7, K)); cert_B = []
    for c in range(7):
        pi_B[c], cc, _ = eb_frank_wolfe_newton(LLtr[ctr == c])
        cert_B.append(cc)
    # certificate of the IMPLEMENTER's frozen weights on the verifier's likelihoods
    E = np.exp(LLtr - LLtr.max(1, keepdims=True))
    def cert(E_, p):
        g = E_.T @ (1.0 / (E_ @ p)) / len(E_)
        return float(g.max() - 1), float(np.mean(np.log(E_ @ p)))
    their = FZ[ds]
    cg_their, fg_their = cert(E[:, :7], their["pi_g"])
    cg_mine, fg_mine = cert(E[:, :7], pi_g)
    cA_their, fA_their = cert(E, their["pi_A"])
    cA_mine, fA_mine = cert(E, pi_A)
    eb = dict(pi_g_mine=pi_g.round(5).tolist(), pi_g_theirs=np.asarray(their["pi_g"]).round(5).tolist(),
              cert_g_mine=cert_g, cert_g_theirs_on_my_LL=cg_their, f_g_mine=fg_mine, f_g_theirs=fg_their,
              cert_A_mine=cert_A, cert_A_theirs_on_my_LL=cA_their, f_A_mine=fA_mine, f_A_theirs=fA_their,
              cert_B_max_mine=float(max(cert_B)),
              tv_pi_B_mine_vs_theirs=[float(0.5 * np.abs(pi_B[c] - their["pi_B"][c]).sum()) for c in range(7)],
              tv_pi_A=float(0.5 * np.abs(pi_A - their["pi_A"]).sum()),
              periodic_mass_pi_A_mine=float(sum(pi_A[k] for k, n_ in enumerate(LIB_NAMES)
                                                if ("cos" in n_ or "expsinsq" in n_ or "periodic" in n_))),
              periodic_mass_pi_B_mine_max=float(max(sum(pi_B[c, k] for k, n_ in enumerate(LIB_NAMES)
                                                         if ("cos" in n_ or "expsinsq" in n_ or "periodic" in n_))
                                                     for c in range(7))),
              pi_A_top_mine={LIB_NAMES[k]: round(float(pi_A[k]), 4) for k in np.argsort(-pi_A)[:8]})
    log(ds, "EB", json.dumps({k: v for k, v in eb.items() if k.startswith(("cert", "f_", "tv"))}))
    del E, LLtr
    dsres = {"EB": eb}
    for split, Wsp in (("val", Wva), ("test", Wte)):
        n_tau = len(Wsp[2])
        X, Y = Wsp[0].reshape(-1, L), Wsp[1].reshape(-1, M)
        col = np.tile(np.arange(7), n_tau)
        P = {}
        P["a_last"] = np.repeat(X[:, -1:], M, 1)
        P["b_mean"] = np.repeat(X.mean(1, keepdims=True), M, 1)
        P["c_drift"] = X[:, -1:] + ((X[:, -1] - X[:, 0]) / (L - 1))[:, None] * np.arange(1, M + 1)[None, :]
        P["d_ols_int"] = ols_pred(X, b_int)
        P["d_ols_noint"] = ols_pred(X, b_no)
        d3 = np.empty_like(Y)
        for c in range(7):
            d3[col == c] = ols_pred(X[col == c], b_ser[c])
        P["d3_ols_series"] = d3
        for hid, mdl in their["mlps"].items():
            P[f"d2_mlp_frozen{hid}"] = X[:, -1:] + mdl.predict(X - X[:, -1:])
        mrev, Xn, mu_, sd_, deg_ = revin_bayes(X)
        P["e_revin"] = mrev
        P["e2_student"] = student(Xn, mu_, sd_, deg_)
        AHP = AnchoredHaar(np.stack([b_["covariance"] for b_ in PROTO]))
        prob = {}
        for name, ah, lp in [("f", AHP, np.log(np.full(7, 1 / 7))),
                             ("g", AHP, np.log(np.maximum(pi_g, 1e-300))),
                             ("g_theirpi", AHP, np.log(np.maximum(their["pi_g"], 1e-300))),
                             ("h0", AH_LIB, np.log(np.full(K, 1 / K))),
                             ("hA", AH_LIB, np.log(np.maximum(pi_A, 1e-300))),
                             ("hB", AH_LIB, np.log(np.maximum(pi_B, 1e-300))[col]),
                             ("hB_theirpi", AH_LIB, np.log(np.maximum(their["pi_B"], 1e-300))[col])]:
            m, F, ls, w = eval_haar(ah, X, Y, lp)
            P[name] = m
            prob[name] = (F, ls)
            if name == "f":
                w_f = w
        for name, ah, lp in [("f_star_MRE", AHP, np.log(np.full(7, 1 / 7))),
                             ("g_star_MRE", AHP, np.log(np.maximum(pi_g, 1e-300))),
                             ("hB_star_MRE", AH_LIB, np.log(np.maximum(pi_B, 1e-300))[col])]:
            P[name] = eval_haar(ah, X, Y, lp, mre=True)[0]
        for v in ("iK4series", "iK1series"):
            m = np.empty_like(Y); F = np.empty_like(Y); ls = np.empty(len(Y))
            mstar = np.empty_like(Y)
            for c in range(7):
                ah, lp = learned(ds, v, c)
                r = col == c
                m[r], F[r], ls[r], _ = eval_haar(ah, X[r], Y[r], lp)
                mstar[r] = eval_haar(ah, X[r], Y[r], lp, mre=True)[0]
            P["i_" + v] = m; prob["i_" + v] = (F, ls)
            P["i_" + v + "_star_MRE"] = mstar
        # ---- losses per time (column-averaged) ----
        for name, pr in P.items():
            e = (Y - pr).reshape(n_tau, 7, M)
            save[f"{ds}|{split}|{name}|mse"] = np.mean(e ** 2, axis=(1, 2))
            save[f"{ds}|{split}|{name}|mae"] = np.mean(np.abs(e), axis=(1, 2))
        for name, (F, ls) in prob.items():
            cov = ((F >= 0.1) & (F <= 0.9)).reshape(n_tau, 7, M).mean(axis=(1, 2))
            save[f"{ds}|{split}|{name}|cov80"] = cov
            lsr = (ls / M).reshape(n_tau, 7)
            save[f"{ds}|{split}|{name}|logscore"] = np.nanmean(lsr, axis=1)
            nd = np.isfinite(ls)
            dsres[f"{split}_{name}_pit_deciles_nd"] = (np.histogram(F[nd].ravel(), bins=10, range=(0, 1))[0]
                                                       / F[nd].size).round(4).tolist()
        save[f"{ds}|{split}|day"] = Wsp[2]
        deg = np.ptp(X, axis=1) == 0
        dsres[f"{split}_const_history_frac"] = float(deg.mean())
        dsres[f"{split}_n_tau"] = int(n_tau)
        if split == "test":
            nd = ~deg
            dsres["test_mean_post_mass_proto_uniform_all"] = dict(zip([b_["name"] for b_ in PROTO],
                                                                      w_f.mean(0).round(4).tolist()))
            dsres["test_mean_post_mass_proto_uniform_nondeg"] = dict(zip([b_["name"] for b_ in PROTO],
                                                                         w_f[nd].mean(0).round(4).tolist()))
            # absolute shape log-likelihood (uniform proto prior) for the white-floor / OOF check
            llp = np.concatenate([AHP.parts(X[i:i + CH])[0] for i in range(0, len(X), CH)])
            labs = shape_abs(AHP, X, llp)
            lmix = logsumexp(labs + np.log(1 / 7), axis=1)[nd]
            llg = logsumexp(labs + np.log(np.maximum(pi_g, 1e-300)), axis=1)[nd]
            save[f"{ds}|test|shape_ll_f"] = lmix
            save[f"{ds}|test|shape_ll_g"] = llg
            dsres["test_min_shape_ll_f"] = float(lmix.min())
            dsres["pi_g_mine"] = pi_g.tolist()
        log(ds, split, "MSE", {k: round(float(save[f"{ds}|{split}|{k}|mse"].mean()), 4) for k in P})
    res["datasets"][ds] = dsres

np.savez_compressed(VD + "/v_losses.npz", **save)
res["seconds"] = time.time() - t0
json.dump(res, open(VD + "/v_reproduce_results.json", "w"), indent=2)
log("done")
