"""Verifier theory/in-prior checks (independent implementation, new seeds).

T1  Haar marginal and multivariate-t predictive by brute-force 2-D quadrature over (c, log s):
    p(x) = int int N(x; c 1, e^{2t} C) dc dt  and  p(y|x) = p_T(x,y) / p_L(x), compared with the
    closed-form t_{L-1}(m, (Q/(L-1)) Omega) built from the verifier's anchored representation.
T2  Exact in-prior calibration of the mixture-of-t predictive, at several FIXED (c, s) and under random
    (c, s), for the prototype bank with Dirichlet pi and for the 45-mechanism library with sparse pi.
    RevIN Gaussian plug-in coverage under the uniform prototype prior for contrast.
T3  In-prior reference distribution of the shape log-likelihood (white floor; OOF fractions of real
    test windows below q1 / above q99), for f (uniform proto prior) and g (verifier's EB pi).
T4  Two-sided accounting: real-data-adapted forecasters on the synthetic B-loc-scale benchmark
    (new seed): f, f* (MRE), g (EB pi), pooled OLS (refit), learned i (iK4series banks).
"""
import json
import pickle
import sys
import time

sys.path.insert(0, "/home/user/ts-forecasting/original")
sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
import numpy as np
from scipy import stats
from scipy.special import logsumexp, gammaln
from closed_form_pipeline import pattern_bank, sample, bayes_prediction
from v_common import AnchoredHaar, DATASETS, L, M, T, load_z, windows
from v_library import my_library

VD = "/home/user/ts-forecasting/rsi/round_01/realdata/verify"
RD = "/home/user/ts-forecasting/rsi/round_01/realdata"
t0 = time.time()
out = {}
bank = pattern_bank(L, M)
PCOV = np.stack([b["covariance"] for b in bank])
LIBN, LIB = my_library()


def log(*a):
    print(f"[{time.time() - t0:7.1f}s]", *a, flush=True)


# ---------------- T1: quadrature ----------------
def log_marg_quad(w, Cw, nc=1601, nt=1601):
    """log int int N(w; c1, e^{2t} Cw) dc dt on a wide grid (trapezoid), w of any length."""
    n = len(w)
    P = np.linalg.inv(Cw)
    ld = np.linalg.slogdet(Cw)[1]
    one = np.ones(n)
    a, b, q0 = one @ P @ one, one @ P @ w, w @ P @ w
    chat = b / a
    Q = q0 - b * b / a
    # scale of c-posterior ~ s/sqrt(a); s ~ sqrt(Q/n)
    s0 = np.sqrt(Q / n)
    ts = np.linspace(np.log(s0) - 6, np.log(s0) + 6, nt)
    cs = chat + np.linspace(-1, 1, nc)[:, None] * (40 * np.exp(ts)[None, :] / np.sqrt(a))   # (nc, nt) grid
    s2 = np.exp(2 * ts)[None, :]
    quad = a * cs ** 2 - 2 * b * cs + q0
    lg = -0.5 * n * np.log(2 * np.pi) - 0.5 * ld - 0.5 * n * np.log(s2) - 0.5 * quad / s2
    dc = cs[1] - cs[0]                           # (nt,) c-spacing depends on t
    inner = logsumexp(lg, axis=0) + np.log(dc)   # rectangle rule in c (Gaussian, very accurate)
    return float(logsumexp(inner) + np.log(ts[1] - ts[0]))


def t_logpdf_closed(x, y, Sig):
    ah = AnchoredHaar(Sig[None])
    ll, mu, Q, deg = ah.parts(x[None])
    nu = L - 1
    Om = ah.Om[0]
    r = y - mu[0, 0]
    maha = r @ np.linalg.solve(Om, r)
    return float(gammaln((nu + M) / 2) - gammaln(nu / 2) - 0.5 * M * np.log(nu * np.pi)
                 - 0.5 * np.linalg.slogdet((Q[0, 0] / nu) * Om)[1] - 0.5 * (nu + M) * np.log1p(maha / Q[0, 0]))


rng = np.random.default_rng(777)
t1 = []
for k in (1, 3, 6):                          # AR+, periodic, trend
    for rep in range(2):
        S = PCOV[k]
        w = 2.0 + 0.7 * np.linalg.cholesky(S) @ rng.standard_normal(T)
        x, y = w[:L], w[L:]
        lq = log_marg_quad(w, S) - log_marg_quad(x, S[:L, :L])
        lc = t_logpdf_closed(x, y, S)
        t1.append(dict(mech=bank[k]["name"], quad=lq, closed=lc, absdiff=abs(lq - lc)))
# mixture: p(y|x) = sum_k pi_k p_T,k(w) / sum_k pi_k p_L,k(x)
pi7 = rng.dirichlet(np.ones(7))
for rep in range(2):
    kk = rng.choice(7, p=pi7)
    w = -1.0 + 3.0 * np.linalg.cholesky(PCOV[kk]) @ rng.standard_normal(T)
    x, y = w[:L], w[L:]
    lT = np.array([log_marg_quad(w, PCOV[k]) for k in range(7)])
    lL = np.array([log_marg_quad(x, PCOV[k][:L, :L]) for k in range(7)])
    lq = logsumexp(lT + np.log(pi7)) - logsumexp(lL + np.log(pi7))
    # closed form mixture: weights from shape likelihood, components multivariate t
    ah = AnchoredHaar(PCOV)
    Fdummy, ls, mean, wts = ah.predictive(x[None], y[None], np.log(pi7))
    t1.append(dict(mech="mixture(7, Dirichlet pi)", quad=float(lq), closed=float(ls[0]),
                   absdiff=float(abs(lq - ls[0]))))
out["T1_quadrature_vs_closed_form_logpdf"] = t1
log("T1", max(d["absdiff"] for d in t1))

# ---------------- T2: exact calibration ----------------
def calib(ah, covs, pi, n, rng, cfun):
    Z, ids = sample([dict(chol=np.linalg.cholesky(c), covariance=c) for c in covs], pi, n, rng)
    c, s = cfun(n)
    W = c[:, None] + s[:, None] * Z
    X, Y = W[:, :L], W[:, L:]
    F, ls, mean, w = ah.predictive(X, Y, np.log(np.maximum(pi, 1e-300)))
    res = {}
    for lev, (lo, hi) in {"50": (.25, .75), "80": (.1, .9), "95": (.025, .975)}.items():
        ind = ((F >= lo) & (F <= hi)).mean(1)
        res["cov" + lev] = float(ind.mean())
        res["se" + lev] = float(ind.std(ddof=1) / np.sqrt(n))
    res["ks_p_step1"] = float(stats.kstest(F[:, 0], "uniform").pvalue)
    res["ks_p_step8"] = float(stats.kstest(F[:, -1], "uniform").pvalue)
    res["pit_deciles_all_steps"] = (np.histogram(F.ravel(), bins=10, range=(0, 1))[0] / F.size).round(4).tolist()
    return res


t2 = {}
rng = np.random.default_rng(31337)
ahp = AnchoredHaar(PCOV)
pi_d = rng.dirichlet(np.ones(7))
for lab, cf in [("fixed c=1e3,s=1e-3", lambda n: (np.full(n, 1e3), np.full(n, 1e-3))),
                ("fixed c=-5,s=50", lambda n: (np.full(n, -5.0), np.full(n, 50.0))),
                ("random c~t3*100, s~logU(1e-2,1e2)", lambda n: (100 * rng.standard_t(3, n),
                                                                  np.exp(rng.uniform(np.log(1e-2), np.log(1e2), n))))]:
    t2["proto_dirichlet_pi | " + lab] = calib(ahp, PCOV, pi_d, 100_000, rng, cf)
    log("T2 proto", lab, t2["proto_dirichlet_pi | " + lab]["cov80"])
ahl = AnchoredHaar(LIB)
pi_l = np.zeros(len(LIB))
sel = rng.choice(len(LIB), 8, replace=False)
pi_l[sel] = rng.dirichlet(np.ones(8))
t2["library_sparse8_pi | fixed c=0.3,s=2"] = calib(ahl, LIB, pi_l, 100_000, rng,
                                                   lambda n: (np.full(n, 0.3), np.full(n, 2.0)))
log("T2 library", t2["library_sparse8_pi | fixed c=0.3,s=2"]["cov80"])
# RevIN Gaussian plug-in coverage, uniform prototype prior
Z, _ = sample(bank, np.full(7, 1 / 7), 100_000, rng)
X, Y = Z[:, :L], Z[:, L:]
mu = X.mean(1, keepdims=True); sd = X.std(1, ddof=1, keepdims=True)
m, var, wts, ex = bayes_prediction((X - mu) / sd, bank, np.full(7, 1 / 7))
Sd = np.stack([np.sqrt(np.diag(b["S"])) for b in bank])          # (7, M)
Fr = np.einsum("nk,nkm->nm", wts, stats.norm.cdf((Y[:, None, :] - mu[:, :, None] - sd[:, :, None] * ex)
                                                  / (sd[:, :, None] * Sd[None])))
ind = ((Fr >= .1) & (Fr <= .9)).mean(1)
t2["revin_gaussian_plugin_uniform_proto cov80"] = dict(cov80=float(ind.mean()), se=float(ind.std(ddof=1) / np.sqrt(len(ind))))
out["T2_calibration"] = t2
log("T2 revin", t2["revin_gaussian_plugin_uniform_proto cov80"])

# ---------------- T3: shape-likelihood reference (white floor, OOF) ----------------
rep = json.load(open(VD + "/v_reproduce_results.json"))
real = np.load(VD + "/v_losses.npz")
AHW = AnchoredHaar(np.eye(T)[None])


def abs_shape(ah, X):
    ll = ah.parts(X)[0]
    llw = AHW.parts(X)[0][:, 0]
    r = np.linalg.norm(X - X.mean(1, keepdims=True), axis=1)
    return ll - llw[:, None]                                    # ACG log-density; = 0 for white


t3 = {}
rng = np.random.default_rng(4711)
for ds in DATASETS:
    pig = np.array(rep["datasets"][ds]["pi_g_mine"])
    for lab, pi in (("f_uniform", np.full(7, 1 / 7)), ("g_EB", pig)):
        Z, _ = sample(bank, np.maximum(pi, 0) / np.maximum(pi, 0).sum(), 100_000, rng)
        lab_ll = logsumexp(abs_shape(ahp, Z[:, :L]) + np.log(np.maximum(pi, 1e-300)), axis=1)
        q01, q99, q001 = np.quantile(lab_ll, [0.01, 0.99, 0.001])
        rl = real[f"{ds}|test|shape_ll_{'f' if lab == 'f_uniform' else 'g'}"]
        t3[f"{ds}|{lab}"] = dict(inprior_q01=float(q01), inprior_q99=float(q99), inprior_mean=float(lab_ll.mean()),
                                 inprior_min=float(lab_ll.min()),
                                 real_frac_below_q01=float(np.mean(rl < q01)),
                                 real_frac_below_q001=float(np.mean(rl < q001)),
                                 real_frac_above_q99=float(np.mean(rl > q99)), real_mean=float(rl.mean()),
                                 real_min=float(rl.min()), floor_log_pi_white=float(np.log(max(pi[0], 1e-300))))
    if ds == "ETTh1":
        pass
out["T3_shape_ll_reference"] = t3
log("T3 done")

# ---------------- T4: two-sided accounting on synthetic B-loc-scale (new seed) ----------------
rng = np.random.default_rng(99)
n = 100_000
Z, ids = sample(bank, np.full(7, 1 / 7), n, rng)
c = rng.normal(0, 10, size=(n, 1)); s = np.exp(rng.uniform(np.log(0.1), np.log(10), size=(n, 1)))
W = c + s * Z
X, Y = W[:, :L], W[:, L:]
LEARN = pickle.load(open(RD + "/frozen_learned.pkl", "rb"))
HH = LEARN["H"]


def nmse(P):
    l_ = np.mean((Y - P) ** 2, 1) / s[:, 0] ** 2
    return l_


base = {}
base["f"] = nmse(ahp.mean(X, np.log(np.full(7, 1 / 7)))[0])
base["f_star_MRE"] = nmse(ahp.mean(X, np.log(np.full(7, 1 / 7)), mre=True)[0])
t4 = {k: dict(nmse=float(v.mean())) for k, v in base.items()}
t4["f_star_MRE - f"] = dict(diff=float((base["f_star_MRE"] - base["f"]).mean()),
                           se=float((base["f_star_MRE"] - base["f"]).std(ddof=1) / np.sqrt(n)))
for ds in DATASETS:
    pig = np.array(rep["datasets"][ds]["pi_g_mine"])
    lg = nmse(ahp.mean(X, np.log(np.maximum(pig, 1e-300)))[0])
    z = load_z(ds)
    Xtr, Ytr, _ = windows(ds, "train", z)
    Xtr, Ytr = Xtr.reshape(-1, L), Ytr.reshape(-1, M)
    Dm = Xtr[:, :L - 1] - Xtr[:, -1:]
    b = np.linalg.solve(Dm.T @ Dm, Dm.T @ (Ytr - Xtr[:, -1:]))
    lo = nmse(X[:, -1:] + (X[:, :L - 1] - X[:, -1:]) @ b)
    li = []
    for cc in range(7):
        fz = LEARN["frozen"][ds]["iK4series"][cc]
        ahi = AnchoredHaar(np.stack([HH @ S_ @ HH.T for S_ in fz["Sig_c"]]))
        li.append(nmse(ahi.mean(X, np.log(np.maximum(fz["pi"], 1e-300)))[0]).mean())
    t4[ds] = dict(g_EB=float(lg.mean()), g_minus_f=float((lg - base["f"]).mean()),
                  g_minus_f_se=float((lg - base["f"]).std(ddof=1) / np.sqrt(n)),
                  ols_noint=float(lo.mean()), i_iK4series_mean_over_series=float(np.mean(li)),
                  i_iK4series_range_over_series=[float(min(li)), float(max(li))])
    log("T4", ds, t4[ds])
out["T4_two_sided"] = t4
out["seconds"] = time.time() - t0
json.dump(out, open(VD + "/v_theory_results.json", "w"), indent=2)
log("done")
