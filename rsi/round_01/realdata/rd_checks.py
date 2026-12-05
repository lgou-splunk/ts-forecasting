"""Synthetic implementation checks for rd_banks (run before touching real data).

C1  reproduce the seed P3 numbers (same seed, same sampler) -> equivariant 0.706761, RevIN 0.724627
C2  location-scale equivariance of the Haar forecaster (b>0 and b<0) on the library bank
C3  invariance to adding a 11' + 1v' + v1' to the joint covariance (origin of non-stationary kernels)
C4  multivariate-t predictive density == ratio of Haar marginals p_T(x,y)/p_L(x) (single and mixture)
C5  exact frequentist calibration in-prior: PIT ~ U(0,1) for any (c,s) when pi is the true prior
C6  normalisation of the shape density: E_{u~p_k}[1/p_U(u|k)] = 1 (uniform measure has mass 1)
C7  EM recovers a known sparse pi on synthetic in-prior windows; KKT certificate
"""
import json
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/user/ts-forecasting/original")

import numpy as np
from scipy.special import gammaln, logsumexp

from rd_common import L, M
from rd_banks import (HaarBank, RevinProtoBayes, em_weights, library_covariances,
                      prototype_covariances, sample_bank, T)

out = {}
t0 = time.time()

# ---------------- C1 reproduce seed P3 ----------------
from closed_form_pipeline import pattern_bank, sample
bank = pattern_bank(L, M)
pi7 = np.full(7, 1 / 7)
rng = np.random.default_rng(4242)
n = 200_000
Z, ids = sample(bank, pi7, n, rng)
c = rng.normal(0, 10, size=(n, 1))
s = np.exp(rng.uniform(np.log(0.1), np.log(10), size=(n, 1)))
Wd = c + s * Z
X, Y = Wd[:, :L], Wd[:, L:]
pn, pc = prototype_covariances()
hb7 = HaarBank(pc, pn)
mean_eq = np.concatenate([hb7.forecast(X[i:i + 50000], np.log(pi7))[0] for i in range(0, n, 50000)])
mean_rv = np.concatenate([RevinProtoBayes().forecast(X[i:i + 50000])[0] for i in range(0, n, 50000)])
seed = json.load(open("/home/user/ts-forecasting/rsi/seed/equivariant_bayes_output.json"))
eq_nmse = float((np.mean((Y - mean_eq) ** 2, 1) / s[:, 0] ** 2).mean())
rv_nmse = float((np.mean((Y - mean_rv) ** 2, 1) / s[:, 0] ** 2).mean())
out["C1_seed_reproduction"] = dict(
    equivariant_nMSE=eq_nmse, seed_value=seed["equivariant_Bayes_Haar"]["nMSE"],
    abs_diff_equivariant=abs(eq_nmse - seed["equivariant_Bayes_Haar"]["nMSE"]),
    revin_nMSE=rv_nmse, seed_revin=seed["revin_plugin_bank_Bayes"]["nMSE"],
    abs_diff_revin=abs(rv_nmse - seed["revin_plugin_bank_Bayes"]["nMSE"]))
assert out["C1_seed_reproduction"]["abs_diff_equivariant"] < 1e-8
assert out["C1_seed_reproduction"]["abs_diff_revin"] < 1e-8

# ---------------- C2 equivariance on the library bank ----------------
lib = library_covariances()
names = [x[0] for x in lib]
covs = np.stack([x[2] for x in lib])
K = len(covs)
hb = HaarBank(covs, names)
rng = np.random.default_rng(7)
pi_r = rng.dirichlet(np.full(K, 0.5))
Wl, idl = sample_bank(covs, pi_r, 4000, rng)
Xl = Wl[:, :L]
m0 = hb.forecast(Xl, np.log(pi_r))[0]
errs = []
for a0, b0 in [(3.7, -2.2), (-11.0, 0.013), (250.0, 41.0)]:
    m1 = hb.forecast(a0 + b0 * Xl, np.log(pi_r))[0]
    errs.append(float(np.max(np.abs(m1 - (a0 + b0 * m0))) / max(1.0, abs(a0) + abs(b0))))
out["C2_equivariance_max_rel_err"] = max(errs)
assert max(errs) < 1e-9, errs

# ---------------- C3 invariance to a 11' + 1v' + v1' ----------------
one = np.ones(T)
vv = 0.1 * np.random.default_rng(3).normal(size=T)   # a11'+1v'+v1' = rank-1 PSD - vv'/a
base = covs[names.index("RW+noise(0.3)")]
alt = base + 50.0 * np.outer(one, one) + np.outer(one, vv) + np.outer(vv, one)
alt = alt + 1e-9 * np.eye(T)
assert np.linalg.eigvalsh(alt).min() > 0
hb_a, hb_b = HaarBank(base[None]), HaarBank(alt[None])
ma = hb_a.forecast(Xl, np.zeros(1), return_all=True)
mb = hb_b.forecast(Xl, np.zeros(1), return_all=True)
la = hb_a.shape_loglik(Xl)[0]
lb = hb_b.shape_loglik(Xl)[0]
out["C3_origin_invariance"] = dict(mean_max_abs=float(np.max(np.abs(ma[0] - mb[0]))),
                                   scale_max_rel=float(np.max(np.abs(ma[3] / mb[3] - 1))),
                                   shape_ll_max_abs=float(np.max(np.abs(la - lb))))
assert out["C3_origin_invariance"]["mean_max_abs"] < 1e-6
assert out["C3_origin_invariance"]["shape_ll_max_abs"] < 1e-6


# ---------------- C4 t density vs ratio of Haar marginals ----------------
def haar_lebesgue_logmarg(Wv, Sig):
    """Independent implementation for a generic length n (direct inverse, no centring)."""
    nn = Wv.shape[1]
    P = np.linalg.inv(Sig)
    o = np.ones(nn)
    den = o @ P @ o
    Pt = P - np.outer(P @ o, P @ o) / den
    Q = np.einsum("ni,ij,nj->n", Wv, Pt, Wv)
    return (gammaln((nn - 1) / 2) - np.log(2) - 0.5 * (nn - 1) * np.log(np.pi)
            - 0.5 * np.linalg.slogdet(Sig)[1] - 0.5 * np.log(den) - 0.5 * (nn - 1) * np.log(Q))


Wt = Wl[:500] * 3.0 + 1.5
Xt, Yt = Wt[:, :L], Wt[:, L:]
diffs = []
for k in [0, 1, names.index("RW+noise(0.3)"), names.index("IRW+noise(100)"), names.index("cos24+RW(.1)")]:
    Sig = covs[k] / np.mean(np.diag(covs[k]))
    ref = haar_lebesgue_logmarg(Wt, Sig) - haar_lebesgue_logmarg(Xt, Sig[:L, :L])
    lp = np.full(K, -np.inf)
    lp[k] = 0.0
    got = hb.log_score(Xt, Yt, lp)
    diffs.append(float(np.max(np.abs(got - ref))))
lpt = np.stack([haar_lebesgue_logmarg(Wt, covs[k] / np.mean(np.diag(covs[k]))) for k in range(K)], 1)
lpx = np.stack([haar_lebesgue_logmarg(Xt, (covs[k] / np.mean(np.diag(covs[k])))[:L, :L]) for k in range(K)], 1)
ref_mix = logsumexp(lpt + np.log(pi_r), 1) - logsumexp(lpx + np.log(pi_r), 1)
got_mix = hb.log_score(Xt, Yt, np.log(pi_r))
out["C4_t_density_vs_marginal_ratio"] = dict(single_max_abs=max(diffs),
                                             mixture_max_abs=float(np.max(np.abs(got_mix - ref_mix))))
assert max(diffs) < 1e-7 and out["C4_t_density_vs_marginal_ratio"]["mixture_max_abs"] < 1e-7

# ---------------- C5 exact calibration in-prior ----------------
rng = np.random.default_rng(11)
n5 = 200_000
pit_all, cov80, cov50, cov95 = [], [], [], []
for i in range(0, n5, 25000):
    Wc, _ = sample_bank(covs, pi_r, 25000, rng)
    cc = rng.normal(0, 10, size=(25000, 1))
    ss = np.exp(rng.uniform(np.log(0.1), np.log(10), size=(25000, 1)))
    Wc = cc + ss * Wc
    F = hb.pit(Wc[:, :L], Wc[:, L:], np.log(pi_r))[0]
    pit_all.append(F)
F = np.concatenate(pit_all)
win80 = ((F >= 0.1) & (F <= 0.9)).mean(1)
win50 = ((F >= 0.25) & (F <= 0.75)).mean(1)
win95 = ((F >= 0.025) & (F <= 0.975)).mean(1)
hist = np.histogram(F.ravel(), bins=10, range=(0, 1))[0] / F.size
from scipy.stats import kstest
ks = kstest(F[:, 0], "uniform")
out["C5_inprior_calibration_library_bank_random_pi"] = dict(
    n_windows=n5, coverage80=float(win80.mean()), se80=float(win80.std(ddof=1) / np.sqrt(n5)),
    coverage50=float(win50.mean()), se50=float(win50.std(ddof=1) / np.sqrt(n5)),
    coverage95=float(win95.mean()), se95=float(win95.std(ddof=1) / np.sqrt(n5)),
    pit_decile_freq=hist.round(5).tolist(), ks_step1_pvalue=float(ks.pvalue))
assert abs(win80.mean() - 0.8) < 5 * win80.std(ddof=1) / np.sqrt(n5)

# RevIN plug-in Gaussian mixture on the prototype prior with random (c,s): not exactly calibrated
rng = np.random.default_rng(12)
Wc, _ = sample(bank, pi7, 100_000, rng)
cc = rng.normal(0, 10, size=(100_000, 1))
ss = np.exp(rng.uniform(np.log(0.1), np.log(10), size=(100_000, 1)))
Wc = cc + ss * Wc
rv = RevinProtoBayes()
Fr = np.concatenate([rv.pit(Wc[i:i + 25000, :L], Wc[i:i + 25000, L:])[0] for i in range(0, 100_000, 25000)])
Fh = np.concatenate([hb7.pit(Wc[i:i + 25000, :L], Wc[i:i + 25000, L:], np.log(pi7))[0]
                     for i in range(0, 100_000, 25000)])
c80r = ((Fr >= 0.1) & (Fr <= 0.9)).mean(1)
c80h = ((Fh >= 0.1) & (Fh <= 0.9)).mean(1)
out["C5b_prototype_prior_coverage80"] = dict(
    n_windows=100_000, revin_plugin=float(c80r.mean()), revin_se=float(c80r.std(ddof=1) / np.sqrt(1e5)),
    haar_equivariant=float(c80h.mean()), haar_se=float(c80h.std(ddof=1) / np.sqrt(1e5)))

# ---------------- C6 normalisation of the shape density ----------------
norm = {}
rng = np.random.default_rng(13)
for nm in ["proto:white", "AR1(0.5)", "proto:AR_negative", "RW+noise(3.0)"]:
    k = names.index(nm)
    Wk, _ = sample_bank(covs[k:k + 1], np.ones(1), 200_000, rng)
    llk = HaarBank(covs[k:k + 1]).shape_loglik(Wk[:, :L])[0][:, 0]
    v = np.exp(-llk)
    norm[nm] = dict(mean_inv_density=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))))
out["C6_shape_density_normalisation"] = norm

# ---------------- C7 EM recovers a sparse pi ----------------
rng = np.random.default_rng(14)
true_pi = np.zeros(K)
pick = [names.index(x) for x in ["RW+noise(0.3)", "Matern2.5(l=8)", "proto:periodic", "AR1(0.5)", "IRW+noise(100)"]]
true_pi[pick] = [0.4, 0.25, 0.15, 0.1, 0.1]
Wk, _ = sample_bank(covs, true_pi, 100_000, rng)
LLk = hb.shape_loglik(Wk[:, :L])[0]
est, f, iters, kkt = em_weights(LLk)
out["C7_em_recovery"] = dict(n=100_000, tv_distance=float(0.5 * np.abs(est - true_pi).sum()),
                             est_on_true_support=est[pick].round(4).tolist(),
                             mass_off_support=float(est.sum() - est[pick].sum()),
                             iterations=iters, kkt_gap=kkt, mean_loglik=f)
out["seconds"] = time.time() - t0
print(json.dumps(out, indent=2))
json.dump(out, open(os.path.join(HERE, "checks_output.json"), "w"), indent=2)
