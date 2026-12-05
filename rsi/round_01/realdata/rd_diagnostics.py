"""Diagnostics (descriptive; nothing here feeds back into model selection).

D1  Average posterior mass per mechanism on real windows (train/val/test), per dataset and column:
    prototype bank with uniform pi (forecaster f), and the library under uniform pi and EB pi.
    Reference: on in-prior windows E[w_k(x)] = pi_k exactly (tower property), e.g. 1/7.
D2  Out-of-family test: invariant shape log-likelihood ell_B(x) = log sum_k pi_k p_U(u|k)
    (log Bayes factor of the bank against white noise for the standardized shape u).
    In-prior reference distribution from 100k synthetic windows of the same bank; report the
    fraction of real windows below the in-prior 1% and 0.1% quantiles (in-prior: 1% and 0.1% by
    construction) and the fraction of degenerate (constant-history) windows, where every
    continuous location-scale model assigns probability zero.
D3  What out-of-family windows look like: quantization (number of distinct values in the
    history), single-jump dominance, and their share among columns.
"""
import json
import os
import pickle
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np
from scipy.special import logsumexp

from rd_common import COLUMNS, DATASETS, L, M, load_standardized, split_windows
from rd_banks import HaarBank, T, library_covariances, prototype_covariances, sample_bank

t_start = time.time()
CHUNK = 20000


def log(*a):
    print(f"[{time.time() - t_start:7.1f}s]", *a, flush=True)


FZ = pickle.load(open(os.path.join(HERE, "frozen_params.pkl"), "rb"))
frozen = FZ["frozen"]
lib = library_covariances()
LIB_NAMES = [x[0] for x in lib]
FAMILY = [x[1] for x in lib]
lib_cov = np.stack([x[2] for x in lib])
hb_lib = HaarBank(lib_cov, LIB_NAMES)
PROTO_NAMES, proto_cov = prototype_covariances()
K = len(LIB_NAMES)
learned = None
if os.path.exists(os.path.join(HERE, "frozen_learned.pkl")):
    learned = pickle.load(open(os.path.join(HERE, "frozen_learned.pkl"), "rb"))


def shape_ll(hb, X):
    out, degs = [], []
    for i in range(0, len(X), CHUNK):
        ll, deg = hb.shape_loglik(X[i:i + CHUNK])
        out.append(ll), degs.append(deg)
    return np.concatenate(out), np.concatenate(degs)


def mixture_ll(ll, logpi):
    return logsumexp(ll + logpi[None, :], axis=1)


def posterior(ll, deg, logpi):
    lg = np.where(deg[:, None], logpi[None, :], ll + logpi[None, :])
    return np.exp(lg - logsumexp(lg, axis=1, keepdims=True))


def banks_for(ds):
    fz = frozen[ds]
    b = {"f_proto_uniform": (proto_cov, np.full(7, 1 / 7), "proto"),
         "g_proto_EB": (proto_cov, fz["pi_g"], "proto"),
         "h0_lib_uniform": (lib_cov, np.full(K, 1 / K), "lib"),
         "hA_lib_EB_dataset": (lib_cov, fz["pi_A"], "lib")}
    if learned is not None:
        ch = learned["chosen"]
        lf = learned["frozen"][ds]
        if ch in lf and "Sig_c" in lf[ch]:
            H = learned["H"]
            covs = np.stack([H @ S @ H.T + np.ones((T, T)) for S in lf[ch]["Sig_c"]])
            b["i_learned_" + ch] = (covs, lf[ch]["pi"], "learned")
    return b


out = {"D1_posterior_mass": {}, "D2_out_of_family": {}, "D3_oof_characteristics": {}}
saved = {}
rng = np.random.default_rng(2026)
for ds in DATASETS:
    z, _, _ = load_standardized(ds)
    splits = {s: split_windows(z, ds, s) for s in ("train", "val", "test")}
    Xs = {s: W["X"].reshape(-1, L) for s, W in splits.items()}
    cols = {s: np.tile(np.arange(7), len(W["tau"])) for s, W in splits.items()}
    # ---------------- D1 ----------------
    d1 = {}
    for s in ("train", "val", "test"):
        ll, deg = shape_ll(hb_lib, Xs[s])
        nd = ~deg
        wf = posterior(ll[:, :7], deg, np.log(np.full(7, 1 / 7)))[nd]
        w0 = posterior(ll, deg, np.log(np.full(K, 1 / K)))[nd]
        wA = posterior(ll, deg, np.log(np.maximum(frozen[ds]["pi_A"], 1e-300)))[nd]
        fam = sorted(set(FAMILY))
        d1[s] = dict(
            proto_uniform_mean_posterior=dict(zip(PROTO_NAMES, wf.mean(0).round(4).tolist())),
            proto_uniform_mean_max_posterior=float(wf.max(1).mean()),
            proto_uniform_by_column={COLUMNS[c]: dict(zip(PROTO_NAMES, wf[cols[s][nd] == c].mean(0).round(3).tolist()))
                                     for c in range(7)},
            lib_uniform_family_mass={f: float(w0[:, [k for k in range(K) if FAMILY[k] == f]].sum(1).mean()) for f in fam},
            lib_uniform_top10={LIB_NAMES[k]: round(float(w0.mean(0)[k]), 4) for k in np.argsort(-w0.mean(0))[:10]},
            lib_EB_family_mass={f: float(wA[:, [k for k in range(K) if FAMILY[k] == f]].sum(1).mean()) for f in fam},
            lib_EB_mean_max_posterior=float(wA.max(1).mean()),
            degenerate_frac=float(deg.mean()))
    out["D1_posterior_mass"][ds] = d1
    log(ds, "D1 done")
    # ---------------- D2 ----------------
    d2 = {}
    for bname, (covs, pi, kind) in banks_for(ds).items():
        hb = HaarBank(covs)
        logpi = np.log(np.maximum(pi, 1e-300))
        Wsyn, _ = sample_bank(covs, pi / pi.sum(), 100_000, rng)
        ll_syn, deg_syn = shape_ll(hb, Wsyn[:, :L])
        ell_syn = mixture_ll(ll_syn, logpi)
        q1, q01 = np.quantile(ell_syn, [0.01, 0.001])
        entry = dict(inprior_mean=float(ell_syn.mean()), inprior_q01=float(q1), inprior_q001=float(q01),
                     inprior_sd=float(ell_syn.std()))
        saved[f"{ds}|{bname}|inprior"] = ell_syn[:20000].astype(np.float32)
        for s in ("train", "val", "test"):
            ll, deg = shape_ll(hb, Xs[s])
            ell = mixture_ll(ll[~deg], logpi)
            if s == "test":
                saved[f"{ds}|{bname}|test"] = ell.astype(np.float32)
            entry[s] = dict(mean=float(ell.mean()), median=float(np.median(ell)),
                            frac_below_q01=float((ell < q1).mean()), frac_below_q001=float((ell < q01).mean()),
                            frac_above_inprior_q99=float((ell > np.quantile(ell_syn, 0.99)).mean()),
                            degenerate_frac=float(deg.mean()),
                            frac_below_q01_by_column={COLUMNS[c]: float((ell[cols[s][~deg] == c] < q1).mean())
                                                      for c in range(7)})
            if bname == "hA_lib_EB_dataset" and s == "test":
                Xn = Xs[s][~deg]
                oof = ell < q1
                ndist = np.array([len(np.unique(r)) for r in Xn])
                dif = np.abs(np.diff(Xn, axis=1))
                jump_share = dif.max(1) / np.maximum(dif.sum(1), 1e-300)
                out["D3_oof_characteristics"][ds] = dict(
                    n_oof=int(oof.sum()), n_windows=int(len(oof)),
                    median_distinct_values_oof=float(np.median(ndist[oof])) if oof.any() else None,
                    median_distinct_values_in=float(np.median(ndist[~oof])),
                    frac_le4_distinct_oof=float((ndist[oof] <= 4).mean()) if oof.any() else None,
                    frac_le4_distinct_in=float((ndist[~oof] <= 4).mean()),
                    median_jump_share_oof=float(np.median(jump_share[oof])) if oof.any() else None,
                    median_jump_share_in=float(np.median(jump_share[~oof])))
        d2[bname] = entry
        log(ds, "D2", bname, {s: round(entry[s]["frac_below_q01"], 4) for s in ("train", "val", "test")})
    # learned per-series bank: each column against its own in-prior reference
    if learned is not None and learned["chosen"].endswith("series"):
        ch = learned["chosen"]
        H = learned["H"]
        entry = {s: dict(n=0, below01=0, below001=0, deg=0, ell=[]) for s in ("train", "val", "test")}
        syn_all, test_all = [], []
        for c in range(7):
            fzc = learned["frozen"][ds][ch][c]
            covs = np.stack([H @ S @ H.T + np.ones((T, T)) for S in fzc["Sig_c"]])
            pi = fzc["pi"]
            hb = HaarBank(covs)
            logpi = np.log(np.maximum(pi, 1e-300))
            Wsyn, _ = sample_bank(covs, pi / pi.sum(), 30_000, rng)
            ll_syn, _ = shape_ll(hb, Wsyn[:, :L])
            ell_syn = mixture_ll(ll_syn, logpi)
            q1, q01 = np.quantile(ell_syn, [0.01, 0.001])
            syn_all.append(ell_syn[:3000])
            for s in ("train", "val", "test"):
                ll, deg = shape_ll(hb, Xs[s][cols[s] == c])
                ell = mixture_ll(ll[~deg], logpi)
                e = entry[s]
                e["n"] += len(ell); e["below01"] += int((ell < q1).sum()); e["below001"] += int((ell < q01).sum())
                e["deg"] += int(deg.sum())
                if s == "test":
                    test_all.append(ell)
        d2["i_learned_" + ch] = {s: dict(frac_below_q01=entry[s]["below01"] / entry[s]["n"],
                                         frac_below_q001=entry[s]["below001"] / entry[s]["n"],
                                         degenerate_frac=entry[s]["deg"] / (entry[s]["n"] + entry[s]["deg"]))
                                 for s in ("train", "val", "test")}
        d2["i_learned_" + ch]["note"] = "per-series banks; quantiles from 30k in-prior windows per series"
        saved[f"{ds}|i_learned_{ch}|inprior"] = np.concatenate(syn_all).astype(np.float32)
        saved[f"{ds}|i_learned_{ch}|test"] = np.concatenate(test_all).astype(np.float32)
        log(ds, "D2 learned per-series", {s: round(d2["i_learned_" + ch][s]["frac_below_q01"], 4)
                                          for s in ("train", "val", "test")})
    out["D2_out_of_family"][ds] = d2

out["seconds"] = time.time() - t_start
json.dump(out, open(os.path.join(HERE, "diagnostics_results.json"), "w"), indent=2)
np.savez_compressed(os.path.join(HERE, "diagnostics_shape_ll.npz"), **saved)
log("done")
