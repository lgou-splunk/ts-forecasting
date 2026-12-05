"""Replication of the Bayes-distillation gate result on fresh data: for training seeds s in {1,2}, draw 24k ID-labelled
training histories, fit per-mechanism OLS experts exactly as the prototype, train (a) the ID cross-entropy gate
(prototype objective) and (b) the gate regressed on the closed-form Bayes mean m(X) (experts fixed), and evaluate both on
a common fresh test set (rng 4242, 2e5 histories) with paired SEs."""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "original"))
sys.path.insert(0, HERE)
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features, train_gate, fit_linear
from p2_objectives_denoised import train_gate_target   # analytic-gradient gate regression (FD-checked)

L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
t0 = time.time()
Zt, _ = sample(bank, pi, 200_000, np.random.default_rng(4242))
Xt = Zt[:, :L]
mt, _, wt, ht = bayes_prediction(Xt, bank, pi)
Ft, _ = quadratic_features(Xt)
augt = np.column_stack((np.ones(len(Xt)), Xt))
out = {}
for s in (1, 2):
    train, labels = sample(bank, pi, 24000, np.random.default_rng(np.random.SeedSequence(20261204 + s)))
    X, Y = train[:, :L], train[:, L:]
    experts = np.stack([fit_linear(X[labels == k], Y[labels == k]) for k in range(K)])
    F, _ = quadratic_features(X)
    aug = np.column_stack((np.ones(len(X)), X))
    hh = np.einsum("ni,kih->nkh", aug, experts)
    m_tr = bayes_prediction(X, bank, pi)[0]
    Wce, info_ce = train_gate(F, labels, K, 800)
    Wd, info_d = train_gate_target(F, hh, m_tr, np.zeros_like(Wce))
    hht = np.einsum("ni,kih->nkh", augt, experts)
    res = {}
    vals = {}
    for name, Wg in (("CE", Wce), ("distill_m", Wd)):
        lg = Ft @ Wg
        q = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
        g = np.einsum("nk,nkh->nh", q, hht)
        tot = np.sum((g - mt) ** 2, axis=1) / M
        gate = np.sum(np.einsum("nk,nkh->nh", q - wt, hht) ** 2, axis=1) / M
        vals[name] = (tot, gate)
        res[name] = dict(excess=[float(tot.mean()), float(tot.std(ddof=1) / np.sqrt(len(tot)))],
                         gate_term_II=float(gate.mean()))
    d = vals["distill_m"][0] - vals["CE"][0]
    res["paired_excess_distill_minus_CE"] = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]
    e1 = np.sum(np.einsum("nk,nkh->nh", wt, hht - ht) ** 2, axis=1) / M
    res["expert_term_II"] = float(e1.mean())
    res["info"] = dict(ce=info_ce["iterations"], distill=info_d)
    out[f"seed{s}"] = res
    print(f"[{time.time() - t0:.0f}s] seed {s}: {res}", flush=True)
json.dump(out, open(os.path.join(HERE, "out", "p2_objectives_replicate.json"), "w"), indent=1)
