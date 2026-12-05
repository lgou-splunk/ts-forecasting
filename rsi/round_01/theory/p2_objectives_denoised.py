"""Gate-training objectives with the learned prototype experts held fixed, same 24k ID-labelled training set as the
prototype, paired evaluation on the same 2e5 fresh test histories as p2_gate.py (rng 777):

  CE          : cross-entropy on mechanism IDs (prototype objective; reproduced exactly)
  MSE_Y       : forecast MSE against the noisy future Y              (population-aligned, high variance)   [p2_gate.py]
  MSE_hZ      : forecast MSE against h_Z(X) = E[Y | X, Z]            (same population minimiser as MSE_Y, since
                E[h_Z(X) | X] = m(X); removes the within-mechanism noise S_Z; uses the ID like CE)
  MSE_m       : forecast MSE against the closed-form Bayes mean m(X)  (distillation; no label noise at all)
Population identities:  E||g - Y||^2 = E||g - m||^2 + const,  E||g - h_Z||^2 = E||g - m||^2 + const',
so all three MSE objectives have the same minimiser over any gate class; they differ only in variance.
"""
import os
import sys
import json
import time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "original"))
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features, train_gate

L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
saved = np.load(os.path.join(ROOT, "original", "artifacts", "trained_model.npz"))
W_proto, Ex = saved["gate"], saved["experts"]
t0 = time.time()
seed_train, _, _ = np.random.SeedSequence(20261204).spawn(3)
train, labels = sample(bank, pi, 24000, np.random.default_rng(seed_train))
Xtr, Ytr = train[:, :L], train[:, L:]
Ftr, _ = quadratic_features(Xtr)
aug = np.column_stack((np.ones(len(Xtr)), Xtr))
hh_tr = np.einsum("ni,kih->nkh", aug, Ex)
m_tr, _, w_tr, h_tr = bayes_prediction(Xtr, bank, pi)
hZ_tr = h_tr[np.arange(len(Xtr)), labels]


def train_gate_target(features, hh_fixed, T, W0, max_iter=4000):
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = features / scale
    reg = 1e-5
    nn = len(design)

    def objective(flat):
        Wm = flat.reshape(design.shape[1], K)
        lg = design @ Wm
        qq = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
        gg = np.einsum("nk,nkh->nh", qq, hh_fixed)
        r = gg - T
        loss = np.sum(r ** 2) / nn
        dl = 2 * qq * (np.einsum("nh,nkh->nk", r, hh_fixed) - np.sum(r * gg, axis=1, keepdims=True)) / nn
        pen = Wm.copy()
        pen[0] = 0.0
        return loss + reg * np.square(pen).sum() / 2, (design.T @ dl + reg * pen).ravel()

    rng_ = np.random.default_rng(93)
    pt = rng_.normal(scale=0.05, size=design.shape[1] * K)
    d = rng_.normal(size=pt.shape)
    d /= np.linalg.norm(d)
    fd_err = abs((objective(pt + 1e-5 * d)[0] - objective(pt - 1e-5 * d)[0]) / 2e-5 - objective(pt)[1] @ d)
    res = minimize(objective, (W0 * scale[:, None]).ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=max_iter, ftol=1e-12, gtol=1e-7))
    return res.x.reshape(design.shape[1], K) / scale[:, None], dict(fd_err=float(fd_err), nit=int(res.nit),
                                                                     success=bool(res.success), train_obj=float(res.fun))


if __name__ == "__main__":
    Wce, info_ce = train_gate(Ftr, labels, K, 800)
    gates = {"CE": (Wce, info_ce)}
    for name, T in (("MSE_hZ", hZ_tr), ("MSE_m", m_tr)):
        for init_name, W0 in (("zero_init", np.zeros_like(Wce)), ("CE_init", Wce)):
            gates[f"{name}_{init_name}"] = train_gate_target(Ftr, hh_tr, T, W0)
            print(f"[{time.time() - t0:.0f}s] {name} {init_name} done {gates[f'{name}_{init_name}'][1]}", flush=True)

    rng = np.random.default_rng(777)
    Zt, _ = sample(bank, pi, 200_000, rng)
    X = Zt[:, :L]
    m, _, w, h = bayes_prediction(X, bank, pi)
    logw = np.log(np.clip(w, 1e-300, None))
    augt = np.column_stack((np.ones(len(X)), X))
    hh = np.einsum("ni,kih->nkh", augt, Ex)
    F, _ = quadratic_features(X)
    res = dict(train_n=24000, test_n=len(X), reproduces_prototype_gate_maxabs=float(np.max(np.abs(Wce - W_proto))))
    vals = {}
    for name, (Wg, info) in gates.items():
        lg = F @ Wg
        logq = lg - logsumexp(lg, axis=1, keepdims=True)
        q = np.exp(logq)
        g = np.einsum("nk,nkh->nh", q, hh)
        tot = np.sum((g - m) ** 2, axis=1) / M
        gate = np.sum(np.einsum("nk,nkh->nh", q - w, hh) ** 2, axis=1) / M
        KL = np.sum(w * (logw - logq), axis=1)
        vals[name] = (tot, gate, KL)
        se = lambda v: float(v.std(ddof=1) / np.sqrt(len(v)))
        res[name] = dict(info=info, excess_total=[float(tot.mean()), se(tot)], gate_term_II=[float(gate.mean()), se(gate)],
                         dCE=[float(KL.mean()), se(KL)])
    for name in gates:
        if name == "CE":
            continue
        dt = vals[name][0] - vals["CE"][0]
        dg = vals[name][1] - vals["CE"][1]
        res[f"paired_total_{name}_minus_CE"] = [float(dt.mean()), float(dt.std(ddof=1) / np.sqrt(len(dt)))]
        res[f"paired_gate_{name}_minus_CE"] = [float(dg.mean()), float(dg.std(ddof=1) / np.sqrt(len(dg)))]
    res["elapsed_s"] = time.time() - t0
    with open(os.path.join(HERE, "out", "p2_objectives_denoised.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
