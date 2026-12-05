"""Verifier: gate-training objectives with fixed learned experts -- own implementation, fresh test set, plus the
missing control 'soft-label CE' (cross-entropy against the exact posterior w(X), i.e. the Rao-Blackwellised ID-CE:
same population objective as ID-CE, no label noise).  This separates 'forecast alignment' from 'label denoising'.

Gates (all: standardised quadratic features, ridge 1e-5 on non-intercept rows, L-BFGS-B, analytic gradients):
  CE_proto   : closed_form_pipeline.train_gate (prototype settings: maxiter 800, ftol 1e-8, gtol 1e-5)
  CE_strict  : same ID-CE objective, strict optimiser (maxiter 4000, ftol 1e-12, gtol 1e-7)
  softCE     : -(1/n) sum_i sum_k w_k(x_i) log q_k(x_i)        (strict optimiser)
  distill_m  : (1/n) sum_i ||sum_k q_k(x_i) hh_k(x_i) - m(x_i)||^2   (strict optimiser)
Training sets: (P) the prototype's 24k set with the prototype's experts; (F) a fresh 24k set (SeedSequence 770011) with
OLS experts re-fitted on it.  Test: fresh 2e5 histories (rng 97531); paired differences of E||g - m||^2 / M.
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features, train_gate, fit_linear
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
sv = np.load("/home/user/ts-forecasting/original/artifacts/trained_model.npz")
W_proto, EX_proto = sv["gate"], sv["experts"]
REG = 1e-5


def fit(objective_kind, F, labels=None, wpost=None, hh=None, target=None, strict=True):
    sc = F.std(axis=0); sc[sc < 1e-8] = 1.0
    Dm = F / sc
    n, d = Dm.shape
    Y1 = np.eye(K)[labels] if labels is not None else None

    def obj(flat):
        Wm = flat.reshape(d, K)
        lg = Dm @ Wm
        logq = lg - logsumexp(lg, axis=1, keepdims=True)
        q = np.exp(logq)
        if objective_kind == "CE":
            loss = -np.sum(Y1 * logq) / n
            dl = (q - Y1) / n
        elif objective_kind == "softCE":
            loss = -np.sum(wpost * logq) / n
            dl = (q - wpost) / n
        elif objective_kind == "distill":
            gg = np.einsum("nk,nkh->nh", q, hh)
            r = gg - target
            loss = np.sum(r * r) / n
            # d loss / d logit_j = 2 q_j <r, hh_j - gg> / n
            dl = 2 * q * (np.einsum("nh,nkh->nk", r, hh) - np.sum(r * gg, axis=1, keepdims=True)) / n
        pen = Wm.copy(); pen[0] = 0.0
        return loss + REG * np.sum(pen * pen) / 2, (Dm.T @ dl + REG * pen).ravel()

    rng = np.random.default_rng(5)
    pt = rng.normal(scale=0.01, size=d * K); dr = rng.normal(size=d * K); dr /= np.linalg.norm(dr)
    fd = (obj(pt + 1e-6 * dr)[0] - obj(pt - 1e-6 * dr)[0]) / 2e-6
    fd_err = abs(fd - obj(pt)[1] @ dr) / max(abs(fd), 1e-12)
    opts = dict(maxiter=4000, ftol=1e-12, gtol=1e-7) if strict else dict(maxiter=800, ftol=1e-8, gtol=1e-5)
    res = minimize(obj, np.zeros(d * K), jac=True, method="L-BFGS-B", options=opts)
    return res.x.reshape(d, K) / sc[:, None], dict(fd_relerr=float(fd_err), nit=int(res.nit), success=bool(res.success),
                                                   msg=str(res.message), fun=float(res.fun),
                                                   gmax=float(np.max(np.abs(res.jac))))


# test set
Zt, _ = sample(bank, pi, 200_000, np.random.default_rng(97531))
Xt = Zt[:, :L]
mt, _, wt, ht = bayes_prediction(Xt, bank, pi)
Ft, idx = quadratic_features(Xt)
augt = np.column_stack((np.ones(len(Xt)), Xt))
logwt = np.log(np.clip(wt, 1e-300, None))


def evaluate(Wg, EXg):
    hh = np.einsum("ni,kih->nkh", augt, EXg)
    lg = Ft @ Wg
    logq = lg - logsumexp(lg, axis=1, keepdims=True)
    q = np.exp(logq)
    g = np.einsum("nk,nkh->nh", q, hh)
    tot = np.sum((g - mt) ** 2, axis=1) / M
    gate = np.sum(np.einsum("nk,nkh->nh", q - wt, hh) ** 2, axis=1) / M
    KL = np.sum(wt * (logwt - logq), axis=1)
    return tot, gate, KL


def ms(v):
    return [float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))]


out = {}
sets = {"P_prototype_set": np.random.SeedSequence(20261204).spawn(3)[0], "F_fresh_set": np.random.SeedSequence(770011)}
for sname, ss in sets.items():
    tr, lab = sample(bank, pi, 24000, np.random.default_rng(ss))
    X, Y = tr[:, :L], tr[:, L:]
    if sname.startswith("P"):
        EXg = EX_proto
    else:
        EXg = np.stack([fit_linear(X[lab == k], Y[lab == k]) for k in range(K)])
    F, _ = quadratic_features(X, idx)
    m_tr, _, w_tr, _ = bayes_prediction(X, bank, pi)
    hh_tr = np.einsum("ni,kih->nkh", np.column_stack((np.ones(len(X)), X)), EXg)
    gates = {}
    Wce, info = train_gate(F, lab, K, 800)
    gates["CE_proto"] = (Wce, dict(nit=info["iterations"], msg=info["message"], gmax=info["gradient_max_abs"]))
    if sname.startswith("P"):
        gates["CE_proto"][1]["max_abs_diff_vs_saved_gate"] = float(np.max(np.abs(Wce - W_proto)))
    gates["CE_strict"] = fit("CE", F, labels=lab)
    gates["softCE"] = fit("softCE", F, wpost=w_tr)
    gates["distill_m"] = fit("distill", F, hh=hh_tr, target=m_tr)
    print(f"[{time.time() - t0:.0f}s] {sname} trained: " + json.dumps({k: v[1] for k, v in gates.items()}), flush=True)
    res = {}
    vals = {}
    for gname, (Wg, info) in gates.items():
        tot, gate, KL = evaluate(Wg, EXg)
        vals[gname] = tot
        res[gname] = dict(info=info, excess=ms(tot), gate_II=ms(gate), dCE=ms(KL))
    for gname in gates:
        if gname != "CE_proto":
            res[f"paired_{gname}_minus_CE_proto"] = ms(vals[gname] - vals["CE_proto"])
    res["paired_distill_minus_softCE"] = ms(vals["distill_m"] - vals["softCE"])
    hh_t = np.einsum("ni,kih->nkh", augt, EXg)
    res["expert_term_II_E1p"] = ms(np.sum(np.einsum("nk,nkh->nh", wt, hh_t - ht) ** 2, axis=1) / M)
    # oracle gate (exact posterior) with these experts = E1' alone
    out[sname] = res
    print(f"[{time.time() - t0:.0f}s] {sname}: " + json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'info'}) for k, v in res.items()}), flush=True)
    json.dump(out, open(os.path.join(HERE, "out_v6_p2_objectives.json"), "w"), indent=1)
out["elapsed_s"] = time.time() - t0
json.dump(out, open(os.path.join(HERE, "out_v6_p2_objectives.json"), "w"), indent=1)
