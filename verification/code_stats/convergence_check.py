"""Optimizer-convergence diagnostic for the prototype gate (task 2, 'iterations/convergence').

For selected 24k training replicates, continue the prototype's L-BFGS-B problem
(identical objective: scaled features, CE + 1e-5/2 ||W_nonbias||^2) from the saved
prototype solution with much tighter tolerances (ftol=1e-15, gtol=1e-9, maxiter=4000),
then evaluate both gates on the common test set. If the excess risk changes by much
less than its seed-to-seed spread, the prototype's ftol-based stop is adequate.
Usage: python convergence_check.py s0 s1 n3000_s0 ...  (s<k> = models/n24000_s<k>.npz; n<N>_s<k>; or 'doc')
"""
import json
import re
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import common as c

cfp = c.cfp


def objective_factory(features, labels, classes):
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = features / scale
    target = np.eye(classes)[labels]
    reg = 1e-5

    def objective(flat):  # verbatim logic of the prototype's train_gate objective
        W = flat.reshape(design.shape[1], classes)
        logits = design @ W
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(target * logp).sum() / len(design)
        residual = np.exp(logp) - target
        gradient = design.T @ residual / len(design)
        penalty = W.copy()
        penalty[0] = 0.0
        return loss + reg * np.square(penalty).sum() / 2, (gradient + reg * penalty).ravel()
    return objective, scale


def main():
    tags = sys.argv[1:] or ["s0", "s1"]
    ts = c.TestSet()
    res = {}
    for tag in tags:
        if tag == "doc":
            ss = np.random.SeedSequence(c.DOC_SEED).spawn(3)[0]
            with np.load(c.REPO / "original" / "artifacts" / "trained_model.npz") as z:
                model = dict(gate=z["gate"], experts=z["experts"], linear=z["linear"])
            n_tr = 24000
        else:
            m_ = re.fullmatch(r"(?:n(\d+)_)?s(\d+)", tag)
            n_tr = int(m_.group(1) or 24000)
            ss = c.seed_seq(1, n_tr, int(m_.group(2)))
            model = c.load_model(c.MODELS / f"n{n_tr}_s{m_.group(2)}.npz")
        train, labels = cfp.sample(c.BANK, c.PI, n_tr, np.random.default_rng(ss))
        feats, _ = cfp.quadratic_features(train[:, :c.L])
        obj, scale = objective_factory(feats, labels, c.K)
        x0 = (model["gate"] * scale[:, None]).ravel()
        f0, g0 = obj(x0)
        t0 = time.time()
        r = minimize(obj, x0, jac=True, method="L-BFGS-B",
                     options=dict(maxiter=4000, ftol=1e-15, gtol=1e-9, maxcor=20))
        W2 = r.x.reshape(-1, c.K) / scale[:, None]
        m2 = dict(model, gate=W2)
        out = {}
        for name, mdl in (("prototype", model), ("tight", m2)):
            logq, q, ex, g = c.student_parts(ts, mdl)
            out[name] = dict(gated_minus_bayes=c.paired(ts.loss(g), ts.loss_bayes),
                             approx=c.mean_se(np.mean((g - ts.bayes) ** 2, axis=1)),
                             gate_KL=c.mean_se(c.kl_w_q(ts.logw, logq)))
        d_appr = np.mean((c.student_parts(ts, m2)[3] - ts.bayes) ** 2, axis=1) - \
            np.mean((c.student_parts(ts, model)[3] - ts.bayes) ** 2, axis=1)
        out["approx_tight_minus_prototype"] = c.mean_se(d_appr)
        out["objective_prototype"] = float(f0)
        out["objective_tight"] = float(r.fun)
        out["grad_max_prototype"] = float(np.abs(g0).max())
        out["grad_max_tight"] = float(np.abs(r.jac).max())
        out["extra_iterations"] = int(r.nit)
        out["message"] = str(r.message)
        out["seconds"] = time.time() - t0
        out["max_abs_gate_logit_change_test"] = float(np.abs(ts.features @ (W2 - model["gate"])).max())
        res[tag] = out
        print(f"{tag}: objective {f0:.9f} -> {r.fun:.9f} (gmax {out['grad_max_prototype']:.1e} -> "
              f"{out['grad_max_tight']:.1e}, +{r.nit} it, {out['seconds']:.0f}s, {r.message}); "
              f"KL {out['prototype']['gate_KL'][0]:.5f} -> {out['tight']['gate_KL'][0]:.5f}; "
              f"approx {out['prototype']['approx'][0]:.6f} -> {out['tight']['approx'][0]:.6f} "
              f"(paired diff {out['approx_tight_minus_prototype'][0]:+.6f}+-{out['approx_tight_minus_prototype'][1]:.6f}); "
              f"excess {out['prototype']['gated_minus_bayes'][0]:.5f} -> {out['tight']['gated_minus_bayes'][0]:.5f}",
              flush=True)
    path = c.RESULTS / "convergence_check.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(res)
    path.write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    main()
