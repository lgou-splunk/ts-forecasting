"""Adversarial check of code_stats-12 (gate optimizer stop is adequate) on an INDEPENDENT replicate:
continue the prototype's exact objective (scaled features, CE + 1e-5/2 ||W_nonbias||^2) from the saved
rep0 solution with ftol=1e-15, gtol=1e-9, maxiter=4000, and compare the approximation term on the
independent 200k test set. Also restarts from ZERO with the tight tolerances (checks that the prototype's
early stop did not land in a different basin; the problem is convex, so it should not)."""
import json
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

import ccommon as cc

cfp = cc.cfp
train, labels = cfp.sample(cc.BANK, cc.PI, 24000, np.random.default_rng(cc.ss(13, 0)))
feats, _ = cfp.quadratic_features(train[:, :cc.L])
scale = feats.std(axis=0)
scale[scale < 1e-8] = 1.0
design = feats / scale
target = np.eye(cc.K)[labels]


def objective(flat):
    W = flat.reshape(design.shape[1], cc.K)
    lg = design @ W
    logp = lg - logsumexp(lg, axis=1, keepdims=True)
    loss = -(target * logp).sum() / len(design)
    grad = design.T @ (np.exp(logp) - target) / len(design)
    pen = W.copy()
    pen[0] = 0.0
    return loss + 1e-5 * np.square(pen).sum() / 2, (grad + 1e-5 * pen).ravel()


with np.load(cc.MODELS / "rep0.npz") as z:
    model = dict(gate=z["gate"], experts=z["experts"], linear=z["linear"])
x0 = (model["gate"] * scale[:, None]).ravel()
f0, g0 = objective(x0)
t0 = time.time()
r1 = minimize(objective, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=4000, ftol=1e-15, gtol=1e-9))
t1 = time.time()
r2 = minimize(objective, np.zeros_like(x0), jac=True, method="L-BFGS-B",
              options=dict(maxiter=4000, ftol=1e-15, gtol=1e-9))
t2 = time.time()
ts = cc.Test()
out = {}
for name, x in (("prototype", x0), ("continued", r1.x), ("from_zero_tight", r2.x)):
    gate = x.reshape(-1, cc.K) / scale[:, None]
    logq, q, ex, g = ts.student(gate, model["experts"])
    kl = np.sum(np.where(ts.w > 0, ts.w * (ts.logw - logq), 0.0), axis=1)
    out[name] = dict(objective=float(objective(x)[0]), gmax=float(np.abs(objective(x)[1]).max()),
                     approx=cc.mean_se(np.mean((g - ts.m) ** 2, axis=1)), KL=cc.mean_se(kl), g=g)
d1 = np.mean((out["continued"]["g"] - ts.m) ** 2, axis=1) - np.mean((out["prototype"]["g"] - ts.m) ** 2, axis=1)
d2 = np.mean((out["from_zero_tight"]["g"] - ts.m) ** 2, axis=1) - np.mean((out["continued"]["g"] - ts.m) ** 2, axis=1)
res = {k: {kk: vv for kk, vv in v.items() if kk != "g"} for k, v in out.items()}
res.update(extra_iterations=int(r1.nit), continued_msg=str(r1.message), from_zero_iterations=int(r2.nit),
           from_zero_msg=str(r2.message), approx_continued_minus_prototype=cc.mean_se(d1),
           approx_fromzero_minus_continued=cc.mean_se(d2), seconds=[t1 - t0, t2 - t1],
           max_abs_W_fromzero_minus_continued=float(np.abs(r2.x - r1.x).max()))
print(json.dumps(res, indent=1))
cc.dump("check_convergence.json", res)
