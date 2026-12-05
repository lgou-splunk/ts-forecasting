"""Adversarial check, part O: many cheap replicates of the two OLS-only components, to test the
verifier's finite-sample THEORY claims with far more replicates than the 5-20 it used.

  (a) linear student: section-7.1 penalty (exact given the fit) vs the sandwich prediction c/n,
      c computed EXACTLY by Isserlis moments (check_static.py S7: c = 16.216), not by MC;
  (b) experts with oracle routing: exact excess sum_k pi_k (||b_k||^2 + tr(dA_k C_k dA_k^T))/M
      vs the Gaussian-design OLS expectation  sum_k pi_k tr(S_k)/M [1/n_k + (1+1/n_k) p/(n_k-p-2)].

The prototype functions sample() and fit_linear() are used exactly as main() uses them; no gate is
trained (the gate does not enter either quantity). Streams: SeedSequence(CHECK_ROOT, (12, n, r)).
"""
import json
import time

import numpy as np

import ccommon as cc

cfp = cc.cfp
S7 = json.loads((cc.RESULTS / "check_static.json").read_text())["S7"]
c_sand = S7["sandwich_constant_exact"]
p = cc.L
trS = np.array([np.trace(it["S"]) for it in cc.BANK])


def expert_theory(nk):
    nk = np.asarray(nk, dtype=float)
    return float(np.sum(cc.PI * trS / cc.H * (1 / nk + (1 + 1 / nk) * p / (nk - p - 2))))


def penalty(theta, A, C):
    dA = theta[1:].T - A
    return float((np.square(theta[0]).sum() + np.trace(dA @ C @ dA.T)) / cc.H)


R = 200
out = {"env": cc.env(), "R": R, "sandwich_constant_exact": c_sand}
t0 = time.time()
for n in (3000, 6000, 12000, 24000, 48000, 96000):
    pen, ex, th = [], [], []
    for r in range(R):
        traj, lab = cfp.sample(cc.BANK, cc.PI, n, np.random.default_rng(cc.ss(12, n, r)))
        X, Y = traj[:, :cc.L], traj[:, cc.L:]
        pen.append(penalty(cfp.fit_linear(X, Y), cc.MOM["A"], cc.MOM["C"]))
        e = 0.0
        for k, it in enumerate(cc.BANK):
            m = lab == k
            e += cc.PI[k] * penalty(cfp.fit_linear(X[m], Y[m]), it["A"], it["C"])
        ex.append(e)
        th.append(expert_theory(np.bincount(lab, minlength=cc.K)))
    pen, ex, th = map(np.array, (pen, ex, th))
    d = ex - th
    row = dict(n=n,
               linear_penalty=dict(mean=float(pen.mean()), se=float(pen.std(ddof=1) / np.sqrt(R)),
                                   sd=float(pen.std(ddof=1)), theory=c_sand / n,
                                   ratio=float(pen.mean() / (c_sand / n)),
                                   z=float((pen.mean() - c_sand / n) / (pen.std(ddof=1) / np.sqrt(R)))),
               expert_excess=dict(mean=float(ex.mean()), se=float(ex.std(ddof=1) / np.sqrt(R)),
                                  sd=float(ex.std(ddof=1)), theory=float(th.mean()),
                                  ratio=float(ex.mean() / th.mean()),
                                  z=float(d.mean() / (d.std(ddof=1) / np.sqrt(R)))))
    out[str(n)] = row
    lp, ee = row["linear_penalty"], row["expert_excess"]
    print(f"n={n:6d} R={R}: linear penalty {lp['mean']:.6g} +- {lp['se']:.2g} (sd {lp['sd']:.2g}) vs c/n {lp['theory']:.6g}"
          f" ratio {lp['ratio']:.4f} z {lp['z']:+.2f} | expert excess {ee['mean']:.6g} +- {ee['se']:.2g} (sd {ee['sd']:.2g})"
          f" vs theory {ee['theory']:.6g} ratio {ee['ratio']:.4f} z {ee['z']:+.2f}  [{time.time() - t0:.0f}s]", flush=True)

# Re-assess the verifier's own replicate means against theory (values copied from its summary.json)
summ = json.loads((cc.VERIFIER / "results" / "summary.json").read_text())
ver = {}
zs = []
for n_, row in summ["by_n"].items():
    v = np.array(row["expert_oracle_routing_excess_exact"]["values"])
    th_ = row["theory_expert_oracle_routing"]
    z = (v.mean() - th_) / (v.std(ddof=1) / np.sqrt(len(v)))
    lv = np.array(row["linear_penalty_7_1"]["values"])
    zl = (lv.mean() - c_sand / int(n_)) / (lv.std(ddof=1) / np.sqrt(len(lv)))
    ver[n_] = dict(reps=len(v), expert_ratio=float(v.mean() / th_), expert_z=float(z),
                   linear_ratio_exact_c=float(lv.mean() / (c_sand / int(n_))), linear_z_exact_c=float(zl))
    zs.append(z)
out["verifier_replicates_vs_theory"] = ver
out["verifier_expert_z_stouffer"] = float(np.sum(zs) / np.sqrt(len(zs)))
print("verifier's replicate means vs theory:", json.dumps(ver, indent=1))
print(f"Stouffer z of the verifier's 6 expert-theory deviations: {out['verifier_expert_z_stouffer']:+.2f}")
cc.dump("check_ols_theory.json", out)
print(f"wrote results/check_ols_theory.json ({time.time() - t0:.0f}s)")
