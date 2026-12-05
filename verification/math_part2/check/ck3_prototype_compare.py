"""CHECK 3: comparisons that need the prototype (imported here, only for comparison / to regenerate its
own train and test sets):
  (a) bank matrices and bayes_prediction vs the independent ck_lib predictor (finding 12);
  (b) exact_gate_coefficients (zero-mean specialisation) vs the independent posterior (finding 06);
  (c) the regenerated prototype test set: reported test MSEs, history integral, paired differences
      (findings 12, 16);
  (d) doc line 587 (reloaded model predictions identical to the saved ones);
  (e) finding 10's recommendation: RETRAIN with the zero-mean structural zeros imposed (no linear gate
      rows, no expert intercepts) on the prototype's own training set and compare population
      approximation error with the saved student and with post-hoc zeroing.
Run: python ck3_prototype_compare.py   (~1-3 min, < 1.5 GB)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

import ck_lib as c

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "original"))
import closed_form_pipeline as proto  # noqa: E402  (comparison only)

L, M, K = c.L, c.M, c.K
REP = dict(zero_mean_baseline=1.051699972536698, analytic_best_linear=0.770754710639928,
           trained_linear=0.771363863403707, analytic_Bayes_mixture=0.6023532811101708,
           trained_quadratic_gate_linear_experts=0.6061627454335415, oracle_with_component_ID=0.582481638287965,
           integral=0.6099048003969645, integral_se=0.002451525101295453)


def main():
    t0 = time.time()
    mix = c.Mix(c.all_sigmas())
    bank = proto.pattern_bank(L, M)
    pi = np.full(K, 1 / K)
    print("=" * 96)
    print("CK3-a  prototype bank and bayes_prediction vs independent implementation")
    print("=" * 96)
    for key, mine in (("covariance", mix.Sig), ("A", mix.A), ("S", mix.S), ("precision", mix.P)):
        print(f"   max|{key}_proto - {key}_mine| = {max(np.abs(b[key] - mine[k]).max() for k, b in enumerate(bank)):.2e}")
    print(f"   max|logdet_proto - logdet_mine| = {max(abs(b['logdet'] - mix.logdet[k]) for k, b in enumerate(bank)):.2e}")
    rng = np.random.default_rng(424242)
    Xs = [c.simulate(nm, 25_000, rng)[:, :L] for nm in c.NAMES]
    Xs.append(3.0 * rng.standard_t(df=3, size=(25_000, L)))            # off-distribution, heavy tails
    X = np.concatenate(Xs)
    mP, vP, wP, eP = proto.bayes_prediction(X, bank, pi)
    p = mix.predict(X)
    print(f"   on {len(X)} shared histories (incl. 25k heavy-tailed off-distribution):")
    print(f"   max|dm| = {np.abs(mP - p['m']).max():.2e}, max|dVdiag| = {np.abs(vP - p['Vdiag']).max():.2e}, "
          f"max|dw| = {np.abs(wP - p['w']).max():.2e}, max|dexperts| = {np.abs(eP - p['E']).max():.2e}; "
          f"max|m| = {np.abs(p['m']).max():.1f}")

    print("\n" + "=" * 96)
    print("CK3-b  exact_gate_coefficients (doc line 581 check) vs independent posterior")
    print("=" * 96)
    F, idx = proto.quadratic_features(X)
    Wex = proto.exact_gate_coefficients(bank, pi, L, idx)
    lg = F @ Wex
    wq = np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
    print(f"   linear rows of the analytic gate all zero: {bool(np.all(Wex[1:1 + L] == 0))}; "
          f"max|w_quadgate - w_mine| on {len(X)} histories = {np.abs(wq - p['w']).max():.2e}")
    print("   static: pattern_bank items carry no mean; posterior(), bayes_prediction(), sample(), the mixture")
    print("   covariance (line 193) and the 7.1 penalty (d = intercept) are the mu_k = 0 specialisation.")

    print("\n" + "=" * 96)
    print("CK3-c  prototype test set regenerated with its own sampler (seed 20261204)")
    print("=" * 96)
    seed_train, seed_test, _ = np.random.SeedSequence(20261204).spawn(3)
    train, labels = proto.sample(bank, pi, 24000, np.random.default_rng(seed_train))
    test, tlab = proto.sample(bank, pi, 20000, np.random.default_rng(seed_test))
    Xt, Yt = test[:, :L], test[:, L:]
    pt = mix.predict(Xt)
    sv = np.load(ROOT / "original/artifacts/trained_model.npz")
    Fq = c.quad_features(Xt)
    q = c.softmax(Fq @ sv["gate"])
    aug = np.column_stack((np.ones(len(Xt)), Xt))
    gated = np.einsum("nk,nkh->nh", q, np.einsum("ni,kih->nkh", aug, sv["experts"]))
    cf = mix.closed_forms()
    preds = dict(zero_mean_baseline=np.zeros_like(Yt), analytic_best_linear=Xt @ cf["Alin"].T,
                 trained_linear=aug @ sv["linear"], analytic_Bayes_mixture=pt["m"],
                 trained_quadratic_gate_linear_experts=gated,
                 oracle_with_component_ID=pt["E"][np.arange(len(Xt)), tlab])
    loss = {kk: ((Yt - v) ** 2).mean(1) for kk, v in preds.items()}
    for kk, v in loss.items():
        print(f"   {kk:40s} MSE {v.mean():.16f} (reported {REP[kk]:.16f}; |diff| {abs(v.mean() - REP[kk]):.1e})")
    trv = pt["within"] + pt["ident"]
    print(f"   history integral mean trV/M = {trv.mean():.16f} +- {trv.std(ddof=1) / np.sqrt(len(trv)):.6f} "
          f"(reported {REP['integral']:.16f})")
    d = loss["analytic_Bayes_mixture"] - trv
    print(f"   on these histories: realized Bayes MSE - trV/M = {d.mean():+.6f} +- {d.std(ddof=1) / np.sqrt(len(d)):.6f}")
    for a, b in (("trained_quadratic_gate_linear_experts", "analytic_Bayes_mixture"),
                 ("analytic_Bayes_mixture", "oracle_with_component_ID")):
        dd = loss[a] - loss[b]
        print(f"   paired MSE({a[:20]}) - MSE({b[:20]}) = {dd.mean():+.6f} +- {dd.std(ddof=1) / np.sqrt(len(dd)):.6f}")
    for nm in ("trained_quadratic_gate_linear_experts", "trained_linear"):
        ap = ((preds[nm] - pt["m"]) ** 2).mean(1)
        print(f"   approximation term on test histories, {nm[:22]:22s}: {ap.mean():.6f} +- {ap.std(ddof=1) / np.sqrt(len(ap)):.6f}")

    print("\n" + "=" * 96)
    print("CK3-d  doc line 587: reloaded saved model vs saved forecast examples")
    print("=" * 96)
    ex = np.load(ROOT / "original/artifacts/forecast_examples.npz")
    rel = proto.predict_from_saved(ROOT / "original/artifacts/trained_model.npz", ex["trajectories"][:, :L], "gated")
    print(f"   max|predict_from_saved - forecast_examples['trained']| = {np.abs(rel - ex['trained']).max():.1e} "
          f"(n = {len(rel)} examples)")

    print("\n" + "=" * 96)
    print("CK3-e  retraining with the zero-mean structural zeros imposed (finding 10 recommendation)")
    print("=" * 96)
    Xtr, Ytr = train[:, :L], train[:, L:]
    Ftr, idx = proto.quadratic_features(Xtr)
    t1 = time.time()
    W_full, opt_full = proto.train_gate(Ftr, labels, K, 800)
    print(f"   unconstrained retrain reproduces the saved gate: max|W - W_saved| = {np.abs(W_full - sv['gate']).max():.1e} "
          f"({opt_full['iterations']} iterations, {time.time() - t1:.0f}s)")
    keep = np.r_[0, np.arange(1 + L, Ftr.shape[1])]                 # drop the 16 linear features
    t1 = time.time()
    W_q, opt_q = proto.train_gate(Ftr[:, keep], labels, K, 800)
    print(f"   constrained gate (137 features): {opt_q['iterations']} iterations, {opt_q['message']}, {time.time() - t1:.0f}s")
    W_c = np.zeros_like(sv["gate"])
    W_c[keep] = W_q
    exp_c = np.zeros_like(sv["experts"])
    for k in range(K):
        sel = labels == k
        exp_c[k, 1:] = np.linalg.lstsq(Xtr[sel], Ytr[sel], rcond=None)[0]      # through the origin
    variants = dict(saved=(sv["gate"], sv["experts"]))
    W0 = sv["gate"].copy(); W0[1:1 + L] = 0
    E0 = sv["experts"].copy(); E0[:, 0] = 0
    variants["saved, post-hoc zeroed"] = (W0, E0)
    variants["retrained: constrained gate + intercept-free experts"] = (W_c, exp_c)
    variants["retrained: constrained gate + saved experts"] = (W_c, sv["experts"])
    variants["saved gate + intercept-free experts"] = (sv["gate"], exp_c)
    rng = np.random.default_rng(8642)
    acc = {kk: [] for kk in variants}
    for k, nm in enumerate(c.NAMES):
        for _ in range(4):
            Xf = c.simulate(nm, 50_000, rng)[:, :L]
            mm = mix.predict(Xf)["m"]
            Fq = c.quad_features(Xf)
            a1 = np.column_stack((np.ones(len(Xf)), Xf))
            for kk, (Wg, Ex) in variants.items():
                g = np.einsum("nk,nkh->nh", c.softmax(Fq @ Wg), np.einsum("ni,kih->nkh", a1, Ex))
                acc[kk].append(((g - mm) ** 2).mean(1))
    base = np.concatenate(acc["saved"])
    print(f"   population approximation term E||g - m||^2/M on {len(base)} fresh stratified histories (seed 8642):")
    for kk, v in acc.items():
        v = np.concatenate(v)
        dv = v - base
        print(f"     {kk:55s} {v.mean():.6f} +- {v.std(ddof=1) / np.sqrt(len(v)):.6f};"
              f" paired vs saved {dv.mean():+.2e} +- {dv.std(ddof=1) / np.sqrt(len(dv)):.1e} ({dv.mean() / base.mean():+.1%})")
    print(f"\n   elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
