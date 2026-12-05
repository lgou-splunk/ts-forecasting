#!/usr/bin/env python
"""Adversarial re-test of the verifier's check F / new proposition 4:
"replacing the ID-supervised logistic gate by a generative plug-in QDA gate (same
per-mechanism OLS experts) lowers the approximation term E||g-m||^2/M from 0.004181
to 0.002796 (-33%), as Efron (1975) predicts".

Refutation attempts (fixed seeds, CPU only):
  g2  On the prototype's own training set (regenerated bit-exactly):
      * independent test set (checker's seed, n=100,000) instead of the verifier's;
      * decomposition: true posterior gate + OLS experts / logistic gate + true experts;
      * is the logistic gate optimisation-limited?  Newton's method (exact Hessian)
        from the saved solution to |grad|_max < 1e-10 for the document's ridge 1e-5,
        and for ridge 1e-9 (~ unpenalised MLE);
  g3  Four NEW training sets (checker's seeds): retrain the document's student with the
      document's own train_gate (L-BFGS-B, max_iter 800, ridge 1e-5) and the QDA plug-in
      on the same data; paired comparison on the common test set.

Run from repo root:  python verification/literature/check/adv_gate.py --part g2   (~2-4 min)
                     python verification/literature/check/adv_gate.py --part g3   (~4-6 min)
"""
import os

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "2"

import sys

sys.dont_write_bytecode = True

import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
spec = importlib.util.spec_from_file_location("proto", REPO / "original" / "closed_form_pipeline.py")
proto = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proto)

L, H, K = 16, 8, 7
SEED = 777_2026_12
BANK = proto.pattern_bank(L, H)
PI = np.full(K, 1 / K)


def softmax(z):
    return np.exp(z - logsumexp(z, axis=1, keepdims=True))


def test_set(n=100_000):
    rng = np.random.default_rng(SEED + 20)
    W, z = proto.sample(BANK, PI, n, rng)
    X = W[:, :L]
    m, _, w_true, experts_true = proto.bayes_prediction(X, BANK, PI)
    feats, _ = proto.quadratic_features(X)
    aug = np.column_stack((np.ones(n), X))
    return dict(X=X, m=m, w_true=w_true, experts_true=experts_true, feats=feats, aug=aug)


def approx(T, gate_w, experts_pred):
    g = np.einsum("nk,nkh->nh", gate_w, experts_pred)
    return np.mean((g - T["m"]) ** 2, axis=1)  # per-window ||g-m||^2/M


def summary(a):
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))


def qda_gate(Xtr, labels, Xte):
    q = QuadraticDiscriminantAnalysis(priors=PI, reg_param=0.0).fit(Xtr, labels)
    return q.predict_proba(Xte)


def newton_gate(feats, labels, V0, reg, tol=1e-10, max_iter=40):
    """Exact-Hessian Newton for the prototype's penalised multinomial CE (same
    standardisation and penalty pattern as proto.train_gate)."""
    scale = feats.std(axis=0)
    scale[scale < 1e-8] = 1.0
    Z = feats / scale
    n, F = Z.shape
    T = np.eye(K)[labels]
    mask = np.ones(F)
    mask[0] = 0.0

    def fgp(V):
        lg = Z @ V
        lp = lg - logsumexp(lg, axis=1, keepdims=True)
        P = np.exp(lp)
        f = -(T * lp).sum() / n + reg * np.sum((V * mask[:, None]) ** 2) / 2
        G = Z.T @ (P - T) / n + reg * V * mask[:, None]
        return f, G, P

    V = V0.copy()
    hist = []
    for it in range(max_iter):
        f, G, P = fgp(V)
        gmax = float(np.max(np.abs(G)))
        hist.append((it, f, gmax))
        if gmax < tol:
            break
        Hs = np.zeros((K * F, K * F))
        for k in range(K):
            for l in range(k, K):
                wts = P[:, k] * ((k == l) - P[:, l])
                blk = (Z * wts[:, None]).T @ Z / n
                if k == l:
                    blk += reg * np.diag(mask)
                Hs[k * F:(k + 1) * F, l * F:(l + 1) * F] = blk
                Hs[l * F:(l + 1) * F, k * F:(k + 1) * F] = blk.T
        g = G.T.reshape(-1)  # class-major
        # one exact null direction (common intercept shift); tiny ridge handles it
        step = np.linalg.solve(Hs + 1e-12 * np.eye(K * F), -g).reshape(K, F).T
        t = 1.0
        while True:
            f_new = fgp(V + t * step)[0]
            if f_new <= f + 1e-4 * t * np.sum(G * step) or t < 1e-8:
                break
            t /= 2
        V = V + t * step
    f, G, _ = fgp(V)
    hist.append(("final", f, float(np.max(np.abs(G)))))
    return V / scale[:, None], hist


def part_g2(out):
    t0 = time.time()
    T = test_set()
    print(f"  test windows n={len(T['X'])} (checker seed {SEED + 20})  [{time.time() - t0:.0f}s]")
    s_train, _, _ = np.random.SeedSequence(20261204).spawn(3)
    train, labels = proto.sample(BANK, PI, 24000, np.random.default_rng(s_train))
    Xtr, Ytr = train[:, :L], train[:, L:]
    saved = np.load(REPO / "original" / "artifacts" / "trained_model.npz")
    E_ols = np.einsum("ni,kih->nkh", T["aug"], saved["experts"])
    w_log = softmax(T["feats"] @ saved["gate"])
    w_qda = qda_gate(Xtr, labels, T["X"])
    rows = {
        "doc_student (logistic gate + OLS experts)": approx(T, w_log, E_ols),
        "QDA gate + OLS experts": approx(T, w_qda, E_ols),
        "true posterior gate + OLS experts": approx(T, T["w_true"], E_ols),
        "logistic gate + true experts": approx(T, w_log, T["experts_true"]),
        "QDA gate + true experts": approx(T, w_qda, T["experts_true"]),
    }
    feats_tr, _ = proto.quadratic_features(Xtr)
    scale = feats_tr.std(axis=0)
    scale[scale < 1e-8] = 1.0
    V0 = saved["gate"] * scale[:, None]
    newton = {}
    for reg in (1e-5, 1e-9):
        t1 = time.time()
        Wn, hist = newton_gate(feats_tr, labels, V0, reg)
        print(f"  Newton reg={reg:g}: start f={hist[0][1]:.10f} |g|max={hist[0][2]:.2e} -> "
              f"final f={hist[-1][1]:.10f} |g|max={hist[-1][2]:.2e} after {len(hist) - 1} "
              f"steps [{time.time() - t1:.0f}s]")
        w_n = softmax(T["feats"] @ Wn)
        rows[f"Newton-converged logistic gate (reg {reg:g}) + OLS experts"] = approx(T, w_n, E_ols)
        newton[str(reg)] = dict(f_start=hist[0][1], g_start=hist[0][2], f_final=hist[-1][1],
                                g_final=hist[-1][2], steps=len(hist) - 1,
                                max_abs_gate_prob_change=float(np.max(np.abs(w_n - w_log))))
    res = {}
    base = rows["doc_student (logistic gate + OLS experts)"]
    for name, a in rows.items():
        mu, se = summary(a)
        dmu, dse = summary(base - a)
        res[name] = dict(mean=mu, se=se, paired_diff_vs_doc=dmu, paired_se=dse)
        print(f"  {name:62s} {mu:.6f} +- {se:.6f}   doc minus this: {dmu:+.6f} +- {dse:.6f}")
    out["g2"] = dict(n_test=len(T["X"]), rows=res, newton=newton, seconds=round(time.time() - t0, 1))


def part_g3(out):
    t0 = time.time()
    T = test_set()
    per_seed = []
    for s in range(4):
        t1 = time.time()
        rng = np.random.default_rng(SEED + 100 + s)
        train, labels = proto.sample(BANK, PI, 24000, rng)
        Xtr, Ytr = train[:, :L], train[:, L:]
        feats, _ = proto.quadratic_features(Xtr)
        Wg, info = proto.train_gate(feats, labels, K, 800)
        experts = np.stack([proto.fit_linear(Xtr[labels == k], Ytr[labels == k]) for k in range(K)])
        E = np.einsum("ni,kih->nkh", T["aug"], experts)
        a_log = approx(T, softmax(T["feats"] @ Wg), E)
        a_qda = approx(T, qda_gate(Xtr, labels, T["X"]), E)
        a_tg = approx(T, T["w_true"], E)
        d = a_log - a_qda
        rec = dict(seed=SEED + 100 + s, lbfgs_iterations=info["iterations"], lbfgs_message=info["message"],
                   logistic=summary(a_log), qda=summary(a_qda), true_gate=summary(a_tg),
                   diff=summary(d), ratio=float(a_qda.mean() / a_log.mean()))
        per_seed.append(rec)
        print(f"  seed {rec['seed']}: L-BFGS its={info['iterations']:4d}  logistic {rec['logistic'][0]:.6f}"
              f"  QDA {rec['qda'][0]:.6f}  true-gate {rec['true_gate'][0]:.6f}  "
              f"diff {rec['diff'][0]:+.6f} +- {rec['diff'][1]:.6f}  QDA/logistic {rec['ratio']:.3f}"
              f"  [{time.time() - t1:.0f}s]", flush=True)
    diffs = np.array([r["diff"][0] for r in per_seed])
    ratios = np.array([r["ratio"] for r in per_seed])
    print(f"  across 4 new training seeds: mean diff {diffs.mean():+.6f} (between-seed SE "
          f"{diffs.std(ddof=1) / 2:.6f}); QDA/logistic ratio range {ratios.min():.3f}-{ratios.max():.3f}")
    out["g3"] = dict(per_seed=per_seed, mean_diff=float(diffs.mean()),
                     between_seed_se=float(diffs.std(ddof=1) / 2),
                     ratio_min=float(ratios.min()), ratio_max=float(ratios.max()),
                     seconds=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["g2", "g3"], required=True)
    args = ap.parse_args()
    out = {}
    print("=" * 78 + f"\nGate re-test, part {args.part}\n" + "=" * 78, flush=True)
    {"g2": part_g2, "g3": part_g3}[args.part](out)
    path = HERE / f"adv_gate_{args.part}_results.json"
    path.write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
