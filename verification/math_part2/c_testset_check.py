"""Section 10 test-set numbers vs population values (finding math_part2-16).

The prototype's own test set (20,000 histories) is regenerated with the prototype sampler
(seed 20261204, the second spawned stream, exactly as closed_form_pipeline.py does); this is a
comparison-only use of the prototype. Everything evaluated on it (Bayes mean, posterior variance,
students' predictions) comes from the independent code in this directory plus the saved trained
coefficients. Population values are the high-precision numbers printed by b_bayes_risk.py
(4.2M stratified fresh histories) and the closed forms (B3).

Run:  python c_testset_check.py   (~5 s)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
import mechanisms as mech  # noqa: E402
from gmix import GaussMixForecaster, quad_features, softmax_rows  # noqa: E402

L, M, K = mech.L_HIST, mech.M_FUT, len(mech.NAMES)
PI = np.full(K, 1.0 / K)

# population values (closed forms from B3; MC values from b_bayes_risk.log, 4.2M stratified histories)
POP = {"zero_mean": (1.0493333334333333, 0.0), "analytic_linear": (0.7739203192753173, 0.0),
       "trained_linear": (0.7746082813085875, 0.0), "Bayes": (0.608656, 0.000021),
       "gated": (0.612855, 0.000022), "oracle": (0.5883205228602483, 0.0)}
POP_APX = {"gated": (0.004199, 0.000008), "trained_linear": (0.166001, 0.000053)}
REPORTED = {"zero_mean": 1.051699972536698, "analytic_linear": 0.770754710639928,
            "trained_linear": 0.771363863403707, "Bayes": 0.6023532811101708,
            "gated": 0.6061627454335415, "oracle": 0.582481638287965}
REPORTED_APX = {"gated": 0.0040814775314293355, "trained_linear": 0.1687680258056387}


def mse(v):
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def main():
    Sig = np.stack([mech.covariance(n) for n in mech.NAMES])
    model = GaussMixForecaster(PI, np.zeros((K, L + M)), Sig, L)
    saved = np.load(ROOT / "original" / "artifacts" / "trained_model.npz")

    sys.path.insert(0, str(ROOT / "original"))
    import closed_form_pipeline as proto          # comparison-only: regenerate the prototype test set
    bank = proto.pattern_bank(16, 8)
    _, seed_test, _ = np.random.SeedSequence(20261204).spawn(3)
    test, labels = proto.sample(bank, PI, 20000, np.random.default_rng(seed_test))
    x, y = test[:, :L], test[:, L:]

    m, V, w, E = model.predict(x)
    trV = V.mean(1)                                   # (1/M) tr V(x) per history
    aug = np.column_stack((np.ones(len(x)), x))
    lin_tr = aug @ saved["linear"]
    feats, _ = quad_features(x)
    gated = np.einsum("nk,nkh->nh", softmax_rows(feats @ saved["gate"]),
                      np.einsum("ni,kih->nkh", aug, saved["experts"]))
    bl = model.best_linear()
    lin_an = x @ bl["A"].T + bl["b"]
    preds = {"zero_mean": np.zeros_like(y), "analytic_linear": lin_an, "trained_linear": lin_tr,
             "Bayes": m, "gated": gated, "oracle": E[np.arange(len(x)), labels]}

    print("Prototype test set (n=20000) re-evaluated with the independent predictor; "
          "test - population, in units of the test SE")
    print(f"   {'predictor':16s} {'test MSE':>10s} {'reported':>10s} {'test SE':>8s} {'population':>11s} "
          f"{'test-pop':>9s} {'z':>6s}")
    losses = {}
    for name, g in preds.items():
        losses[name] = ((y - g) ** 2).mean(1)
        mu, se = mse(losses[name])
        pop, pop_se = POP[name]
        print(f"   {name:16s} {mu:10.6f} {REPORTED[name]:10.6f} {se:8.5f} {pop:11.6f} {mu - pop:+9.5f} "
              f"{(mu - pop) / np.hypot(se, pop_se):+6.2f}")
    vt, vse = mse(trV)
    print(f"   history-integral trV/M on the test histories: {vt:.6f} +- {vse:.6f} vs population {POP['Bayes'][0]:.6f} "
          f"(z = {(vt - POP['Bayes'][0]) / vse:+.2f}); realized Bayes MSE - trV/M on the same histories: "
          f"{mse(losses['Bayes'] - trV)[0]:+.6f} +- {mse(losses['Bayes'] - trV)[1]:.6f}")
    print("\n   common-mode check: paired differences on the SAME test set (shared innovations cancel)")
    for a, b in (("gated", "Bayes"), ("trained_linear", "Bayes"), ("Bayes", "oracle"), ("analytic_linear", "Bayes")):
        d, dse = mse(losses[a] - losses[b])
        pop = POP[a][0] - POP[b][0]
        print(f"   MSE({a}) - MSE({b}) = {d:+.6f} +- {dse:.6f}; population {pop:+.6f}; z = {(d - pop) / dse:+.2f}")
    print("\n   approximation term E||g - m||^2/M (doc section 10 reports the test-history estimate)")
    for name in ("gated", "trained_linear"):
        a, ase = mse(((preds[name] - m) ** 2).mean(1))
        pop, pop_se = POP_APX[name]
        resid, rse = mse(losses[name] - losses["Bayes"] - ((preds[name] - m) ** 2).mean(1))
        print(f"   {name:15s} test {a:.6f} +- {ase:.6f} (reported {REPORTED_APX[name]:.6f}); population "
              f"{pop:.6f} +- {pop_se:.6f}; z = {(a - pop) / np.hypot(ase, pop_se):+.2f};  identity residual "
              f"MSE(g)-MSE(Bayes)-apx = {resid:+.6f} +- {rse:.6f}")


if __name__ == "__main__":
    main()
