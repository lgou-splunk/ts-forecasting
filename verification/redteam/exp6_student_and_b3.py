"""Exp 6 (B3.2, B3.8): zero-covariance mixture with a Bayes gain, and the TRAINED student off-prior.

(1) B3.2. Two mechanisms with zero pooled cross-covariance but a large Bayes gain:
    k=1: the bank's AR+ window law  Sigma = [[C, B'], [B, D]]            (pi_1 = 0.8)
    k=2: c^2 * law of (x, -y), c = 2: [[4C, -4B'], [-4B, 4D]]            (pi_2 = 0.2)
    pooled cross-covariance 0.8 B - 0.2*4 B = 0 -> best linear predictor = 0, R_lin = R_0,
    but the gate separates the two scales, so R_Bayes < R_0. Exact R_0 = R_lin and R_oracle;
    R_Bayes by Monte Carlo (n = 200000, seed 20261211).
(2) B3.8. The saved 2023-parameter gated student of the original run
    (original/artifacts/trained_model.npz, loaded read-only with predict_from_saved) on the SAME test
    windows as Exp 1 (identical SeedSequence(20261205) streams; N_TEST = 20000 per case).
    Reports the student's MSE, its paired difference to the exact bank Bayes predictor, the
    approximation gap E||g - m||^2 / M (doc sec. 10 reports 0.004081 in-prior), and the paired
    difference to the best naive baseline of Exp 1.
Usage: python exp6_student_and_b3.py   (writes results/exp6_student_and_b3.json)
"""
import json

import numpy as np

from common import (get_bank, component, sample, bayes_prediction, mse_se, paired, L, M, HERE, REPO,
                    pred_zero, pred_last, pred_mean, pred_drift, pred_seasonal, pred_local_ar)
from closed_form_pipeline import predict_from_saved
import exp1_misspec as e1

MODEL = REPO / "original" / "artifacts" / "trained_model.npz"


def zero_cov_mixture():
    bank, _ = get_bank()
    cov1 = bank[1]["covariance"]
    flip = np.diag(np.r_[np.ones(L), -np.ones(M)])
    c = 2.0
    cov2 = c ** 2 * flip @ cov1 @ flip
    b2 = [component(cov1, "AR+"), component(cov2, "AR+ x2, future sign-flipped")]
    p2 = np.array([c ** 2 / (1 + c ** 2), 1 / (1 + c ** 2)])
    Bbar = p2[0] * cov1[L:, :L] + p2[1] * cov2[L:, :L]
    Dbar = p2[0] * cov1[L:, L:] + p2[1] * cov2[L:, L:]
    R0 = np.trace(Dbar) / M
    Rlin = R0 - 0.0  # Bbar = 0 -> no linear gain
    Roracle = sum(p2[k] * np.trace(it["covariance"][L:, L:] - it["A"] @ it["covariance"][:L, L:]) / M
                  for k, it in enumerate(b2))
    rng = np.random.default_rng(20261211)
    Xf, ids = sample(b2, p2, 200000, rng)
    X, Y = Xf[:, :L], Xf[:, L:]
    mean, var, W, _ = bayes_prediction(X, b2, p2)
    rb = mse_se(Y, mean)
    r0 = mse_se(Y, np.zeros_like(Y))
    d = paired(Y, mean, np.zeros_like(Y))
    acc = float(np.mean(W.argmax(1) == ids))
    print("(1) B3.2 zero pooled cross-covariance, positive Bayes gain")
    print(f"  max|B_bar| = {np.abs(Bbar).max():.1e}  ->  R_lin = R_0 = {R0:.4f} (exact)")
    print(f"  R_Bayes (MC) = {rb[0]:.4f} ± {rb[1]:.4f};  MC zero-predictor MSE {r0[0]:.4f};"
          f"  Bayes - zero (paired) = {d[0]:+.4f} ± {d[1]:.4f}  (z = {d[0] / d[1]:.1f})")
    print(f"  R_oracle = {Roracle:.4f} (exact); gate MAP accuracy {acc:.3f};"
          f" relative Bayes gain over R_lin {1 - rb[0] / R0:.1%}")
    return dict(max_abs_Bbar=float(np.abs(Bbar).max()), R0=float(R0), Rlin=float(Rlin),
                R_bayes_mc=rb, R_oracle=float(Roracle), bayes_minus_zero=d, map_acc=acc)


def student_off_prior():
    bank, pi = e1.bank, e1.pi
    rng_const = np.random.default_rng(np.random.SeedSequence(e1.SEED + 1))
    lat = e1.setar_latent(400000, rng_const)
    e1.SETAR_CONST.update(mean=float(lat.mean()), sd=float(lat.std()))
    cases = e1.build_cases()
    seqs = np.random.SeedSequence(e1.SEED).spawn(2 * len(cases))
    prior = json.loads((HERE / "results" / "exp1_misspec.json").read_text())["results"]
    out = {}
    print("\n(2) B3.8 trained 2023-parameter student (saved model) on the Exp 1 test windows")
    print(f"  {'case':30s} {'student':>15s} {'bankBayes':>8s} {'student-bank':>17s}"
          f" {'E||g-m||^2/M':>12s} {'student - best naive':>24s}")
    for ci, (name, case) in enumerate(cases):
        rng_test = np.random.default_rng(seqs[2 * ci])
        if case["kind"] == "inbank_mixture":
            Xf, _ = sample(bank, pi, e1.N_TEST, rng_test)
        else:
            Xf = case["gen"](e1.N_TEST, rng_test)
        X, Y = Xf[:, :L], Xf[:, L:]
        g = predict_from_saved(MODEL, X, "gated")
        m = bayes_prediction(X, bank, pi)[0]
        bn = prior[name]["best_naive"]
        naive = {"zero": pred_zero, "last": pred_last, "mean": pred_mean, "drift": pred_drift,
                 "SN8": lambda Z: pred_seasonal(Z, 8),
                 "SNtrue": lambda Z: pred_seasonal(Z, {"periodic P=7": 7, "periodic P=12": 12,
                                                       "chirp 8->7": 7}[name]),
                 "AR1": lambda Z: pred_local_ar(Z, 1), "AR2": lambda Z: pred_local_ar(Z, 2),
                 "AR3": lambda Z: pred_local_ar(Z, 3)}[bn](X)
        s, b = mse_se(Y, g), mse_se(Y, m)
        # consistency with Exp 1 (same windows): bank Bayes MSE must match the stored value
        assert abs(b[0] - prior[name]["mse"]["bankBayes"]["mse"]) < 1e-9, name
        d_sb = paired(Y, g, m)
        gap = float(np.mean(np.sum((g - m) ** 2, 1)) / M)
        d_sn = paired(Y, g, naive)
        out[name] = dict(student=s, bankBayes=b, student_minus_bank=d_sb, approx_gap=gap,
                         best_naive=bn, student_minus_best_naive=d_sn)
        print(f"  {name:30s} {s[0]:8.4f}±{s[1]:.4f} {b[0]:8.4f} {d_sb[0]:+9.4f}±{d_sb[1]:.4f}"
              f" {gap:12.4f} {d_sn[0]:+9.4f}±{d_sn[1]:.4f} [{bn}]")
    worse = [n for n, r in out.items()
             if r["student_minus_best_naive"][0] / r["student_minus_best_naive"][1] > 5]
    print(f"  -> student worse than the best naive baseline (z>5) in {len(worse)}/{len(out)} cases: {worse}")
    big = [n for n, r in out.items() if r["approx_gap"] > 10 * out["inbank_mixture"]["approx_gap"]]
    print(f"  -> approximation gap > 10x its in-prior value in {len(big)}/{len(out)} cases")
    return out


def main():
    res = dict(zero_cov=zero_cov_mixture(), student=student_off_prior())
    (HERE / "results" / "exp6_student_and_b3.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", HERE / "results" / "exp6_student_and_b3.json")


if __name__ == "__main__":
    main()
