"""Exp 1 (R02/R09): prior misspecification with out-of-bank mechanisms.

For each test mechanism we draw N_TEST independent windows (L=16, M=8,
measurement-noise variance 0.1 unless stated) and compare, on the SAME
windows (paired), the 7-mechanism bank Bayes mixture predictor, the bank best
linear predictor, a location-scale-equivariant version of the bank (steelman),
naive / local baselines, and references for the true mechanism:
  oracle   exact conditional mean of the true law (Gaussian, or the exact finite
           Gaussian mixture for the level-shift process); for non-Gaussian
           linear processes the true best linear predictor (exact second moments)
  TL       OLS (136 params) fitted on N_REF fresh windows of the true process
           (= best affine predictor of the true process up to MC error)
  NL       process-specific nonlinear regression (polynomial + hinge features),
           fitted on N_REF fresh windows (nonlinear cases only; NOT an oracle)
Seeds: SeedSequence(20261205).spawn(...) in fixed case order.
Usage: python exp1_misspec.py  (prints tables; writes results/exp1_misspec.json)
"""
import json
import time
from itertools import combinations_with_replacement

import numpy as np

from common import (get_bank, bank_linear, component, gaussian_windows, sample,
                    bayes_prediction, ls_equivariant, k_ar, k_cos, k_trend, k_rw,
                    noise, T, L, M, LAG, SHORT, pred_zero, pred_last, pred_mean,
                    pred_drift, pred_seasonal, pred_local_ar, row_mse, mse_se,
                    paired, post_diag, fit_linear, HERE)

N_TEST = 20000
N_REF = 200000
SEED = 20261205
bank, pi = get_bank()
A_LIN, _ = bank_linear(bank, pi)
NOISE_SD = np.sqrt(0.1)


# ----------------------------------------------------------------------------
# Generators
# ----------------------------------------------------------------------------
def gaussian_case(cov, desc):
    comp = component(cov)
    return dict(desc=desc, kind="gaussian",
                gen=lambda n, rng: gaussian_windows(comp["covariance"], n, rng),
                oracle=lambda X: X @ comp["A"].T)


def level_shift_case():
    taus = np.arange(-14, 9)                       # shift time uniform on -14..8
    comps = []
    for tau in taus:
        u = (T >= tau).astype(float)
        comps.append(component(np.ones((len(T), len(T))) + 4.0 * np.outer(u, u) + noise()))
    probs = np.full(len(comps), 1.0 / len(comps))
    return dict(desc="level a~N(0,1) + shift D~N(0,4) at tau~U{-14..8} (exact mixture oracle)",
                kind="gaussian_mixture",
                gen=lambda n, rng: sample(comps, probs, n, rng)[0],
                oracle=lambda X: bayes_prediction(X, comps, probs)[0])


def ar_t_innov(n, rng, phi=0.85, burn=300):
    scale = np.sqrt((1 - phi ** 2) / 3.0)          # t(3) has variance 3
    x = np.zeros(n)
    for _ in range(burn):
        x = phi * x + scale * rng.standard_t(3, size=n)
    out = np.empty((n, len(T)))
    for j in range(len(T)):
        x = phi * x + scale * rng.standard_t(3, size=n)
        out[:, j] = x
    return out + NOISE_SD * rng.normal(size=out.shape)


def ar_t_obs(n, rng, phi=0.85):
    lat = gaussian_windows(k_ar(phi), n, rng)
    return lat + np.sqrt(0.1 / 3.0) * rng.standard_t(3, size=lat.shape)


def logistic_raw(n, rng):
    x = np.sin(np.pi * rng.uniform(size=n) / 2) ** 2   # invariant arcsine law
    out = np.empty((n, len(T)))
    for j in range(len(T)):
        out[:, j] = x
        x = 4 * x * (1 - x)
    z = (out - 0.5) * 2 * np.sqrt(2)                   # exact mean 0, var 1
    return z + NOISE_SD * rng.normal(size=z.shape)


SETAR_CONST = {}


def setar_latent(n, rng, burn=300):
    x = np.zeros(n)
    for _ in range(burn):
        x = np.where(x <= 0, 0.9 * x, -0.6 * x) + rng.normal(size=n)
    out = np.empty((n, len(T)))
    for j in range(len(T)):
        x = np.where(x <= 0, 0.9 * x, -0.6 * x) + rng.normal(size=n)
        out[:, j] = x
    return out


def setar(n, rng):
    lat = setar_latent(n, rng)
    z = (lat - SETAR_CONST["mean"]) / SETAR_CONST["sd"]
    return z + NOISE_SD * rng.normal(size=z.shape)


def nonlinear_features(X, q=4, deg=4, hinges=(-1.0, 0.0, 1.0)):
    Z = X[:, -q:]
    cols = [X[:, :L - q]]                               # earlier history, linear
    for d in range(1, deg + 1):
        for idx in combinations_with_replacement(range(q), d):
            cols.append(np.prod(Z[:, list(idx)], axis=1)[:, None])
    for c in hinges:
        cols.append(np.maximum(Z - c, 0.0))
    return np.column_stack(cols)


# ----------------------------------------------------------------------------
# Case list (fixed order -> fixed seeds)
# ----------------------------------------------------------------------------
def chirp_cov():
    f = np.linspace(1 / 8, 1 / 7, len(T))              # frequency drifts 1/8 -> 1/7
    theta = 2 * np.pi * np.concatenate([[0.0], np.cumsum(f[1:])])
    return np.cos(theta[:, None] - theta[None, :])


def growing_seasonal_cov():
    g = 0.5 + (T + 15) / 15.0                          # amplitude 0.5 -> 2.03
    return np.outer(g, g) * k_cos(8)


def build_cases():
    in_mix = dict(desc="IN-BANK 7-mechanism mixture (sanity row; oracle = ID oracle)",
                  kind="inbank_mixture")
    cases = [
        ("inbank_mixture", in_mix),
        ("inbank_white", dict(gaussian_case(bank[0]["covariance"], "IN-BANK white only (negative control)"))),
        ("AR(0.5)", gaussian_case(k_ar(0.5) + noise(), "AR(1) phi=0.5, latent var 1")),
        ("AR(0.95)", gaussian_case(k_ar(0.95) + noise(), "AR(1) phi=0.95, latent var 1")),
        ("RW q=0.1", gaussian_case(k_rw(0.1) + noise(), "random walk, X_-15~N(0,1), incr var 0.1")),
        ("RW q=1", gaussian_case(k_rw(1.0) + noise(), "random walk, X_-15~N(0,1), incr var 1")),
        ("periodic P=7", gaussian_case(k_cos(7) + noise(), "cos kernel period 7")),
        ("periodic P=12", gaussian_case(k_cos(12) + noise(), "cos kernel period 12")),
        ("chirp 8->7", gaussian_case(chirp_cov() + noise(), "Gaussian-amplitude sinusoid, freq drifts 1/8->1/7")),
        ("trend x10 slope", gaussian_case(k_trend(0.6, 4.0) + noise(), "linear trend, slope variance x10")),
        ("trend+season (sum)", gaussian_case(0.5 * k_trend() + 0.5 * k_cos(8) + noise(),
                                             "0.5*trend + 0.5*periodic(8) (additive composition)")),
        ("random level sd3 + AR+", gaussian_case(9.0 + k_ar(0.85) + noise(),
                                                 "level c~N(0,9) + AR(0.85)")),
        ("mult. seasonal (growing amp)", gaussian_case(growing_seasonal_cov() + noise(),
                                                       "period-8 seasonal x amplitude 0.5->2.03")),
        ("level shift", level_shift_case()),
        ("AR+ t3 innovations", dict(desc="AR(0.85), Student-t(3) innovations, var matched",
                                    kind="linear_nongaussian", gen=ar_t_innov,
                                    oracle=lambda X: X @ bank[1]["A"].T)),
        ("AR+ t3 obs noise", dict(desc="AR(0.85) Gaussian latent, t(3) measurement noise var 0.1",
                                  kind="linear_nongaussian", gen=ar_t_obs,
                                  oracle=lambda X: X @ bank[1]["A"].T)),
        ("logistic map r=4", dict(desc="standardised logistic map r=4 (ACF = 0) + noise 0.1",
                                  kind="nonlinear", gen=logistic_raw,
                                  oracle=lambda X: np.zeros((len(X), M)))),
        ("SETAR", dict(desc="SETAR: 0.9x if x<=0 else -0.6x, N(0,1) innov., standardised + noise 0.1",
                       kind="nonlinear", gen=setar, oracle=None)),
        ("AR+ x5", gaussian_case(25.0 * bank[1]["covariance"], "in-bank AR+ window scaled x5")),
        ("periodic x5", gaussian_case(25.0 * bank[3]["covariance"], "in-bank periodic window scaled x5")),
        ("RBF x5", gaussian_case(25.0 * bank[5]["covariance"], "in-bank RBF window scaled x5")),
    ]
    return cases


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    seed = args.seed
    t0 = time.time()
    rng_const = np.random.default_rng(np.random.SeedSequence(SEED + 1))
    lat = setar_latent(400000, rng_const)
    SETAR_CONST.update(mean=float(lat.mean()), sd=float(lat.std()))
    print(f"SETAR standardisation constants: mean={SETAR_CONST['mean']:.4f} sd={SETAR_CONST['sd']:.4f}")
    cases = build_cases()
    seqs = np.random.SeedSequence(seed).spawn(2 * len(cases))
    results = {}
    header = (f"{'case':30s} {'oracle':>8s} {'TL':>8s} {'NL':>8s} {'bankBayes':>15s} {'bankLin':>8s}"
              f" {'bankLS':>8s} {'zero':>8s} {'last':>8s} {'mean':>8s} {'drift':>8s} {'SN8':>8s}"
              f" {'SNtrue':>8s} {'AR1':>8s} {'AR2':>8s} {'AR3':>9s}")
    print(header)
    for ci, (name, case) in enumerate(cases):
        rng_test = np.random.default_rng(seqs[2 * ci])
        rng_ref = np.random.default_rng(seqs[2 * ci + 1])
        if case["kind"] == "inbank_mixture":
            W_all, ids = sample(bank, pi, N_TEST, rng_test)
            Xf = W_all
            oracle_pred = np.einsum("nhi,ni->nh", np.stack([it["A"] for it in bank])[ids], Xf[:, :L])
            ref_all, _ = sample(bank, pi, N_REF, rng_ref)
        else:
            Xf = case["gen"](N_TEST, rng_test)
            ref_all = case["gen"](N_REF, rng_ref)
            oracle_pred = None if case["oracle"] is None else case["oracle"](Xf[:, :L])
        X, Y = Xf[:, :L], Xf[:, L:]
        preds = {}
        if oracle_pred is not None:
            preds["oracle"] = oracle_pred
        coef = fit_linear(ref_all[:, :L], ref_all[:, L:])
        preds["TL"] = np.column_stack((np.ones(len(X)), X)) @ coef
        if case["kind"] == "nonlinear":
            Fr = nonlinear_features(ref_all[:, :L])
            nl_coef = np.linalg.lstsq(np.column_stack((np.ones(len(Fr)), Fr)), ref_all[:, L:], rcond=None)[0]
            preds["NL"] = np.column_stack((np.ones(len(X)), nonlinear_features(X))) @ nl_coef
            del Fr
        mean, var, Wp, experts = bayes_prediction(X, bank, pi)
        preds["bankBayes"] = mean
        preds["bankLin"] = X @ A_LIN.T
        preds["bankLS"] = ls_equivariant(X, bank, pi)[0]
        preds["zero"] = pred_zero(X)
        preds["last"] = pred_last(X)
        preds["mean"] = pred_mean(X)
        preds["drift"] = pred_drift(X)
        preds["SN8"] = pred_seasonal(X, 8)
        ptrue = {"periodic P=7": 7, "periodic P=12": 12, "chirp 8->7": 7}.get(name)
        if ptrue is not None:
            preds["SNtrue"] = pred_seasonal(X, ptrue)
        for p in (1, 2, 3):
            preds[f"AR{p}"] = pred_local_ar(X, p)
        stats = {k: mse_se(Y, v) for k, v in preds.items()}
        naive_keys = ["zero", "last", "mean", "drift", "SN8", "AR1", "AR2", "AR3"] + \
                     (["SNtrue"] if "SNtrue" in preds else [])
        best_naive = min(naive_keys, key=lambda k: stats[k][0])
        single = {SHORT[k]: mse_se(Y, experts[:, k])[0] for k in range(len(bank))}
        res = dict(desc=case["desc"], kind=case["kind"], n=N_TEST,
                   mse={k: dict(mse=v[0], se=v[1]) for k, v in stats.items()},
                   best_naive=best_naive,
                   paired_bankBayes_minus=dict(
                       {k: dict(zip(("mean", "se"), paired(Y, mean, preds[k])))
                        for k in ["bankLin", "bankLS", best_naive, "last", "zero"]
                        + (["oracle"] if "oracle" in preds else []) + ["TL"]}),
                   single_expert_mse=single,
                   posterior=post_diag(Wp),
                   predicted_var_mean=float(var.mean()),
                   calibration_ratio_realized_over_predicted=float(stats["bankBayes"][0] / var.mean()),
                   n_windows_bankBayes_worse_than_last=float(
                       (row_mse(Y, mean) > row_mse(Y, preds["last"])).mean()))
        if "oracle" in preds and case["kind"] in ("gaussian", "gaussian_mixture", "inbank_mixture"):
            res["excess_identity_check"] = dict(
                mse_diff=stats["bankBayes"][0] - stats["oracle"][0],
                mean_sq_gap=float(np.mean((mean - preds["oracle"]) ** 2)))
        results[name] = res
        g = lambda k: f"{stats[k][0]:8.4f}" if k in stats else f"{'-':>8s}"
        print(f"{name:30s} {g('oracle')} {g('TL')} {g('NL')} {stats['bankBayes'][0]:8.4f}±{stats['bankBayes'][1]:.4f}"
              f" {g('bankLin')} {g('bankLS')} {g('zero')} {g('last')} {g('mean')} {g('drift')} {g('SN8')}"
              f" {g('SNtrue')} {g('AR1')} {g('AR2')} {stats['AR3'][0]:9.4f}", flush=True)

    print("\nPaired differences  MSE(bankBayes) - MSE(other)  [mean ± SE, same windows]")
    for name, r in results.items():
        bn = r["best_naive"]
        pb = r["paired_bankBayes_minus"]
        s = (f"{name:30s} vs bankLin {pb['bankLin']['mean']:+.4f}±{pb['bankLin']['se']:.4f}"
             f" | vs bestNaive[{bn}] {pb[bn]['mean']:+.4f}±{pb[bn]['se']:.4f}"
             f" | vs last {pb['last']['mean']:+.4f}±{pb['last']['se']:.4f}"
             f" | vs bankLS {pb['bankLS']['mean']:+.4f}±{pb['bankLS']['se']:.4f}")
        if "oracle" in pb:
            s += f" | vs oracle {pb['oracle']['mean']:+.4f}±{pb['oracle']['se']:.4f}"
        print(s)

    print("\nPosterior diagnostics (bank gate on the test windows)")
    print(f"{'case':30s} {'meanMaxW':>8s} {'P(maxW>.99)':>11s} {'calib':>7s}  mean posterior weight "
          + " ".join(f"{s:>6s}" for s in SHORT) + "   best single expert")
    for name, r in results.items():
        p = r["posterior"]
        best_single = min(r["single_expert_mse"], key=r["single_expert_mse"].get)
        print(f"{name:30s} {p['mean_max_weight']:8.3f} {p['frac_max_weight_gt_0p99']:11.3f}"
              f" {r['calibration_ratio_realized_over_predicted']:7.2f}  {'':21s}"
              + " ".join(f"{w:6.3f}" for w in p["mean_weight"])
              + f"   {best_single} ({r['single_expert_mse'][best_single]:.4f})")
    out = HERE / "results" / ("exp1_misspec.json" if seed == SEED else f"exp1_misspec_seed{seed}.json")
    out.write_text(json.dumps(dict(config=dict(N_TEST=N_TEST, N_REF=N_REF, SEED=seed,
                                               setar_const=SETAR_CONST),
                                   results=results), indent=1))
    print(f"\nwrote {out}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
