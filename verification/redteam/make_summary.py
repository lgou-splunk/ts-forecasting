"""Derived numbers for the red-team findings (reads results/*.json; no new randomness except (6)).

(1) Exp 1: bank-Bayes vs best naive per case, z-scores, replication across two seeds.
(2) Exp 1: excess-risk identity MSE(bank) - MSE(oracle) = E||m_bank - m_oracle||^2/M (Gaussian cases).
(3) Exp 1b: pooled scale-sweep rows.
(4) Exp 1c: grid points where bank-Bayes loses to the best naive baseline by > 3 SE.
(5) Exp 3: transfer of the prior certificate; Spearman agreement of VAL-moment certificates with test MSE.
(6) RevIN algebra: row sums A_k 1 of the bank experts (level preservation) and an in-prior check of
    E[y~ | x, k] = A_k x~ + (xbar/s_x)(A_k 1 - 1) (seed 99, 200000 windows per mechanism).
"""
import json

import numpy as np
from scipy.stats import spearmanr

from common import get_bank, bayes_prediction, revin, L, M, SHORT, HERE

R = HERE / "results"


def load(name):
    return json.loads((R / name).read_text())


def main():
    e1 = load("exp1_misspec.json")["results"]
    e1b = load("exp1_misspec_seed31415926.json")["results"]
    print("(1) bank-Bayes minus best naive (paired), two independent seeds")
    print(f"  {'case':30s} {'best naive':>8s} {'diff s1':>17s} {'z1':>6s} {'diff s2':>17s} {'z2':>6s}  verdict")
    worse = []
    for name, r in e1.items():
        bn = r["best_naive"]
        d1 = r["paired_bankBayes_minus"][bn]
        r2 = e1b[name]
        bn2 = r2["best_naive"]
        d2 = r2["paired_bankBayes_minus"][bn2]
        z1, z2 = d1["mean"] / d1["se"], d2["mean"] / d2["se"]
        verdict = ("WORSE than naive" if (z1 > 5 and z2 > 5) else
                   "better than naive" if (z1 < -5 and z2 < -5) else "tie/inconclusive")
        if verdict.startswith("WORSE"):
            worse.append(name)
        print(f"  {name:30s} {bn:>8s} {d1['mean']:+9.4f}±{d1['se']:.4f} {z1:6.1f}"
              f" {d2['mean']:+9.4f}±{d2['se']:.4f} {z2:6.1f}  {verdict} [{bn2}]")
    print(f"  -> bank-Bayes significantly worse than the best naive baseline in {len(worse)}/{len(e1)} cases"
          f" (both seeds, z>5): {worse}")
    rev = [n for n, r in e1.items() if r["paired_bankBayes_minus"]["bankLin"]["mean"]
           / r["paired_bankBayes_minus"]["bankLin"]["se"] > 5]
    print(f"  -> bank-Bayes worse than its OWN best linear predictor (z>5): {rev}")
    print("\n(2) excess identity (Gaussian / exact-mixture oracle cases)")
    for name, r in e1.items():
        if "excess_identity_check" in r:
            c = r["excess_identity_check"]
            o = r["mse"]["oracle"]["mse"]
            print(f"  {name:30s} MSE diff {c['mse_diff']:8.4f}  E||m-m*||^2/M {c['mean_sq_gap']:8.4f}"
                  f"  relative excess over oracle {c['mean_sq_gap'] / o:6.1%}"
                  f"  calib {r['calibration_ratio_realized_over_predicted']:.2f}")

    print("\n(3) scale sweep, pooled over the 7 mechanisms (normalised MSE = MSE/c^2)")
    sc = load("exp1b_scale.json")
    for c in (0.2, 0.5, 1.0, 2.0, 5.0):
        p = sc[f"c={c}|POOLED"]
        n = p["nmse"]
        print(f"  c={c:3.1f}: bankBayes {n['bb']['mse']:.4f} | bankLin {n['bl']['mse']:.4f} | RevIN {n['rv']['mse']:.4f}"
              f" | bankLS {n['ls']['mse']:.4f} | ID-oracle {n['or']['mse']:.4f} | MAP acc {p['map_accuracy']:.3f}"
              f" | mean max w {p['mean_max_weight']:.3f} | confidently wrong {p['frac_confidently_wrong']:.3f}"
              f" | realised/predicted var {p['calibration_ratio']:.2f}")
    w = {c: sc[f"c={c}|white"]["nmse"] for c in (0.2, 0.5, 1.0)}
    for c, n in w.items():
        print(f"  white noise x{c}: bankBayes nMSE {n['bb']['mse']:.4f} vs zero {n['zero']['mse']:.4f}"
              f" -> {n['bb']['mse'] / n['zero']['mse'] - 1:+.1%}")

    print("\n(4) R09 sweep: points where bank-Bayes is worse than the best naive by > 3 SE")
    sw = load("exp1c_param_sweep.json")
    for r in sw:
        d, se = r["bankBayes_minus_best_naive"]
        tag = "WORSE" if d / se > 3 else ("better" if d / se < -3 else "tie")
        print(f"  {r['family']:6s} {r['value']:6.2f}: capture {r['capture_ratio']:+.3f}  bank-best naive"
              f" {d:+.4f}±{se:.4f} [{r['best_naive']}] {tag}")
    n_worse = sum(1 for r in sw if r["bankBayes_minus_best_naive"][0] / r["bankBayes_minus_best_naive"][1] > 3)
    print(f"  -> {n_worse}/{len(sw)} grid points worse than the best naive baseline")

    print("\n(5) ETTh1: transfer of the prior certificate and real-moment certificates")
    e3 = load("exp3_etth1.json")
    for col, r in e3.items():
        t = r["transfer"]
        cert = r["certificates_raw"]
        names = list(cert)
        test = [cert[k]["test_mse_direct"] for k in names]
        val = [cert[k]["val_moment_certificate"] for k in names]
        tr = [cert[k]["train_moment_certificate"] for k in names]
        print(f"  {col}: prior gain {t['prior_rel_gain_bankLin_vs_zero']:.2%} | real bankLin vs global mean"
              f" {t['real_rel_gain_bankLin_vs_global_mean']:+.2%} | RevIN+bankLin vs history mean"
              f" {t['real_rel_gain_RevINbankLin_vs_history_mean']:+.2%} | real OLS vs history mean"
              f" {t['real_rel_gain_OLS_vs_history_mean']:+.2%} | max identity err"
              f" {max(c['abs_identity_error'] for c in cert.values()):.1e} | Spearman(val cert, test)"
              f" {spearmanr(val, test).statistic:.2f}, (train cert, test) {spearmanr(tr, test).statistic:.2f}")
        tab = r["table"]
        best_bank = min(("bankBayes (raw)", "RevIN+bankBayes", "bankLS (equivariant)"), key=lambda k: tab[k]["mse"])
        best_adm_naive = min(("last value", "history mean", "drift", "global mean (0)"), key=lambda k: tab[k]["mse"])
        print(f"      best bank variant {best_bank} {tab[best_bank]['mse']:.4f} | OLS raw {tab['OLS raw (train fit)']['mse']:.4f}"
              f" ({tab['OLS raw (train fit)']['mse'] / tab[best_bank]['mse'] - 1:+.1%}) | best admissible naive"
              f" {best_adm_naive} {tab[best_adm_naive]['mse']:.4f} | posterior(RevIN) white mass"
              f" {r['posterior_revin']['mean'][0]:.3f}")

    print("\n(5b) ETTh1: accuracy of plug-in certificates (moments of an EARLIER split) for the test MSE")
    ratios = []
    for col, r in e3.items():
        cert = r["certificates_raw"]
        row = []
        for k, c in cert.items():
            rv = c["val_moment_certificate"] / c["test_mse_direct"]
            rt = c["train_moment_certificate"] / c["test_mse_direct"]
            ratios += [rv, rt]
            row.append(f"{k} val/test {rv:.2f} train/test {rt:.2f}")
        print(f"  {col}: " + " | ".join(row))
    print(f"  -> certificate / realised test MSE ranges from {min(ratios):.2f} to {max(ratios):.2f}")

    print("\n(6) RevIN algebra on the bank")
    bank, pi = get_bank()
    for k, it in enumerate(bank):
        print(f"  {SHORT[k]:7s} A_k 1 (h=1..8) = " + " ".join(f"{v:6.3f}" for v in it["A"] @ np.ones(L)))
    rng = np.random.default_rng(99)
    worst = 0.0
    for k, it in enumerate(bank):
        Xf = rng.normal(size=(200000, L + M)) @ it["chol"].T
        X, Y = Xf[:, :L], Xf[:, L:]
        Xn, mu, sd = revin(X)
        # E[y | x, k] = A_k x  =>  E[(y - mu)/sd | x, k] = A_k x~ + (mu/sd)(A_k 1 - 1)
        lhs = (X @ it["A"].T - mu) / sd
        rhs = Xn @ it["A"].T + (mu / sd) * (it["A"] @ np.ones(L) - 1)
        worst = max(worst, float(np.abs(lhs - rhs).max()))
    print(f"  identity E[y~|x,k] = A_k x~ + (xbar/s)(A_k1 - 1): max abs error {worst:.1e}")


if __name__ == "__main__":
    main()
