"""Mutation testing of the prototype's built-in assertions.

Replicates the check section of original/closed_form_pipeline.py::main() on the
document's own streams (seed 20261204, 24k train / 20k test / 4k control) and
injects plausible implementation bugs or prior misspecifications. For each
mutation it reports which of the prototype's assertions would fail.

To avoid retraining the gate (~30 s) for every mutation, the gate and experts are
loaded from original/artifacts/trained_model.npz (bit-identical to the original
run). M0 (no mutation) must reproduce the document's test MSEs exactly.
"""
import json

import numpy as np
from scipy.special import logsumexp

import common as c

cfp = c.cfp
ART = c.REPO / "original" / "artifacts"
REP = json.loads((c.REPO / "original" / "reported_results_C3.json").read_text())
L, H = 16, 8


def make_bank(noise=0.1, drop_logdet=False, s_minus_noise=False):
    bank = cfp.pattern_bank(L, H, noise=noise)
    for it in bank:
        if drop_logdet:
            it["logdet"] = 0.0
        if s_minus_noise:
            it["S"] = it["S"] - 0.1 * np.eye(H)
    return bank


def run(mut):
    orig_posterior = cfp.posterior
    try:
        model_bank = make_bank(drop_logdet=mut == "M5_logdet_dropped_shared",
                               s_minus_noise=mut == "M6_S_without_future_noise")
        sample_noise = {"M7_data_noise_0.12_model_0.10": 0.12,
                        "M7b_data_noise_0.13_model_0.10": 0.13}.get(mut, 0.1)
        sample_bank = make_bank(noise=sample_noise) if sample_noise != 0.1 else model_bank
        if mut == "M3_posterior_tempered_0.5_shared":
            def post(X, bank, probabilities):
                lg = np.stack([np.log(probabilities[k]) - 0.5 * it["logdet"]
                               - 0.5 * np.einsum("ni,ij,nj->n", X, it["precision"], X)
                               for k, it in enumerate(bank)], axis=1) * 0.5
                return np.exp(lg - logsumexp(lg, axis=1, keepdims=True))
            cfp.posterior = post
        if mut == "M4_posterior_uniform":
            cfp.posterior = lambda X, bank, p: np.tile(p, (len(X), 1))
        if mut == "M11_posterior_random_dirichlet":
            rng_bug = np.random.default_rng(0)
            cfp.posterior = lambda X, bank, p: rng_bug.dirichlet(np.ones(len(bank)), size=len(X))
        bank = model_bank
        pi = np.full(len(bank), 1 / len(bank))
        seed_train, seed_test, seed_control = np.random.SeedSequence(c.DOC_SEED).spawn(3)
        train, labels = cfp.sample(sample_bank, pi, 24000, np.random.default_rng(seed_train))
        test, test_labels = cfp.sample(sample_bank, pi, 20000, np.random.default_rng(seed_test))
        X, Y = train[:, :L], train[:, L:]
        Xtest, Ytest = test[:, :L], test[:, L:]
        mixture_cov = sum(p * item["covariance"] for p, item in zip(pi, bank))
        C, B = mixture_cov[:L, :L], mixture_cov[L:, :L]
        Alinear = np.linalg.solve(C, B.T).T
        linear_S = mixture_cov[L:, L:] - Alinear @ B.T
        learned_linear = cfp.fit_linear(X, Y)
        features, indices = cfp.quadratic_features(X)
        test_features, _ = cfp.quadratic_features(Xtest, indices)
        analytic_W = cfp.exact_gate_coefficients(bank, pi, L, indices)
        if mut == "M3_posterior_tempered_0.5_shared":
            analytic_W = analytic_W * 0.5
        if mut == "M4_posterior_uniform":
            analytic_W = np.zeros_like(analytic_W)
        logits = test_features[:256] @ analytic_W
        gate_exact = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        posterior_gap = float(np.max(np.abs(gate_exact - cfp.posterior(Xtest[:256], bank, pi))))
        with np.load(ART / "trained_model.npz") as z:
            trained_gate, learned_experts = z["gate"].copy(), z["experts"].copy()
        if mut == "M8_gate_uniform":
            trained_gate[:] = 0.0
        if mut == "M9_gate_columns_shifted":
            trained_gate = np.roll(trained_gate, 1, axis=1)
        if mut == "M10_experts_shifted":
            learned_experts = np.roll(learned_experts, 1, axis=0)
        logits = test_features @ trained_gate
        learned_weights = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        augmented_test = np.column_stack((np.ones(len(Xtest)), Xtest))
        expert_predictions = np.einsum("ni,kih->nkh", augmented_test, learned_experts)
        learned_mixture = np.einsum("nk,nkh->nh", learned_weights, expert_predictions)
        mean, variance, weights, true_experts = cfp.bayes_prediction(Xtest, bank, pi)
        known_component = true_experts[np.arange(len(Xtest)), test_labels]
        if mut == "M1_oracle_uses_Bayes_mean":
            known_component = mean
        predictions = {
            "zero_mean_baseline": np.zeros_like(Ytest),
            "analytic_best_linear": Xtest @ Alinear.T,
            "trained_linear": augmented_test @ learned_linear,
            "analytic_Bayes_mixture": mean,
            "trained_quadratic_gate_linear_experts": learned_mixture,
            "oracle_with_component_ID": known_component,
        }
        summary = {k: cfp.mse_statistics(Ytest, v) for k, v in predictions.items()}
        exact = dict(zero_mean_risk=float(np.trace(mixture_cov[L:, L:]) / H),
                     best_linear_risk=float(np.trace(linear_S) / H),
                     known_component_oracle_risk=float(sum(p * np.trace(it["S"]) / H for p, it in zip(pi, bank))))
        delta_A = learned_linear[1:].T - Alinear
        pen = (np.square(learned_linear[0]).sum() + np.trace(delta_A @ C @ delta_A.T)) / H
        if mut == "M2_linear_penalty_dropped":
            pen = 0.0
        if mut == "M2b_linear_penalty_x20":
            pen = 20 * pen
        if mut == "M2c_linear_penalty_identity_metric":
            pen = (np.square(learned_linear[0]).sum() + np.sum(delta_A ** 2)) / H
        exact["trained_linear_risk"] = exact["best_linear_risk"] + float(pen)
        res = {}
        res["A1_posterior_formula_256rows"] = posterior_gap < 1e-12
        for name, expected in [("zero_mean_baseline", exact["zero_mean_risk"]),
                               ("analytic_best_linear", exact["best_linear_risk"]),
                               ("oracle_with_component_ID", exact["known_component_oracle_risk"]),
                               ("trained_linear", exact["trained_linear_risk"])]:
            err = abs(summary[name]["mse"] - expected)
            tol = 6 * summary[name]["standard_error"] + 1e-10
            res[f"A2_6SE_{name}"] = bool(err <= tol)
            res[f"_err/tol_{name}"] = round(err / tol, 3)
        disc = ((Ytest - mean) ** 2 - variance).mean(axis=1)
        tol = 6 * disc.std(ddof=1) / np.sqrt(len(Ytest)) + 1e-10
        res["A3_Bayes_variance_identity"] = bool(abs(disc.mean()) <= tol)
        res["_err/tol_variance_identity"] = round(abs(disc.mean()) / tol, 3)
        for name in ("trained_linear", "trained_quadratic_gate_linear_experts"):
            delta = predictions[name] - mean
            approx = np.square(delta).mean(axis=1)
            resid = (((Ytest - predictions[name]) ** 2 - (Ytest - mean) ** 2).mean(axis=1) - approx)
            tol = 6 * resid.std(ddof=1) / np.sqrt(len(Ytest)) + 1e-10
            res[f"A4_gap_identity_{name}"] = bool(abs(resid.mean()) <= tol)
            res[f"_err/tol_gap_{name}"] = round(abs(resid.mean()) / tol, 3)
        white = [bank[0]]
        control, _ = cfp.sample([sample_bank[0]], np.array([1.0]), 4000, np.random.default_rng(seed_control))
        cm, cv, _, _ = cfp.bayes_prediction(control[:, :L], white, np.array([1.0]))
        res["A5_white_control_mean_zero"] = bool(np.max(np.abs(cm)) == 0.0)
        res["A6_white_control_variance"] = bool(np.max(np.abs(cv - (1.1 + 1e-10))) < 1e-12)
        res["A7_oracle_le_linear"] = exact["known_component_oracle_risk"] <= exact["best_linear_risk"] + 1e-12
        res["_gated_mse"] = summary["trained_quadratic_gate_linear_experts"]["mse"]
        res["_bayes_mse"] = summary["analytic_Bayes_mixture"]["mse"]
        res["_oracle_mse"] = summary["oracle_with_component_ID"]["mse"]
        res["_oracle_exact"] = exact["known_component_oracle_risk"]
        if mut == "M0_none":
            for k_, v_ in summary.items():
                assert abs(v_["mse"] - REP["test_metrics"][k_]["mse"]) < 1e-12, k_
        return res
    finally:
        cfp.posterior = orig_posterior


MUTS = {
    "M0_none": "no mutation (must reproduce the document's numbers exactly)",
    "M1_oracle_uses_Bayes_mean": "oracle row silently uses the Bayes mean (test label dropped)",
    "M2_linear_penalty_dropped": "section-7.1 finite-sample penalty omitted from the trained-linear exact risk",
    "M2b_linear_penalty_x20": "section-7.1 penalty off by a factor of 20",
    "M2c_linear_penalty_identity_metric": "7.1 penalty with ||dA||_F^2 instead of tr(dA C dA^T)",
    "M3_posterior_tempered_0.5_shared": "posterior logits multiplied by 0.5 in BOTH gate formula and posterior",
    "M4_posterior_uniform": "posterior replaced by the prior (no mechanism identification), shared",
    "M5_logdet_dropped_shared": "log|C_k| omitted in the bank (shared by gate formula and posterior)",
    "M6_S_without_future_noise": "S_k computed without the future measurement noise (S_k - 0.1 I)",
    "M7_data_noise_0.12_model_0.10": "data generated with noise variance 0.12, model assumes 0.10",
    "M7b_data_noise_0.13_model_0.10": "data generated with noise variance 0.13, model assumes 0.10",
    "M8_gate_uniform": "trained gate replaced by all-zero weights (uniform gating)",
    "M9_gate_columns_shifted": "trained gate columns cyclically shifted (gate routes to wrong expert)",
    "M10_experts_shifted": "experts cyclically shifted relative to gate",
    "M11_posterior_random_dirichlet": "posterior returns random Dirichlet weights (not shared with gate formula)",
}

if __name__ == "__main__":
    results = {}
    for m, desc in MUTS.items():
        r = run(m)
        results[m] = dict(description=desc, **r)
        failed = [k for k, v in r.items() if not k.startswith("_") and v is False]
        print(f"{m:38s} failed assertions: {failed if failed else 'NONE (bug undetected)'}")
        print("    " + ", ".join(f"{k[1:]}={v:.4g}" for k, v in r.items() if k.startswith("_")))
    (c.RESULTS / "mutation_tests.json").write_text(json.dumps(results, indent=2))
