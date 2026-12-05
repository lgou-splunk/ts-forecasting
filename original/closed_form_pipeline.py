"""A finite Gaussian-prior forecasting pipeline; no deep-learning dependency.

Each train/test item is an independent simulated trajectory. A mechanism ID is
available only during synthetic-data training of the small gated model, never
as a forecasting input. Theory checks are implementation checks, not proofs.
"""
import os
for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_key, "1")

import argparse
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.special import logsumexp


def pattern_bank(context=16, horizon=8, noise=0.1):
    t = np.arange(-context + 1, horizon + 1, dtype=float)
    lag = t[:, None] - t[None, :]
    distance = np.abs(lag)
    periodic = np.cos(2 * np.pi * lag / 8)
    scaled = t / max(context - 1, 1)
    kernels = [
        ("white", np.eye(len(t))),
        ("AR_positive_OU", 0.85 ** distance),
        ("AR_negative", (-0.85) ** distance.astype(int)),
        ("periodic", periodic),
        ("local_periodic", periodic * np.exp(-lag**2 / (2 * 12.0**2))),
        ("RBF", np.exp(-lag**2 / (2 * 3.0**2))),
        ("linear_trend", 0.6 + 0.4 * np.outer(scaled, scaled)),
    ]
    bank = []
    for name, latent in kernels:
        covariance = latent + (noise + 1e-10) * np.eye(len(t))
        chol = np.linalg.cholesky(covariance)
        C = covariance[:context, :context]
        B = covariance[context:, :context]
        V = covariance[context:, context:]
        factor = cho_factor(C, lower=True)
        A = cho_solve(factor, B.T).T
        S = V - A @ B.T
        assert np.linalg.eigvalsh(S).min() > 0
        bank.append(dict(name=name, covariance=covariance, chol=chol,
                         C=C, A=A, S=S,
                         precision=cho_solve(factor, np.eye(context)),
                         logdet=2 * np.log(np.diag(factor[0])).sum()))
    return bank


def sample(bank, probabilities, size, rng):
    ids = rng.choice(len(bank), size=size, p=probabilities)
    dimension = len(bank[0]["covariance"])
    trajectories = np.empty((size, dimension))
    for k, item in enumerate(bank):
        rows = np.flatnonzero(ids == k)
        trajectories[rows] = rng.normal(size=(len(rows), dimension)) @ item["chol"].T
    return trajectories, ids


def posterior(X, bank, probabilities):
    logits = np.stack([
        np.log(probabilities[k]) - 0.5 * item["logdet"]
        - 0.5 * np.einsum("ni,ij,nj->n", X, item["precision"], X)
        for k, item in enumerate(bank)
    ], axis=1)
    return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))


def bayes_prediction(X, bank, probabilities):
    weights = posterior(X, bank, probabilities)
    experts = np.stack([X @ item["A"].T for item in bank], axis=1)
    mean = np.einsum("nk,nkh->nh", weights, experts)
    within = weights @ np.stack([np.diag(item["S"]) for item in bank])
    between = np.einsum("nk,nkh->nh", weights, (experts - mean[:, None, :])**2)
    return mean, within + between, weights, experts


def quadratic_features(X, indices=None):
    if indices is None:
        indices = np.triu_indices(X.shape[1])
    return np.column_stack((np.ones(len(X)), X,
                            X[:, indices[0]] * X[:, indices[1]])), indices


def exact_gate_coefficients(bank, probabilities, context, indices):
    K = len(bank)
    coefficients = np.zeros((1 + context + len(indices[0]), K))
    for k, item in enumerate(bank):
        coefficients[0, k] = np.log(probabilities[k]) - 0.5 * item["logdet"]
        P = item["precision"]
        coefficients[1 + context:, k] = np.where(
            indices[0] == indices[1], -0.5 * P[indices], -P[indices])
    return coefficients


def train_gate(features, labels, classes, max_iter):
    scale = features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    design = features / scale
    target = np.eye(classes)[labels]
    regularization = 1e-5

    def objective(flat):
        W = flat.reshape(design.shape[1], classes)
        logits = design @ W
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(target * logp).sum() / len(design)
        residual = np.exp(logp) - target
        gradient = design.T @ residual / len(design)
        penalty = W.copy()
        penalty[0] = 0.0
        return (loss + regularization * np.square(penalty).sum() / 2,
                (gradient + regularization * penalty).ravel())

    # A directional derivative check validates this nontrivial training path.
    rng = np.random.default_rng(91)
    point = rng.normal(scale=0.005, size=design.shape[1] * classes)
    direction = rng.normal(size=point.shape)
    direction /= np.linalg.norm(direction)
    epsilon = 1e-5
    fd = (objective(point + epsilon * direction)[0]
          - objective(point - epsilon * direction)[0]) / (2 * epsilon)
    analytic = objective(point)[1] @ direction
    derivative_error = float(abs(fd - analytic))
    assert derivative_error < 1e-7, derivative_error
    result = minimize(objective, np.zeros_like(point), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=max_iter, ftol=1e-8, gtol=1e-5))
    W = result.x.reshape(design.shape[1], classes) / scale[:, None]
    return W, dict(success=bool(result.success), iterations=int(result.nit),
                   message=str(result.message), loss=float(result.fun),
                   gradient_max_abs=float(np.max(np.abs(result.jac))),
                   gradient_direction_error=derivative_error)


def fit_linear(X, Y):
    design = np.column_stack((np.ones(len(X)), X))
    return np.linalg.lstsq(design, Y, rcond=None)[0]


def mse_statistics(target, prediction):
    losses = np.mean((target - prediction)**2, axis=1)
    return dict(mse=float(losses.mean()),
                standard_error=float(losses.std(ddof=1) / np.sqrt(len(losses))))


def predict_from_saved(model_path, history, model="gated"):
    """Predict from a saved student. Input: [L] or [batch,L]; no ID needed."""
    values = np.asarray(history, dtype=float)
    single = values.ndim == 1
    X = np.atleast_2d(values)
    with np.load(model_path) as saved:
        context = int(saved["context"])
        if X.ndim != 2 or X.shape[1] != context or not np.isfinite(X).all():
            raise ValueError(f"Expected finite history of shape [batch,{context}]")
        augmented = np.column_stack((np.ones(len(X)), X))
        if model == "linear":
            prediction = augmented @ saved["linear"]
        elif model == "gated":
            features, _ = quadratic_features(X)
            logits = features @ saved["gate"]
            weights = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
            experts = np.einsum("ni,kih->nkh", augmented, saved["experts"])
            prediction = np.einsum("nk,nkh->nh", weights, experts)
        else:
            raise ValueError("model must be 'linear' or 'gated'")
    return prediction[0] if single else prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--train", type=int, default=24000)
    parser.add_argument("--test", type=int, default=20000)
    parser.add_argument("--max-iter", type=int, default=800)
    parser.add_argument("--seed", type=int, default=20261204)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    L, H = 16, 8
    bank = pattern_bank(L, H)
    pi = np.full(len(bank), 1 / len(bank))
    seed_train, seed_test, seed_control = np.random.SeedSequence(args.seed).spawn(3)
    train, labels = sample(bank, pi, args.train, np.random.default_rng(seed_train))
    test, test_labels = sample(bank, pi, args.test, np.random.default_rng(seed_test))
    X, Y = train[:, :L], train[:, L:]
    Xtest, Ytest = test[:, :L], test[:, L:]
    mixture_cov = sum(p * item["covariance"] for p, item in zip(pi, bank))
    C, B = mixture_cov[:L, :L], mixture_cov[L:, :L]
    Alinear = np.linalg.solve(C, B.T).T
    linear_S = mixture_cov[L:, L:] - Alinear @ B.T
    learned_linear = fit_linear(X, Y)
    features, indices = quadratic_features(X)
    test_features, _ = quadratic_features(Xtest, indices)
    analytic_W = exact_gate_coefficients(bank, pi, L, indices)
    logits = test_features[:256] @ analytic_W
    gate_exact = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    posterior_gap = float(np.max(np.abs(gate_exact - posterior(Xtest[:256], bank, pi))))
    assert posterior_gap < 1e-12, posterior_gap
    trained_gate, optimizer = train_gate(features, labels, len(bank), args.max_iter)
    logits = test_features @ trained_gate
    learned_weights = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    learned_experts = np.stack([fit_linear(X[labels == k], Y[labels == k])
                                for k in range(len(bank))])
    augmented_test = np.column_stack((np.ones(len(Xtest)), Xtest))
    expert_predictions = np.einsum("ni,kih->nkh", augmented_test, learned_experts)
    learned_mixture = np.einsum("nk,nkh->nh", learned_weights, expert_predictions)
    mean, variance, weights, true_experts = bayes_prediction(Xtest, bank, pi)
    known_component = true_experts[np.arange(args.test), test_labels]
    predictions = {
        "zero_mean_baseline": np.zeros_like(Ytest),
        "persistence_baseline": np.repeat(Xtest[:, -1:], H, axis=1),
        "analytic_best_linear": Xtest @ Alinear.T,
        "trained_linear": augmented_test @ learned_linear,
        "analytic_Bayes_mixture": mean,
        "trained_quadratic_gate_linear_experts": learned_mixture,
        "oracle_with_component_ID": known_component,
    }
    summary = {name: mse_statistics(Ytest, value) for name, value in predictions.items()}
    exact = dict(
        zero_mean_risk=float(np.trace(mixture_cov[L:, L:]) / H),
        best_linear_risk=float(np.trace(linear_S) / H),
        known_component_oracle_risk=float(sum(p * np.trace(item["S"]) / H
                                             for p, item in zip(pi, bank))),
        Bayes_risk_history_integral_estimate=float(variance.mean()),
        Bayes_risk_history_integral_standard_error=float(
            variance.mean(axis=1).std(ddof=1) / np.sqrt(args.test)),
    )
    # Conditional on fitted coefficients, this is exact even for a mixture:
    # an affine predictor's risk depends only on the joint first two moments.
    delta_A = learned_linear[1:].T - Alinear
    linear_estimation_penalty = (
        np.square(learned_linear[0]).sum()
        + np.trace(delta_A @ C @ delta_A.T)) / H
    exact["trained_linear_risk_conditional_on_fitted_weights"] = (
        exact["best_linear_risk"] + float(linear_estimation_penalty))
    exact["trained_linear_finite_sample_excess_risk"] = float(linear_estimation_penalty)
    exact["trained_linear_certified_relative_gain"] = float(
        1 - exact["trained_linear_risk_conditional_on_fitted_weights"] / exact["zero_mean_risk"])
    checks = []
    for name, expected in [
        ("zero_mean_baseline", exact["zero_mean_risk"]),
        ("analytic_best_linear", exact["best_linear_risk"]),
        ("oracle_with_component_ID", exact["known_component_oracle_risk"]),
        ("trained_linear", exact["trained_linear_risk_conditional_on_fitted_weights"]),
    ]:
        error = abs(summary[name]["mse"] - expected)
        tolerance = 6 * summary[name]["standard_error"] + 1e-10
        assert error <= tolerance, (name, error, tolerance)
        checks.append(dict(name=name + "_risk", error=error, tolerance=tolerance))
    discrepancy = ((Ytest - mean)**2 - variance).mean(axis=1)
    tolerance = 6 * discrepancy.std(ddof=1) / np.sqrt(args.test) + 1e-10
    assert abs(discrepancy.mean()) <= tolerance
    checks.append(dict(name="Bayes_conditional_variance_identity",
                       error=float(abs(discrepancy.mean())), tolerance=float(tolerance)))
    gap_identity = {}
    for name in ("trained_linear", "trained_quadratic_gate_linear_experts"):
        delta = predictions[name] - mean
        approximation = np.square(delta).mean(axis=1)
        residual = (((Ytest - predictions[name])**2 - (Ytest - mean)**2).mean(axis=1)
                    - approximation)
        tolerance = 6 * residual.std(ddof=1) / np.sqrt(args.test) + 1e-10
        assert abs(residual.mean()) <= tolerance
        gap_identity[name] = dict(approximation_MSE=float(approximation.mean()),
                                  identity_residual=float(residual.mean()),
                                  tolerance=float(tolerance))
    white = [bank[0]]
    control, _ = sample(white, np.array([1.0]), 4000, np.random.default_rng(seed_control))
    control_mean, control_variance, _, _ = bayes_prediction(control[:, :L], white, np.array([1.0]))
    assert np.max(np.abs(control_mean)) == 0.0
    assert np.max(np.abs(control_variance - (1.1 + 1e-10))) < 1e-12
    assert exact["known_component_oracle_risk"] <= exact["best_linear_risk"] + 1e-12
    by_component = {}
    for k, item in enumerate(bank):
        mask = test_labels == k
        by_component[item["name"]] = {
            name: mse_statistics(Ytest[mask], pred[mask]) for name, pred in predictions.items()
        }
    output_data = dict(
        configuration=dict(context=L, horizon=H, train=args.train, test=args.test,
                           seed=args.seed, measurement_noise_variance=0.1,
                           patterns=[item["name"] for item in bank],
                           probabilities=pi.tolist(), feature_count=features.shape[1],
                           gate_parameters=int(trained_gate.size),
                           expert_parameters=int(learned_experts.size),
                           mechanism_labels_used_only_during_training=True),
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
        exact_or_reference=exact, test_metrics=summary, by_component=by_component,
        gate_optimizer=optimizer, posterior_formula_max_error=posterior_gap,
        risk_gap_checks=gap_identity, checks=checks,
        negative_control=dict(white_mean_max_abs=float(abs(control_mean).max()),
                              white_theoretical_MSE=float(control_variance.mean())),
        caveat="Bayes mixture average risk is a history-integral estimate, not an elementary closed form."
    )
    (output / "results.json").write_text(json.dumps(output_data, indent=2))
    np.savez_compressed(output / "trained_model.npz", gate=trained_gate,
                        experts=learned_experts, linear=learned_linear,
                        probabilities=pi, covariance=np.stack([x["covariance"] for x in bank]),
                        context=L, horizon=H)
    selected = np.array([np.flatnonzero(test_labels == k)[0] for k in range(len(bank))])
    np.savez_compressed(output / "forecast_examples.npz", trajectories=test[selected],
                        component=test_labels[selected], Bayes=mean[selected],
                        variance=variance[selected], trained=learned_mixture[selected])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = [n for n in predictions if n != "persistence_baseline"]
        labels_short = ["Mean", "Linear formula", "Linear trained", "Bayes formula", "Gated trained", "ID oracle"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        values = [summary[name]["mse"] for name in names]
        errors = [1.96 * summary[name]["standard_error"] for name in names]
        ax.bar(labels_short, values, yerr=errors,
               color=["#94a3b8", "#64748b", "#94a3b8", "#0f766e", "#2a9d8f", "#a7c4bc"], capsize=3)
        ax.set_ylabel("MSE averaged over the 8-step horizon")
        ax.set_title("Closed-form targets and minimal trained forecasters")
        ax.spines[["top", "right"]].set_visible(False)
        ax.text(0.99, 0.96, "Independent synthetic test trajectories; error bars: 95% Monte Carlo intervals",
                transform=ax.transAxes, ha="right", va="top", fontsize=8)
        fig.tight_layout()
        fig.savefig(output / "risk_comparison.png", dpi=180)
        plt.close(fig)
        fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True)
        # Exclude white noise from trajectory illustration, keeping it in metrics.
        for ax, index, item in zip(axes.flat, selected[1:], bank[1:]):
            observed = test[index]
            ax.plot(np.arange(-L + 1, 1), observed[:L], color="#334155", label="History")
            ax.plot(np.arange(1, H + 1), observed[L:], color="#64748b", label="Realized future")
            ax.plot(np.arange(1, H + 1), mean[index], color="#0f766e", label="Bayes mean")
            ax.plot(np.arange(1, H + 1), learned_mixture[index], "--", color="#e76f51", label="Trained gated")
            ax.axvline(0, color="#94a3b8", linewidth=0.8)
            ax.set_title(item["name"].replace("_", " "))
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("One independent example per structured generator; not a performance estimate")
        fig.tight_layout()
        fig.savefig(output / "forecast_examples.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps(dict(theory=exact, metrics=summary, optimizer=optimizer,
                          checks_passed=True), indent=2))


if __name__ == "__main__":
    main()
