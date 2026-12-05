"""Simple and learned baselines for the ETT probe. All map histories (N, L) -> forecasts (N, M)."""
import numpy as np

from rd_common import L, M

H = np.arange(1, M + 1, dtype=float)


def last_value(X):
    return np.repeat(X[:, -1:], M, axis=1)


def history_mean(X):
    return np.repeat(X.mean(axis=1, keepdims=True), M, axis=1)


def drift(X):
    """Naive drift (random walk with drift estimated from the window end points)."""
    slope = (X[:, -1] - X[:, 0]) / (L - 1)
    return X[:, -1:] + slope[:, None] * H[None, :]


def fit_ols_lastdiff(X, Y, intercept=True):
    """Pooled OLS (x - x_last) -> (y - x_last). Returns coefficient matrix (L(+1), M)."""
    D = X - X[:, -1:]
    T = Y - X[:, -1:]
    design = np.column_stack((np.ones(len(D)), D)) if intercept else D
    coef, *_ = np.linalg.lstsq(design, T, rcond=None)
    return coef


def predict_ols_lastdiff(X, coef):
    D = X - X[:, -1:]
    design = np.column_stack((np.ones(len(D)), D)) if coef.shape[0] == L + 1 else D
    return X[:, -1:] + design @ coef


def fit_mlp(X, Y, hidden, seed, max_iter=200):
    """sklearn MLP on (x - x_last) -> (y - x_last); early stopping on a random 10% of TRAIN windows."""
    from sklearn.neural_network import MLPRegressor
    D = X - X[:, -1:]
    T = Y - X[:, -1:]
    model = MLPRegressor(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                         alpha=1e-4, batch_size=256, learning_rate_init=1e-3, max_iter=max_iter,
                         early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                         random_state=seed, tol=1e-6)
    model.fit(D, T)
    return model


def predict_mlp(X, model):
    D = X - X[:, -1:]
    return X[:, -1:] + model.predict(D)
