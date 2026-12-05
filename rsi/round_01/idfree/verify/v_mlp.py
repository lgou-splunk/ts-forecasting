"""Claim 14 check: are the generic-MLP baselines under-tuned?  The implementer fixed alpha=1e-4 and searched only
activation x solver.  Here: a small grid over the L2 penalty alpha and activation (Adam, early stopping), chosen on
the VERIFIER validation set; the chosen configuration is then evaluated on the verifier test set.
usage: python v_mlp.py select SIZE   |   python v_mlp.py final SIZE ACT ALPHA SEED [SEED ...]
"""
import sys
import warnings
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from v_common import *  # noqa

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SIZES = {"2k": (80,), "20k": (128, 128)}


def make(hidden, act, alpha, seed):
    return MLPRegressor(hidden_layer_sizes=hidden, activation=act, solver="adam", alpha=alpha, batch_size=256,
                        learning_rate_init=1e-3, max_iter=600, early_stopping=True, validation_fraction=0.1,
                        n_iter_no_change=30, tol=1e-7, random_state=seed)


def main():
    mode, size = sys.argv[1], sys.argv[2]
    hidden = SIZES[size]
    if mode in ("select", "select_ext"):
        V = val_set()
        X, Y, _ = train_set(0, 24000)
        rows = []
        grid = [("relu", a) for a in (1e-4, 1e-2, 1e-1, 1.0)] + [("tanh", a) for a in (1e-4, 1e-2, 1e-1, 1.0)]
        if mode == "select_ext":
            grid = [("relu", a) for a in (3.0, 10.0, 30.0, 100.0)]
        for act, alpha in grid:
            t0 = time.time()
            net = make(hidden, act, alpha, 0).fit(X, Y)
            gv = net.predict(V.X)
            rows.append(dict(act=act, alpha=alpha, val_mse=float(np.mean((V.Y - gv) ** 2)),
                             val_approx=float(np.mean((gv - V.m) ** 2)), n_iter=int(net.n_iter_),
                             seconds=round(time.time() - t0, 1)))
            log(size, rows[-1])
        best = min(rows, key=lambda r: r["val_mse"])
        save_json(dict(size=size, grid=rows, chosen=best), f"mlp_select_{size}{'_ext' if mode == 'select_ext' else ''}.json")
    else:
        act, alpha = sys.argv[3], float(sys.argv[4])
        T = test_set()
        res = {}
        for seed in [int(s) for s in sys.argv[5:]]:
            X, Y, _ = train_set(seed, 24000)
            net = make(hidden, act, alpha, seed).fit(X, Y)
            res[seed] = evaluate(net.predict(T.X), T)
            log(size, act, alpha, seed, res[seed])
        save_json(dict(size=size, act=act, alpha=alpha, test=res), f"mlp_final_{size}_{act}_{alpha:g}.json")


if __name__ == "__main__":
    main()
