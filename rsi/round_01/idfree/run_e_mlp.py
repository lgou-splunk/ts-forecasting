"""Method (e): generic MLP (sklearn MLPRegressor) on raw x -> y, no IDs, no quadratic features.

Sizes: "2k"  = one hidden layer of 80 units      (16*80+80 + 80*8+8   = 2008 parameters)
       "20k" = two hidden layers of 128 units    (16*128+128 + 128*128+128 + 128*8+8 = 19720 parameters)
Hyper-parameters (activation in {relu, tanh} x solver in {adam + early stopping, lbfgs}) are chosen per size
on training seed 0 by MSE on the separate 50k VALIDATION set (plain MSE: no Bayes knowledge, no test data).
The chosen configuration is then trained with seeds 0,1,2 (data seed = init seed) and evaluated on test.

usage: python run_e_mlp.py select N_TRAIN
       python run_e_mlp.py final N_TRAIN SEED [SEED ...]
"""
import sys
import warnings
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
from common import *  # noqa: F401,F403

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SIZES = {"2k": (80,), "20k": (128, 128)}
GRID = [(act, solver) for act in ("relu", "tanh") for solver in ("adam", "lbfgs")]


def n_params(hidden):
    dims = (L,) + tuple(hidden) + (M,)
    return int(sum(a * b + b for a, b in zip(dims[:-1], dims[1:])))


def make(hidden, act, solver, seed):
    if solver == "adam":
        return MLPRegressor(hidden_layer_sizes=hidden, activation=act, solver="adam", alpha=1e-4,
                            batch_size=256, learning_rate_init=1e-3, max_iter=1000, early_stopping=True,
                            validation_fraction=0.1, n_iter_no_change=25, tol=1e-6, random_state=seed)
    return MLPRegressor(hidden_layer_sizes=hidden, activation=act, solver="lbfgs", alpha=1e-4,
                        max_iter=3000, max_fun=4000, tol=1e-9, random_state=seed)


def fit(hidden, act, solver, seed, n):
    X, Y, _ = train_set(seed, n)
    t0 = time.time()
    net = make(hidden, act, solver, seed).fit(X, Y)
    return net, dict(n_iter=int(net.n_iter_), seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    mode, n = sys.argv[1], int(sys.argv[2])
    sel_path = os.path.join(RES, f"e_mlp_selection_n{n}.json")
    if mode == "select":
        V = val_set()
        sel = {}
        for size, hidden in SIZES.items():
            rows = []
            for act, solver in GRID:
                net, info = fit(hidden, act, solver, 0, n)
                vm = float(np.mean((V.Y - net.predict(V.X)) ** 2))
                rows.append(dict(activation=act, solver=solver, val_mse=vm, **info))
                log(f"(e-select) {size} {act} {solver}: val MSE={vm:.5f} (val Bayes {V.loss_bayes.mean():.5f}) {info}")
            best = min(rows, key=lambda r: r["val_mse"])
            sel[size] = dict(hidden=list(hidden), n_params=n_params(hidden), grid=rows,
                             chosen=dict(activation=best["activation"], solver=best["solver"]))
        save_json(sel, sel_path)
    else:
        T = test_set()
        sel = load_json(sel_path)
        for s in [int(x) for x in sys.argv[3:]]:
            out = {}
            for size, cfg in sel.items():
                hidden = tuple(cfg["hidden"])
                act, solver = cfg["chosen"]["activation"], cfg["chosen"]["solver"]
                net, info = fit(hidden, act, solver, s, n)
                ev = evaluate(net.predict(T.X), T)
                out[size] = dict(test=ev, n_params=cfg["n_params"], activation=act, solver=solver, **info)
                np.savez_compressed(os.path.join(PAR, f"e_mlp_{size}_n{n}_s{s}.npz"),
                                    **{f"coef{i}": c for i, c in enumerate(net.coefs_)},
                                    **{f"intercept{i}": c for i, c in enumerate(net.intercepts_)})
                log(f"(e) {size} {act}/{solver} n={n} s={s}: excess={ev['excess']:.5f}+-{ev['excess_se']:.5f} "
                    f"approx={ev['approx']:.5f} {info}")
            save_json(dict(method="e_mlp", n_train=n, seed=s, results=out), os.path.join(RES, f"e_mlp_n{n}_s{s}.json"))
