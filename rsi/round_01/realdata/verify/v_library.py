"""Verifier's own constructors of the prototype bank and the 45-mechanism library (from the stated
definitions), plus a comparison against the implementer's matrices (rd_banks.library_covariances)."""
import sys

import numpy as np

sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank  # noqa: E402

L, M = 16, 8
T = L + M


def proto():
    b = pattern_bank(L, M)
    return [x["name"] for x in b], np.stack([x["covariance"] for x in b])


def my_library():
    t = np.arange(T, dtype=float)                     # origin irrelevant for stationary kernels
    lag = np.abs(t[:, None] - t[None, :])
    tt = np.arange(1, T + 1, dtype=float)
    I = np.eye(T)
    out = []
    pn, pc = proto()
    for n_, c_ in zip(pn, pc):
        out.append(("proto:" + n_, c_))

    def add(name, cov, nug):
        out.append((name, cov + (nug + 1e-10) * I))
    for phi in (0.5, 0.95, 0.99):
        add(f"AR1({phi})", phi ** lag, 0.1)
    rw = np.minimum(tt[:, None], tt[None, :])
    for r in (0.03, 0.1, 0.3, 1.0, 3.0):
        add(f"RW+noise({r})", rw, r)
    # integrated random walk = covariance of the double cumulative sum of white noise
    C2 = np.cumsum(np.cumsum(np.eye(T), axis=0), axis=0)   # lower-triangular double-cumsum operator
    irw = C2 @ C2.T
    for r in (1.0, 10.0, 100.0, 1000.0):
        add(f"IRW+noise({r:g})", irw, r)
    for qs in (0.01, 0.1):
        add(f"LLT(qs={qs})", rw + qs * irw, 0.3)
    add("RW+drift", rw + 0.1 * np.outer(tt, tt), 0.3)

    def matern(nu, ell):
        r = lag / ell
        if nu == 1.5:
            return (1 + np.sqrt(3) * r) * np.exp(-np.sqrt(3) * r)
        return (1 + np.sqrt(5) * r + 5 * r ** 2 / 3) * np.exp(-np.sqrt(5) * r)
    for nu in (1.5, 2.5):
        for ell in (2.0, 4.0, 8.0, 16.0):
            add(f"Matern{nu}(l={ell:g})", matern(nu, ell), 0.1)
    for ell in (4.0, 8.0, 16.0):
        add(f"Matern2.5(l={ell:g},n=.01)", matern(2.5, ell), 0.01)
    rbf = lambda ell: np.exp(-lag ** 2 / (2 * ell ** 2))
    for ell in (1.5, 6.0, 12.0):
        add(f"RBF(l={ell:g})", rbf(ell), 0.1)
    add("RBF(l=6,n=.01)", rbf(6.0), 0.01)
    cosk = lambda p: np.cos(2 * np.pi * lag / p)
    for p in (12, 24, 48, 96):
        add(f"cos(p={p})", cosk(p), 0.1)
    add("cos24*RBF24", cosk(24) * rbf(24.0), 0.1)
    add("expsinsq(p=24,l=1)", np.exp(-2 * np.sin(np.pi * lag / 24) ** 2 / 1.0 ** 2), 0.1)
    add("cos24+RW(.1)", cosk(24) + 0.1 * rw, 0.1)
    add("cos96+RW(.1)", cosk(96) + 0.1 * rw, 0.1)
    return [x[0] for x in out], np.stack([x[1] for x in out])


if __name__ == "__main__":
    sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata")
    from rd_banks import library_covariances
    theirs = library_covariances()
    names, mine = my_library()
    assert [x[0] for x in theirs] == names, "name mismatch"
    diffs = [float(np.max(np.abs(mine[k] - theirs[k][2])) / np.max(np.abs(theirs[k][2]))) for k in range(len(names))]
    print("K =", len(names), "max relative abs difference over all mechanisms:", max(diffs))
    # positive-definiteness / conditioning of each mechanism
    ev = [np.linalg.eigvalsh(m).min() for m in mine]
    print("min eigenvalue over library:", min(ev))
