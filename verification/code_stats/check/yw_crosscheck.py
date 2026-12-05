"""Cross-check of the vectorised Yule-Walker/Levinson AR baseline in check_reference.py against
statsmodels.regression.linear_model.yule_walker (method='mle', demean=False) and an explicit
Toeplitz solve, on 300 histories of the independent test set; also checks the forecast recursion."""
import numpy as np
from scipy.linalg import solve_toeplitz
from statsmodels.regression.linear_model import yule_walker
import ccommon as cc
import importlib.util, sys
X = cc.Test(n=300).X
Lx = X.shape[1]
def levinson(r, p):
    N = r.shape[0]; phi = np.zeros((N, p)); v = r[:, 0].copy()
    for k in range(p):
        acc = r[:, k + 1] - np.sum(phi[:, :k] * r[:, k:0:-1], axis=1) if k > 0 else r[:, 1].copy()
        kap = acc / v; new = phi.copy(); new[:, k] = kap
        if k > 0:
            new[:, :k] = phi[:, :k] - kap[:, None] * phi[:, k - 1::-1][:, :k]
        phi = new; v = v * (1 - kap ** 2)
    return phi, v
worst = {}
for p in (1, 2, 3, 4, 6):
    r = np.stack([np.sum(X[:, :Lx - j] * X[:, j:], axis=1) / Lx for j in range(p + 1)], axis=1)
    phi, v = levinson(r, p)
    sm = np.array([yule_walker(x, order=p, method="mle", demean=False)[0] for x in X])
    tp = np.array([solve_toeplitz(rr[:p], rr[1:p + 1]) for rr in r])
    roots = [np.abs(np.roots(np.r_[1, -ph])).max() for ph in phi]
    worst[p] = (float(np.abs(phi - sm).max()), float(np.abs(phi - tp).max()), float(max(roots)))
print("max|phi_levinson - phi_statsmodels|, max|phi - toeplitz solve|, max companion root modulus:", worst)
# forecast recursion vs explicit loop for one series
x = X[0]; phi, _ = levinson(np.stack([[np.sum(x[:Lx - j] * x[j:]) / Lx for j in range(4)]]), 3)
h = list(x); f = []
for _ in range(8):
    nxt = sum(phi[0, i] * h[-1 - i] for i in range(3)); f.append(nxt); h.append(nxt)
print("explicit 3-lag forecast:", np.round(f, 6))
