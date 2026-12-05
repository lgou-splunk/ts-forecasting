"""Prop. 2 (i)-(ii) numerical identity checks by finite differences at the true gate (own code)."""
from v_common import *  # noqa
from v_e2e import exact_gate_raw

X, _, ids = make_set(8675309, 2000)
W, E = exact_gate_raw(PI, np.zeros((K0, D)), COV, True)
F = qfeat(X)
H = np.stack([X @ p["A"].T for p in PARTS], axis=1)
rng = np.random.default_rng(1)
delta = rng.normal(size=W.shape) * 0.01
def g_of(t):
    q = softmax(F @ (W + t * delta))
    return np.einsum("nk,nkm->nm", q, H), q
eps = 1e-6
fd = (g_of(eps)[0] - g_of(-eps)[0]) / (2 * eps)
m, w = g_of(0.0)
a = F @ delta
abar = (w * a).sum(1, keepdims=True)
cov = np.einsum("nk,nkm->nm", w * (a - abar), H - m[:, None, :])
varw = (w * (a - abar) ** 2).sum(1)
S = (w * ((H - m[:, None, :]) ** 2).sum(-1)).sum(1)
lhs = (cov ** 2).sum(1)
# CE information quadratic form: E_Z (score)^2 with score = a_Z - abar, Z ~ w; vs Var_w(a) (exact expectation)
info_mc = np.mean([(a[np.arange(len(X)), z] - abar[:, 0]) ** 2 for z in
                   [np.array([rng.choice(K0, p=wi) for wi in w]) for _ in range(20)]], axis=0)
print(dict(max_rel_err_forecast_derivative=float(np.abs(fd - cov).max() / np.abs(cov).max()),
           cauchy_schwarz_violations=int(np.sum(lhs > varw * S * (1 + 1e-10) + 1e-18)),
           max_ratio_lhs_over_bound=float(np.max(lhs / (varw * S))),
           CE_info_MC_vs_exact=float(info_mc.mean() / varw.mean())))
