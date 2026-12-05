"""Verifier synthetic checks (new seeds, own code):
(a) identities used for 'Haar-ML = ACG-mixture MLE': |S| 1'S^-1 1 = T |H'SH| and H(H'SH)^-1H' = Pt;
(b) ACG-mixture EM recovery (own EM, anchored-difference basis) of a known single mechanism and a known
    2-mechanism mixture, test MSE vs the true bank (paired, iid windows);
(c) EB optimisation: plain EM for 20000 iterations vs SQUAREM, certificate max_k g_k - 1, on 100k in-prior
    windows from the 45-library with a sparse 5-mechanism pi (the implementer's C7 design, new seed)."""
import json
import sys
import time

sys.path.insert(0, "/home/user/ts-forecasting/rsi/round_01/realdata/verify")
sys.path.insert(0, "/home/user/ts-forecasting/original")
import numpy as np
from v_common import AnchoredHaar, L, M, T, anchor_matrix, eb_frank_wolfe_newton
from v_library import my_library
_src = open("/home/user/ts-forecasting/rsi/round_01/realdata/verify/v_learned_refit.py").read().split("RIDGE = float")[0]
exec(_src)          # defines acg_ll, fit_acg_mix, ZBank (definitions only; the refit loop is not executed)

VD = "/home/user/ts-forecasting/rsi/round_01/realdata/verify"
t0 = time.time()
names, covs = my_library()
out = {}
rng = np.random.default_rng(8080)

# (a) identities
H = np.linalg.qr(np.column_stack([np.ones(T), rng.standard_normal((T, T - 1))]))[0][:, 1:]
errs = []
for k in rng.choice(len(covs), 6, replace=False):
    S = covs[k] / np.trace(covs[k]) * T
    P = np.linalg.inv(S); one = np.ones(T); a = P @ one; den = one @ a
    lhs = np.linalg.slogdet(S)[1] + np.log(den)
    rhs = np.log(T) + np.linalg.slogdet(H.T @ S @ H)[1]
    Pt = P - np.outer(a, a) / den
    errs.append((abs(lhs - rhs), float(np.max(np.abs(H @ np.linalg.inv(H.T @ S @ H) @ H.T - Pt)))))
out["a_identities_max_err"] = [max(e[0] for e in errs), max(e[1] for e in errs)]


def sample(cv, pi, n):
    ids = rng.choice(len(cv), size=n, p=pi)
    W = np.empty((n, T))
    for k in range(len(cv)):
        r = ids == k
        W[r] = rng.standard_normal((r.sum(), T)) @ np.linalg.cholesky(cv[k]).T
    return W


AM = anchor_matrix()
for label, picks, wts in [("Matern2.5(l=8)", ["Matern2.5(l=8)"], [1.0]),
                          ("RW+noise(0.3)&proto:periodic", ["RW+noise(0.3)", "proto:periodic"], [0.6, 0.4])]:
    cv = np.stack([covs[names.index(p)] for p in picks])
    Wtr = sample(cv, np.array(wts), 60000); Wte = sample(cv, np.array(wts), 40000)
    Z = Wtr @ AM.T
    U = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    f, Sz, pi_hat, its = fit_acg_mix(U, len(picks), seed=3, restarts=2)
    learned = ZBank(Sz, pi_hat)
    true = AnchoredHaar(cv)
    ml = learned.mean(Wte[:, :L]); mt = true.mean(Wte[:, :L], np.log(np.array(wts)))[0]
    d = np.mean((Wte[:, L:] - ml) ** 2, 1) - np.mean((Wte[:, L:] - mt) ** 2, 1)
    out[f"b_recovery {label}"] = dict(mse_true=float(np.mean((Wte[:, L:] - mt) ** 2)), diff=float(d.mean()),
                                      se=float(d.std(ddof=1) / np.sqrt(len(d))), pi_hat=np.round(pi_hat, 3).tolist(),
                                      iters=its)
    print(label, out[f"b_recovery {label}"], flush=True)

# (c) EB optimisation
true_pi = np.zeros(len(covs))
pick = [names.index(x) for x in ["RW+noise(0.3)", "Matern2.5(l=8)", "proto:periodic", "AR1(0.5)", "IRW+noise(100)"]]
true_pi[pick] = [0.4, 0.25, 0.15, 0.1, 0.1]
W = sample(covs, true_pi, 100_000)
ah = AnchoredHaar(covs)
LL = np.concatenate([ah.parts(W[i:i + 20000, :L])[0] for i in range(0, 100_000, 20000)])
E = np.exp(LL - LL.max(1, keepdims=True))
n = len(E)
pi = np.full(len(covs), 1 / len(covs))
cert_trace = {}
for it in range(1, 20001):
    pi = pi * (E.T @ (1 / (E @ pi)) / n)
    pi /= pi.sum()
    if it in (100, 1000, 5000, 20000):
        g = E.T @ (1 / (E @ pi)) / n
        cert_trace[str(it)] = float(g.max() - 1)
p_sq, cert_sq, it_sq = eb_frank_wolfe_newton(LL, iters=3000, tol=1e-9)
out["c_EB"] = dict(plain_EM_certificate_by_iteration=cert_trace, squarem_certificate=cert_sq, squarem_iters=it_sq,
                   tv_squarem_vs_true=float(0.5 * np.abs(p_sq - true_pi).sum()),
                   tv_plainEM20000_vs_squarem=float(0.5 * np.abs(p_sq - pi).sum()),
                   squarem_mass_on_true_support=float(p_sq[pick].sum()))
print(out["c_EB"], flush=True)
out["seconds"] = time.time() - t0
json.dump(out, open(VD + "/v_synth_checks_results.json", "w"), indent=1)
