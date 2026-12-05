"""C06: exact / semi-exact spot-checks of 'verified' findings and of numeric statements.

(a) redteam-10/-09: TV(N(0,C), N(0,c^2 C)) in L=16 dims via chi-square CDFs; ID accuracy (1+TV)/2.
(b) redteam-09/-10: E||A x||^2/M for AR+ (=tr(B C^-1 B')/M) -> IC at rho=-1 and break excess.
(c) redteam-18 (B3.2): pooled cross-covariance of 0.8*AR+ + 0.2*(scale-2 law of (x,-y)) is 0,
    so R_lin = R_0; R_oracle exact; R_Bayes by Monte Carlo (seed 4711, N = 200000).
(d) redteam-07: prior best-linear certified gain 1 - R_lin/R_0, and the doc's 26.1809%.
(e) redteam-13 / new proposition 6: range of the level-preservation row sums A_k 1.
(f) redteam-16 (B3.7): the L=32 trend prior restricted to t=-15..8 differs from the L=16 prior.
(g) redteam-19 (B3.3): finite-sample OLS with MORE lags is worse; exact population risk of the
    fitted map via the section 7.1 identity under the known prior (n_train = 40, 400 replicates).
(h) redteam-20: weights-only mismatch bound on one profile (seed 4712, N = 70000).
Usage: python c06_exact_checks.py
"""
import json

import numpy as np
from scipy.stats import chi2
from scipy.special import logsumexp

from ck_common import (CHECK, L, M, TT, NAMES, bank_and_pi, bayes_prediction, posterior, sample,
                       gauss_component, draw, mean_se, rowloss, ker_trend)
from closed_form_pipeline import pattern_bank

bank, pi = bank_and_pi()
out = {}

# (a) ------------------------------------------------------------------------------
print("(a) scale twins: exact TV and Bayes ID accuracy (equal priors)")
tv = {}
for c in (1.25, 1.5, 2.0, 3.0):
    t = 2 * L * np.log(c) / (1 - 1 / c ** 2)
    TV = chi2.cdf(t, L) - chi2.cdf(t / c ** 2, L)
    tv[c] = TV
    print(f"   c={c:4.2f}: TV = {TV:.4f}   ID accuracy = {(1 + TV) / 2:.4f}")
out["tv"] = tv

# (b) ------------------------------------------------------------------------------
b1 = bank[1]
ex = np.trace(b1["B"] @ np.linalg.solve(b1["C"], b1["B"].T)) / M if "B" in b1 else None
Bm = b1["covariance"][L:, :L]
ex = np.trace(Bm @ np.linalg.solve(b1["C"], Bm.T)) / M
print(f"\n(b) AR+: E||Ax||^2/M = tr(B C^-1 B')/M = {ex:.6f}; tr(S)/M = {np.trace(b1['S']) / M:.6f};"
      f" IC(rho=-1) = (1-rho)^2 * that / 4 = {ex:.6f}")
out["E_Ax2_over_M"] = ex

# (c) ------------------------------------------------------------------------------
S1 = b1["covariance"]
Sflip = S1.copy()
Sflip[L:, :L] *= -1
Sflip[:L, L:] *= -1
comps = [gauss_component(S1), gauss_component(4.0 * Sflip)]
pr = np.array([0.8, 0.2])
Bbar = pr[0] * S1[L:, :L] + pr[1] * 4.0 * Sflip[L:, :L]
R0 = (pr[0] * np.trace(S1[L:, L:]) + pr[1] * 4 * np.trace(S1[L:, L:])) / M
Ror = (pr[0] * np.trace(comps[0]["S"]) + pr[1] * np.trace(comps[1]["S"])) / M
bk = [dict(name=str(i), covariance=c["cov"], chol=c["chol"], C=c["C"], A=c["A"], S=c["S"],
           precision=c["precision"], logdet=c["logdet"]) for i, c in enumerate(comps)]
rng = np.random.default_rng(4711)
Wf, ids = sample(bk, pr, 200000, rng)
mean, var, Wt, _ = bayes_prediction(Wf[:, :L], bk, pr)
rb = mean_se(rowloss(Wf[:, L:], mean))
dz = mean_se(rowloss(Wf[:, L:], mean) - rowloss(Wf[:, L:], 0 * mean))
print(f"\n(c) B3.2 construction: max|B_bar| = {np.abs(Bbar).max():.1e}; R_lin = R_0 = {R0:.4f};"
      f" R_oracle = {Ror:.4f}; R_Bayes (MC) = {rb[0]:.4f}±{rb[1]:.4f}; Bayes - zero = {dz[0]:+.4f}±{dz[1]:.4f};"
      f" MAP acc = {(Wt.argmax(1) == ids).mean():.3f}")
out["b32"] = dict(R0=R0, Ror=Ror, RBayes=rb, diff=dz)

# (d) ------------------------------------------------------------------------------
mix = sum(p * b["covariance"] for p, b in zip(pi, bank))
A_lin = np.linalg.solve(mix[:L, :L], mix[L:, :L].T).T
R0p = np.trace(mix[L:, L:]) / M
Rlinp = np.trace(mix[L:, L:] - A_lin @ mix[L:, :L].T) / M
print(f"\n(d) prior: R_0 = {R0p:.6f}, R_lin = {Rlinp:.6f}, certified best-linear gain = {1 - Rlinp / R0p:.4%};"
      f" doc's trained-linear gain = {1 - 0.774608281 / R0p:.4%}")

# (e) ------------------------------------------------------------------------------
rs = {n: b["A"] @ np.ones(L) for n, b in zip(NAMES, bank)}
allv = np.concatenate(list(rs.values()))
print(f"\n(e) entries of A_k 1 over the bank: min {allv.min():+.3f}, max {allv.max():+.3f}; per mechanism:")
for n, v in rs.items():
    print(f"     {n:6s} min {v.min():+.3f} max {v.max():+.3f}")

# (f) ------------------------------------------------------------------------------
b16 = pattern_bank(16, 8)[6]["covariance"]
b32 = pattern_bank(32, 8)[6]["covariance"][16:, 16:]          # the last 24 time points (t=-15..8)
print(f"\n(f) trend prior restricted to t=-15..8: max|Sigma_L32 - Sigma_L16| = {np.abs(b32 - b16).max():.4f};"
      f" slope variance per step^2: L=16 {0.4 / 15 ** 2:.5f} vs L=32 {0.4 / 31 ** 2:.5f}")

# (g) ------------------------------------------------------------------------------
def exact_affine_risk(Ahat, bhat, lags):
    """Population risk under the bank prior of yhat = Ahat x_lags + bhat (zero means)."""
    idx = np.arange(L - lags, L)
    C = mix[np.ix_(idx, idx)]
    Byx = mix[L:, idx]
    D = mix[L:, L:]
    return float((bhat @ bhat + np.trace(D - Ahat @ Byx.T - Byx @ Ahat.T + Ahat @ C @ Ahat.T)) / M)


rng = np.random.default_rng(4713)
n_tr, reps = 40, 400
risks = {2: [], 16: []}
for _ in range(reps):
    Wf, _ = sample(bank, pi, n_tr, rng)
    for p in (2, 16):
        Xd = np.column_stack([np.ones(n_tr), Wf[:, L - p:L]])
        coef = np.linalg.lstsq(Xd, Wf[:, L:], rcond=None)[0]
        risks[p].append(exact_affine_risk(coef[1:].T, coef[0], p))
best = {}
for p in (2, 16):
    idx = np.arange(L - p, L)
    C = mix[np.ix_(idx, idx)]
    Byx = mix[L:, idx]
    best[p] = np.trace(mix[L:, L:] - Byx @ np.linalg.solve(C, Byx.T)) / M
d = mean_se(np.array(risks[16]) - np.array(risks[2]))
print(f"\n(g) B3.3: best-linear population risk with 2 lags {best[2]:.4f} vs 16 lags {best[16]:.4f} (more info helps);"
      f" OLS fitted on n={n_tr}: exact risk 2 lags {np.mean(risks[2]):.4f}, 16 lags {np.mean(risks[16]):.4f};"
      f" paired (16 - 2) = {d[0]:+.4f}±{d[1]:.4f} over {reps} training sets")
out["b33"] = dict(best=best, mean_risk={p: float(np.mean(v)) for p, v in risks.items()}, paired=d)

# (h) ------------------------------------------------------------------------------
true_pi = np.array([0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
rng = np.random.default_rng(4712)
Wf, ids = sample(bank, true_pi, 70000, rng)
X, Y = Wf[:, :L], Wf[:, L:]
mP, _, wP, E = bayes_prediction(X, bank, pi)
mQ, _, wQ, _ = bayes_prediction(X, bank, true_pi)
excess = mean_se(((mP - mQ) ** 2).mean(1))
ICQ = np.einsum("nk,nk->n", wQ, ((E - mQ[:, None, :]) ** 2).mean(2))
rho = pi / true_pi
r = rho[None, :] / (wQ @ rho)[:, None]          # w_P,k / w_Q,k computed without dividing by w_Q
chi = (wQ * (r - 1) ** 2).sum(1)                # chi^2(w_P || w_Q)
assert np.allclose(wP, wQ * r, atol=1e-12)
local = mean_se(chi * ICQ)
Delta = np.log(rho.max() / rho.min())
glob = (np.exp(Delta) - 1) ** 2 * ICQ.mean()
paired_mc = mean_se(rowloss(Y, mP) - rowloss(Y, mQ))
print(f"\n(h) weights-only mismatch (true pi white-heavy 0.4): MC excess {paired_mc[0]:+.4f}±{paired_mc[1]:.4f};"
      f" E||m_P-m_Q||^2/M = {excess[0]:.4f}±{excess[1]:.4f} <= local chi2 bound {local[0]:.4f}"
      f" <= global bound {glob:.3f} (Delta={Delta:.2f})")
(CHECK / "results" / "c06_exact_checks.json").write_text(json.dumps(out, indent=1, default=str))
