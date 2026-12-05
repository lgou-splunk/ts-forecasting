"""Location-scale-equivariant closed-form Bayes forecaster (right-Haar prior dc ds/s).

Generative model per window: X = c*1 + s*Z,  Z | k ~ N(0, Sigma_k)  (k from the prototype bank).
With the improper right-Haar prior on (c, s), integrating c then s gives, per mechanism k,
  p(x | k)  propto  |C_k|^{-1/2} (1'P_k 1)^{-1/2} (x' Pt_k x)^{-(L-1)/2},
  Pt_k = P_k - P_k 1 1' P_k / (1'P_k 1)        (GLS/REML precision, kills the level)
  E[y | x, k] = A_k x + chat_k (1_M - A_k 1_L), chat_k = 1'P_k x / 1'P_k 1
so the posterior mean m(x) = sum_k w_k(x) E[y|x,k] satisfies m(a + b x) = a + b m(x).

CORRECTION (round-1 red team, redteam-12; re-derived and confirmed): for the invariant loss
||y - yhat||^2 / s^2 the generalised-Bayes (= minimum-risk-equivariant, MRE) rule is NOT the
posterior mean but E[y tau | x] / E[tau | x] with tau = 1/s^2.  Given (x, k), tau ~ Gamma((L-1)/2,
rate Q_k/2) with Q_k = x' Pt_k x, so E[tau | x, k] = (L-1)/Q_k, while E[y | x, k, s] does not depend
on s.  Hence the MRE rule re-weights the experts by w_k/Q_k, i.e. the gate exponent becomes
(L+1)/2 instead of (L-1)/2 ("tilted" rule below).  The tilted rule is itself RevIN-form
(xbar + sd * g(xtilde)), so the corollary "no RevIN-type rule beats MRE" holds for the tilted rule.
We compare against (i) the raw bank predictor, (ii) RevIN-style plug-in standardisation,
(iii) the oracle that knows (c, s).  Normalised MSE = MSE / s^2.
"""
import os, sys, json
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "1")
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "original"))
from closed_form_pipeline import pattern_bank, sample, bayes_prediction

L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank); pi = np.full(K, 1 / K)
one_L, one_M = np.ones(L), np.ones(M)
eq = []
for it in bank:
    P = it["precision"]; A = it["A"]
    a = P @ one_L; den = one_L @ a
    Pt = P - np.outer(a, a) / den
    eq.append(dict(P=P, A=A, a=a, den=den, Pt=Pt, logdet=it["logdet"], drift=one_M - A @ one_L))

def equivariant_bayes(X, exponent=(L - 1) / 2):
    """exponent=(L-1)/2: posterior mean under right Haar; exponent=(L+1)/2: MRE rule for ||.||^2/s^2."""
    logits, means = [], []
    for k, e in enumerate(eq):
        quad = np.einsum("ni,ij,nj->n", X, e["Pt"], X)
        logits.append(np.log(pi[k]) - 0.5 * e["logdet"] - 0.5 * np.log(e["den"]) - exponent * np.log(quad))
        chat = X @ e["a"] / e["den"]
        means.append(X @ e["A"].T + chat[:, None] * e["drift"][None, :])
    lg = np.stack(logits, 1); w = np.exp(lg - logsumexp(lg, 1, keepdims=True))
    return np.einsum("nk,nkh->nh", w, np.stack(means, 1)), w

def revin_plugin(X):
    mu = X.mean(1, keepdims=True); sd = X.std(1, ddof=1, keepdims=True)
    mean, _, _, _ = bayes_prediction((X - mu) / sd, bank, pi)
    return mu + sd * mean

rng = np.random.default_rng(4242)
n = 200_000
Z, ids = sample(bank, pi, n, rng)
c = rng.normal(0, 10, size=(n, 1))
s = np.exp(rng.uniform(np.log(0.1), np.log(10), size=(n, 1)))
W = c + s * Z
X, Y = W[:, :L], W[:, L:]
preds = {}
preds["raw_bank_Bayes"] = bayes_prediction(X, bank, pi)[0]
preds["revin_plugin_bank_Bayes"] = revin_plugin(X)
preds["equivariant_Bayes_Haar"] = equivariant_bayes(X)[0]          # posterior mean (NOT the MRE rule)
preds["equivariant_MRE_tilted"] = equivariant_bayes(X, (L + 1) / 2)[0]  # MRE rule (corrected P3)
preds["oracle_knows_c_s"] = c + s * bayes_prediction(Z[:, :L], bank, pi)[0]
preds["last_value"] = np.repeat(X[:, -1:], M, 1)
preds["history_mean"] = np.repeat(X.mean(1, keepdims=True), M, 1)
out = {}
for name, p in preds.items():
    loss = np.mean((Y - p) ** 2, axis=1) / s[:, 0] ** 2
    out[name] = dict(nMSE=float(loss.mean()), se=float(loss.std(ddof=1) / np.sqrt(n)))
# equivariance check
xx = X[:1000]; a0, b0 = 3.7, -2.2
m1 = equivariant_bayes(a0 + b0 * xx)[0]; m2 = a0 + b0 * equivariant_bayes(xx)[0]
out["equivariance_max_abs_error"] = float(np.max(np.abs(m1 - m2)))
m1 = equivariant_bayes(a0 + b0 * xx, (L + 1) / 2)[0]; m2 = a0 + b0 * equivariant_bayes(xx, (L + 1) / 2)[0]
out["equivariance_max_abs_error_tilted"] = float(np.max(np.abs(m1 - m2)))
# paired differences (same windows), normalised loss
def nloss(p): return np.mean((Y - p) ** 2, axis=1) / s[:, 0] ** 2
for a_, b_ in [("equivariant_MRE_tilted", "equivariant_Bayes_Haar"), ("equivariant_MRE_tilted", "revin_plugin_bank_Bayes"),
               ("equivariant_Bayes_Haar", "revin_plugin_bank_Bayes")]:
    d = nloss(preds[a_]) - nloss(preds[b_])
    out[f"paired_{a_}_minus_{b_}"] = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(n)))
# per-mechanism breakdown for the two normalisation strategies
by = {}
for k, it in enumerate(bank):
    mk = ids == k
    by[it["name"]] = {nm: float((np.mean((Y[mk] - preds[nm][mk]) ** 2, 1) / s[mk, 0] ** 2).mean())
                      for nm in ["revin_plugin_bank_Bayes", "equivariant_Bayes_Haar", "equivariant_MRE_tilted", "oracle_knows_c_s"]}
out["by_mechanism_nMSE"] = by
print(json.dumps(out, indent=2))
