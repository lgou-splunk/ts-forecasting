"""Why the gate fails off-prior: Occam term vs data-fit term (supports Exp 1 / 1b explanations).

log-likelihood of mechanism j for a history x:  l_j(x) = -1/2 log|C_j| - 1/2 x'P_j x.
For x = c * (window of mechanism k):  E[l_j] = -1/2 log|C_j| - (c^2/2) tr(P_j C_k), and the
random part of l_j - l_k has standard deviation proportional to c^2. Hence
  c -> 0 : the scale-free Occam term -1/2 log|C_j| decides (near-singular C_j win: periodic, trend);
  c -> oo: the data-fit term decides, its fluctuations grow like c^2 -> near one-hot, often wrong.
Prints: log|C_j|; E and SD of l_j - l_k (MC, 20000 windows, seed 4242) for chosen (k, c);
and for periodic x5 windows the relation between w_white and the share of the history energy
in the period-8 subspace.
"""
import numpy as np

from common import get_bank, bayes_prediction, L, SHORT

bank, pi = get_bank()
rng = np.random.default_rng(4242)
logdet = np.array([it["logdet"] for it in bank])
print("log|C_j| (history block): " + ", ".join(f"{s} {v:.2f}" for s, v in zip(SHORT, logdet)))
print("Occam term -1/2 log|C_j| relative to white: "
      + ", ".join(f"{s} {-(v - logdet[0]) / 2:+.2f}" for s, v in zip(SHORT, logdet)))

for k, c in ((0, 0.2), (1, 0.2), (0, 1.0), (1, 1.0), (1, 5.0), (3, 1.0), (3, 5.0)):
    X = c * (rng.normal(size=(20000, len(bank[0]["covariance"]))) @ bank[k]["chol"].T)[:, :L]
    ll = np.stack([-0.5 * it["logdet"] - 0.5 * np.einsum("ni,ij,nj->n", X, it["precision"], X)
                   for it in bank], 1)
    d = ll - ll[:, [k]]
    W = bayes_prediction(X, bank, pi)[2]
    print(f"\ntrue {SHORT[k]} x{c}: E[l_j - l_true] (SD) and mean posterior weight")
    print("  " + " | ".join(f"{SHORT[j]} {d[:, j].mean():+8.2f} ({d[:, j].std():6.2f}) w={W[:, j].mean():.3f}"
                            for j in range(len(bank))))

# periodic x5: white wins when the sinusoid is weak relative to the noise
X = 5 * (rng.normal(size=(20000, len(bank[0]["covariance"]))) @ bank[3]["chol"].T)[:, :L]
t = np.arange(L)
basis = np.column_stack([np.cos(2 * np.pi * t / 8), np.sin(2 * np.pi * t / 8)])
proj = X @ basis @ np.linalg.inv(basis.T @ basis) @ basis.T
share = np.sum(proj ** 2, 1) / np.sum(X ** 2, 1)
W = bayes_prediction(X, bank, pi)[2]
q = np.quantile(share, [0.25, 0.5, 0.75])
print("\nperiodic x5: share of history energy in the period-8 subspace vs gate output")
for lo, hi, lab in ((0, q[0], "bottom quartile"), (q[0], q[1], "2nd quartile"), (q[1], q[2], "3rd quartile"),
                    (q[2], 1.01, "top quartile")):
    m = (share >= lo) & (share < hi)
    print(f"  {lab:15s} share in [{lo:.3f},{hi:.3f}): mean w_white {W[m, 0].mean():.3f},"
          f" mean w_per8+w_locper {(W[m, 3] + W[m, 4]).mean():.3f}")
print(f"  corr(share, w_white) = {np.corrcoef(share, W[:, 0])[0, 1]:+.3f}")

# Jensen bound for the off-prior excess: E||m_P - m_Q||^2 <= E sum_k w_k ||h_k - m_Q||^2
from common import component, gaussian_windows, k_cos, noise, M  # noqa: E402
print("\nJensen check  excess E||m_P - m_Q||^2/M  <=  gate-weighted expert misfit E sum_k w_k||h_k - m_Q||^2/M")
cases = {"AR+ x5": component(25.0 * bank[1]["covariance"]),
         "periodic x5": component(25.0 * bank[3]["covariance"]),
         "periodic P=12": component(k_cos(12) + noise())}
for name, comp in cases.items():
    Xf = gaussian_windows(comp["covariance"], 20000, rng)
    X = Xf[:, :L]
    mP, _, W, E = bayes_prediction(X, bank, pi)
    mQ = X @ comp["A"].T
    excess = np.mean(np.sum((mP - mQ) ** 2, 1)) / M
    misfit = np.mean(np.sum(W[:, :, None] * (E - mQ[:, None, :]) ** 2, axis=(1, 2))) / M
    best_single = min(np.mean(np.sum((E[:, k] - mQ) ** 2, 1)) / M for k in range(len(bank)))
    print(f"  {name:14s} excess {excess:9.4f} <= misfit {misfit:9.4f}   (best single expert misfit {best_single:.4f})")
