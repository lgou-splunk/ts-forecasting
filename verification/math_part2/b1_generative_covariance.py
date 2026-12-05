"""Part B1: generative simulation of the 7 mechanisms vs the prototype covariance matrices.

For each mechanism: N = 250,000 independent windows (24 points, t=-15..8) simulated from the
GENERATIVE definition (mechanisms.simulate), plus N(0, 0.1 + 1e-10) measurement noise; then an
independent second replicate with N2 = 2,000,000 windows per mechanism (8x the first; a real
covariance error would make the LRT grow ~linearly in N, chance fluctuations do not).
Statistics (known zero mean):
  S = (1/N) sum x x^T ; entrywise z_ij = (S_ij - Sigma_ij) / sqrt((Sigma_ii Sigma_jj + Sigma_ij^2)/N)
  Gaussian LRT for H0: Cov = Sigma0:  N [tr(Sigma0^-1 S) - log det(Sigma0^-1 S) - p] ~ chi2(p(p+1)/2 = 300)
Power: the same S tested against slightly perturbed covariances must be rejected.
The prototype pattern_bank is imported only in the final comparison section.

Run:  python b1_generative_covariance.py   (seed 20261205; ~1 min)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mechanisms as mech  # noqa: E402

N = 250_000
N2 = 2_000_000
CHUNK = 50_000
SEED = 20261205
p = len(mech.T_GRID)
DF = p * (p + 1) // 2


def lrt(S, Sigma0, n):
    A = np.linalg.solve(Sigma0, S)
    sign, logdet = np.linalg.slogdet(A)
    stat = n * (np.trace(A) - logdet - p)
    return float(stat), float(chi2.sf(stat, DF))


def entry_z(S, Sigma0, n):
    se = np.sqrt((np.outer(np.diag(Sigma0), np.diag(Sigma0)) + Sigma0 ** 2) / n)
    iu = np.triu_indices(p)
    z = ((S - Sigma0) / se)[iu]
    return z


def perturbed_cov(name):
    """Slightly wrong covariance for the power check (kernel written from its formula)."""
    t = mech.T_GRID
    d = t[:, None] - t[None, :]
    noise = (mech.NOISE + mech.JITTER) * np.eye(p)
    if name == "white":
        return np.eye(p) * (1 + 0.11 + mech.JITTER), "noise var 0.1 -> 0.11"
    if name == "AR_positive_OU":
        return 0.855 ** np.abs(d) + noise, "phi 0.85 -> 0.855"
    if name == "AR_negative":
        return (-0.855) ** np.abs(d).astype(int) + noise, "phi -0.85 -> -0.855"
    if name == "periodic":
        return np.cos(2 * np.pi * d / 8.05) + noise, "period 8 -> 8.05"
    if name == "local_periodic":
        return np.cos(2 * np.pi * d / 8) * np.exp(-d ** 2 / (2 * 12.6 ** 2)) + noise, "envelope ell 12 -> 12.6"
    if name == "RBF":
        return np.exp(-d ** 2 / (2 * 3.03 ** 2)) + noise, "ell 3 -> 3.03"
    if name == "linear_trend":
        ts = t / 15
        return 0.6 + 0.42 * np.outer(ts, ts) + noise, "slope var 0.4 -> 0.42"
    raise KeyError(name)


def main():
    np.set_printoptions(linewidth=150)
    root = np.random.SeedSequence(SEED)
    streams = root.spawn(len(mech.NAMES))
    print(f"B1: N={N} windows per mechanism, seed={SEED}, p={p}, LRT df={DF} "
          f"(null mean {DF}, sd {np.sqrt(2 * DF):.1f})")
    print("process-convolution discretization (exact covariance of the discretized simulator vs kernel):")
    for name in ("RBF", "local_periodic"):
        gap = np.max(np.abs(mech.discretized_covariance(name) - mech.latent_covariance(name)))
        G = mech.pc_map(mech.T_GRID, mech.RBF_ELL if name == "RBF" else mech.LP_ELL)
        print(f"  {name:15s}: grid points {G.shape[1]} (x2 for local_periodic), max|K_h - K| = {gap:.2e}")
    results = {}
    S_all = {}
    for name, ss in zip(mech.NAMES, streams):
        rng = np.random.default_rng(ss)
        Sxx = np.zeros((p, p))
        sx = np.zeros(p)
        for start in range(0, N, CHUNK):
            X = mech.simulate(name, min(CHUNK, N - start), rng)
            Sxx += X.T @ X
            sx += X.sum(0)
        S = Sxx / N
        S_all[name] = S
        Sigma = mech.covariance(name)
        z = entry_z(S, Sigma, N)
        stat, pval = lrt(S, Sigma, N)
        zmean = np.max(np.abs((sx / N) / np.sqrt(np.diag(Sigma) / N)))
        Sp, desc = perturbed_cov(name)
        stat_p, pval_p = lrt(S, Sp, N)
        results[name] = dict(maxabs=np.max(np.abs(S - Sigma)), zmax=np.max(np.abs(z)), mean_z2=np.mean(z ** 2),
                             lrt=stat, p=pval, zmean=zmean, power=(desc, stat_p, pval_p,
                                                                     np.max(np.abs(Sp - Sigma))))
        print(f"{name:15s} max|S-Sigma| {results[name]['maxabs']:.4f}  max|z| (300 entries) {results[name]['zmax']:.2f}  "
              f"mean z^2 {results[name]['mean_z2']:.3f}  LRT {stat:7.1f} (p={pval:.3f})  max|z| mean {zmean:.2f}")
    print("\nPower check (same N=250k samples tested against a slightly perturbed covariance):")
    for name in mech.NAMES:
        desc, st, pv, mx = results[name]["power"]
        print(f"  {name:15s} {desc:26s} max|dSigma| {mx:.4f}: LRT {st:9.1f}  p = {pv:.2e}")
    print(f"\nSecond independent replicate, N2={N2} windows per mechanism (seed stream [SEED, 2, k]):")
    S2_all = {}
    for k, name in enumerate(mech.NAMES):
        rng = np.random.default_rng([SEED, 2, k])
        Sxx = np.zeros((p, p))
        for start in range(0, N2, 250_000):
            X = mech.simulate(name, 250_000, rng)
            Sxx += X.T @ X
        S2 = Sxx / N2
        S2_all[name] = S2
        Sigma = mech.covariance(name)
        z = entry_z(S2, Sigma, N2)
        stat, pval = lrt(S2, Sigma, N2)
        results[name]["lrt2"] = stat
        Sp, desc = perturbed_cov(name)
        stp, pvp = lrt(S2, Sp, N2)
        print(f"  {name:15s} max|S-Sigma| {np.max(np.abs(S2 - Sigma)):.4f}  max|z| {np.max(np.abs(z)):.2f}  "
              f"mean z^2 {np.mean(z ** 2):.3f}  LRT {stat:7.1f} (p={pval:.3f});  power [{desc}]: LRT {stp:.0f}")
    ar = S_all["AR_positive_OU"]
    print(f"\nAR(+0.85) empirical marginal variance minus noise (mean over 24 t): "
          f"{np.mean(np.diag(ar)) - mech.NOISE:.4f}; AR(-0.85): {np.mean(np.diag(S_all['AR_negative'])) - mech.NOISE:.4f}")

    # ------------------------------------------------------------------ prototype comparison
    sys.path.insert(0, str(HERE.parent.parent / "original"))
    import closed_form_pipeline as proto
    bank = proto.pattern_bank(16, 8)
    print("\nComparison with the PROTOTYPE pattern_bank covariances (imported only here):")
    worst = 0.0
    for name, item in zip(mech.NAMES, bank):
        assert item["name"] == name
        dsig = np.max(np.abs(item["covariance"] - mech.covariance(name)))
        worst = max(worst, dsig)
        S = S_all[name]
        z = entry_z(S, item["covariance"], N)
        stat, pval = lrt(S, item["covariance"], N)
        print(f"  {name:15s} max|Sigma_proto - Sigma_indep| = {dsig:.1e};  empirical vs proto: max|S-Sigma| "
              f"{np.max(np.abs(S - item['covariance'])):.4f}, max|z| {np.max(np.abs(z)):.2f}, LRT {stat:.1f} (p={pval:.3f})")
    for key, lab in (("lrt", f"N={N}"), ("lrt2", f"N2={N2}")):
        tot = sum(results[n][key] for n in mech.NAMES)
        print(f"Pooled LRT over 7 mechanisms ({lab}): {tot:.1f} on {7 * DF} df, p = {chi2.sf(tot, 7 * DF):.3f}")
    print(f"max |Sigma_proto - Sigma_indep| over all mechanisms = {worst:.1e}")
    print("N2 replicate vs prototype covariances: " + ", ".join(
        f"{n}: LRT {lrt(S2_all[n], b['covariance'], N2)[0]:.1f}" for n, b in zip(mech.NAMES, bank)))


if __name__ == "__main__":
    main()
