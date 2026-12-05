"""CHECK 4 (finding 11 / R14): generative covariance check with generators DIFFERENT from the verifier's:
  white            iid N(0,1)
  AR(+-0.85)       recursion started at s_{-215} = 0 (200-step burn-in, no stationary initialisation;
                   residual non-stationarity 0.85^400 ~ 1e-28)
  periodic         polar form A cos(w t + theta), A = sqrt(2 E), E ~ Exp(1), theta ~ U(0, 2 pi)
  RBF(3)           random Fourier features with FRESH frequencies per window: f = F^-1/2 sum_j a_j cos(w_j t)
                   + b_j sin(w_j t), w_j ~ N(0, 1/ell^2): E f(t) f(s) = E cos(w (t-s)) = exp(-(t-s)^2/(2 ell^2))
                   exactly for any F (the process is a Gaussian scale mixture, so the test below is moment-based)
  local_periodic   a(t) cos(w t) + b(t) sin(w t) with a, b independent RFF-RBF(12) processes
  linear_trend     a + b t/15, a ~ N(0, 0.6), b ~ N(0, 0.4)
  + N(0, 0.1) measurement noise.
Test: distribution-free Wald test on the 300 distinct second moments, T = n d' Shat^-1 d ~ chi2(300),
with Shat the empirical covariance of the products x_i x_j (valid without Gaussianity), plus entrywise z.
Power: the same statistic against slightly perturbed covariances.  The prototype bank is imported only
for the final comparison.   Run: python ck4_generative_cov.py  (~1-2 min)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import chi2

import ck_lib as c

ROOT = Path(__file__).resolve().parents[3]
N = int(os.environ.get("CK_NGEN", 300_000))
CHUNK = 20_000
SEED = 13579
F_RFF = 64
t = c.T
p = len(t)
IU = np.triu_indices(p)
DF = len(IU[0])


def rff(n, ell, rng):
    w = rng.standard_normal((n, F_RFF, 1)) / ell
    a = rng.standard_normal((n, F_RFF, 1))
    b = rng.standard_normal((n, F_RFF, 1))
    ph = w * t[None, None, :]
    return (a * np.cos(ph) + b * np.sin(ph)).sum(1) / np.sqrt(F_RFF)


def gen(name, n, rng):
    if name == "white":
        lat = rng.standard_normal((n, p))
    elif name in ("AR_pos", "AR_neg"):
        phi = 0.85 if name == "AR_pos" else -0.85
        s = np.zeros(n)
        burn = 200
        lat = np.empty((n, p))
        cst = np.sqrt(1 - phi ** 2)
        for i in range(burn + p):
            s = phi * s + cst * rng.standard_normal(n)
            if i >= burn:
                lat[:, i - burn] = s
    elif name == "periodic":
        A = np.sqrt(2 * rng.exponential(size=(n, 1)))
        th = rng.uniform(0, 2 * np.pi, size=(n, 1))
        lat = A * np.cos(c.OMEGA * t[None, :] + th)
    elif name == "RBF":
        lat = rff(n, 3.0, rng)
    elif name == "local_periodic":
        lat = rff(n, 12.0, rng) * np.cos(c.OMEGA * t) + rff(n, 12.0, rng) * np.sin(c.OMEGA * t)
    elif name == "linear_trend":
        lat = rng.normal(0, np.sqrt(0.6), (n, 1)) + rng.normal(0, np.sqrt(0.4), (n, 1)) * (t / 15.0)
    else:
        raise KeyError(name)
    return lat + np.sqrt(0.1) * rng.standard_normal((n, p))


def perturbed(name):
    d = t[:, None] - t[None, :]
    nz = 0.1 * np.eye(p)
    if name == "white":
        return 1.11 * np.eye(p), "noise 0.1 -> 0.11"
    if name == "AR_pos":
        return 0.855 ** np.abs(d) + nz, "phi 0.85 -> 0.855"
    if name == "AR_neg":
        return (-0.855) ** np.abs(d).astype(int) + nz, "phi -0.85 -> -0.855"
    if name == "periodic":
        return np.cos(2 * np.pi * d / 8.05) + nz, "period 8 -> 8.05"
    if name == "local_periodic":
        return np.cos(c.OMEGA * d) * np.exp(-0.5 * (d / 12.6) ** 2) + nz, "envelope ell 12 -> 12.6"
    if name == "RBF":
        return np.exp(-0.5 * (d / 3.03) ** 2) + nz, "ell 3 -> 3.03"
    return 0.6 + 0.42 * np.outer(t / 15, t / 15) + nz, "slope var 0.4 -> 0.42"


def wald(m1, S2, n, Sig0):
    d = m1 - Sig0[IU]
    cov = S2 / n - np.outer(m1, m1)
    T = n * d @ np.linalg.solve(cov, d)
    z = d / np.sqrt(np.diag(cov) / n)
    return float(T), float(chi2.sf(T, DF)), z


def main():
    t0 = time.time()
    rng0 = np.random.SeedSequence(SEED).spawn(c.K)
    res = {}
    print(f"CK4: N = {N} windows per mechanism, seed {SEED}, RFF features per window {F_RFF}, df = {DF}")
    for k, nm in enumerate(c.NAMES):
        rng = np.random.default_rng(rng0[k])
        m1 = np.zeros(DF)
        S2 = np.zeros((DF, DF))
        done = 0
        while done < N:
            n = min(CHUNK, N - done)
            X = gen(nm, n, rng)
            v = X[:, IU[0]] * X[:, IU[1]]
            m1 += v.sum(0)
            S2 += v.T @ v
            done += n
        m1 /= N
        res[nm] = (m1, S2)
        Sig_mine = c.latent(nm) + 0.1 * np.eye(p)
        T, pv, z = wald(m1, S2, N, Sig_mine)
        Tp, pp, _ = wald(m1, S2, N, perturbed(nm)[0])
        print(f"   {nm:15s} vs own kernel: max|S-Sigma| {np.abs(m1 - Sig_mine[IU]).max():.4f}  max|z| {np.abs(z).max():.2f}"
              f"  mean z^2 {np.mean(z ** 2):.2f}  Wald {T:7.1f} (p={pv:.3f});  power [{perturbed(nm)[1]}]: Wald {Tp:9.1f} "
              f"(p={pp:.1e})  [{time.time() - t0:.0f}s]", flush=True)

    sys.path.insert(0, str(ROOT / "original"))
    import closed_form_pipeline as proto  # noqa: E402  (comparison only)
    bank = proto.pattern_bank(16, 8)
    print("\n   comparison with the PROTOTYPE covariances (imported only now):")
    Tsum = 0.0
    for k, nm in enumerate(c.NAMES):
        Sig_p = bank[k]["covariance"]
        m1, S2 = res[nm]
        T, pv, z = wald(m1, S2, N, Sig_p)
        Tsum += T
        print(f"   {bank[k]['name']:15s} max|Sigma_proto - Sigma_mine| {np.abs(Sig_p - (c.latent(nm) + (0.1 + 1e-10) * np.eye(p))).max():.1e};"
              f" empirical vs proto: max|S-Sigma| {np.abs(m1 - Sig_p[IU]).max():.4f}, max|z| {np.abs(z).max():.2f}, Wald {T:.1f} (p={pv:.3f})")
    print(f"   pooled Wald over 7 mechanisms: {Tsum:.1f} on {7 * DF} df, p = {chi2.sf(Tsum, 7 * DF):.3f}")
    print(f"   elapsed {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
