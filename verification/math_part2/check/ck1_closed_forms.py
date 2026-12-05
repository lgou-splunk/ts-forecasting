"""CHECK 1: closed-form risks by routes that do not use the prototype's covariance code, PD margins,
jitter sensitivity, the S_k-singularity caveat (finding 03), the zero-linear-gain example (finding 07),
and the low-rank structure behind the 1590 / 1004 counts (finding 10).

Routes:
  * per-mechanism oracle risk tr(S_k)/M by (i) Schur complement of my own 50-digit matrices and
    (ii) mechanism-specific analytic routes: Kalman filter for the noisy AR(1), Bayesian linear
    regression for the periodic (Fourier coefficients) and the trend (intercept/slope), white = 1.1;
  * R_0 exactly as a rational number; R_lin by a 50-digit Schur complement.
Run: python ck1_closed_forms.py   (deterministic; < 1 min)
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "2")
from fractions import Fraction

import mpmath as mp
import numpy as np
from scipy import integrate

import ck_lib as c

REPORTED = dict(R_0=1.0493333334333332, R_lin=0.7739203192753175, R_oracle=0.5883205228602485)
VERIFIER_PER_MECH = dict(white=1.1, AR_pos=0.8218861178, AR_neg=0.8218861178, periodic=0.1123456791,
                         local_periodic=0.3002234366, RBF=0.8193690217, linear_trend=0.1425332869)

mp.mp.dps = 50
S2 = mp.mpf("0.1") + mp.mpf("1e-10")            # noise + stabiliser acts as observation noise
W = 2 * mp.pi / 8
TT = [mp.mpf(v) for v in range(-15, 9)]
HIST, FUT = TT[:16], TT[16:]


def mp_latent(name):
    n = len(TT)
    K = mp.matrix(n, n)
    if name in ("AR_pos", "AR_neg"):
        phi = mp.mpf("0.85") if name == "AR_pos" else mp.mpf("-0.85")
        K[0, 0] = 1
        for i in range(1, n):
            for j in range(i):
                K[i, j] = phi * K[i - 1, j]
                K[j, i] = K[i, j]
            K[i, i] = phi ** 2 * K[i - 1, i - 1] + (1 - phi ** 2)
        return K
    for i in range(n):
        for j in range(n):
            a, b = TT[i], TT[j]
            d = a - b
            if name == "white":
                v = mp.mpf(1) if i == j else mp.mpf(0)
            elif name == "periodic":
                v = mp.cos(W * a) * mp.cos(W * b) + mp.sin(W * a) * mp.sin(W * b)
            elif name == "local_periodic":
                v = (mp.cos(W * a) * mp.cos(W * b) + mp.sin(W * a) * mp.sin(W * b)) * mp.exp(-d ** 2 / 288)
            elif name == "RBF":
                v = mp.exp(-d ** 2 / 18)
            elif name == "linear_trend":
                v = mp.mpf("0.6") + mp.mpf("0.4") * (a / 15) * (b / 15)
            K[i, j] = v
    return K


def mp_schur_trS(Sig):
    C = Sig[0:16, 0:16]
    B = Sig[16:24, 0:16]
    D = Sig[16:24, 16:24]
    Bt = B.T
    X = mp.matrix(16, 8)
    for j in range(8):                             # C^{-1} B^T, column by column (LU solves)
        col = mp.lu_solve(C, Bt[:, j])
        for i in range(16):
            X[i, j] = col[i]
    S = D - B * X
    return mp.fsum(S[i, i] for i in range(8)) / 8


def kalman_ar(phi):
    phi = mp.mpf(phi)
    P = mp.mpf(1)                                  # stationary prior Var(s_{-15}) = 1
    for i in range(16):
        P = P * S2 / (P + S2)                      # measurement update
        if i < 15:
            P = phi ** 2 * P + (1 - phi ** 2)      # time update
    return mp.fsum(phi ** (2 * h) * P + (1 - phi ** (2 * h)) + S2 for h in range(1, 9)) / 8


def blr(features, prior_diag):
    F = mp.matrix([features(t) for t in HIST])
    Lam_inv = mp.diag([1 / v for v in prior_diag])
    Spost = mp.inverse(Lam_inv + F.T * F / S2)
    tot = mp.mpf(0)
    for t in FUT:
        f = mp.matrix(features(t))
        tot += (f.T * Spost * f)[0, 0] + S2
    return tot / 8, F.T * F


def main():
    print("=" * 96)
    print("CK1-a  per-mechanism oracle risk tr(S_k)/M: Schur complement (50 digits) vs analytic routes")
    print("=" * 96)
    sigmas = {nm: mp_latent(nm) + S2 * mp.eye(24) for nm in c.NAMES}
    schur = {nm: mp_schur_trS(sigmas[nm]) for nm in c.NAMES}
    analytic = {"white": 1 + S2, "AR_pos": kalman_ar("0.85"), "AR_neg": kalman_ar("-0.85")}
    analytic["periodic"], FtF_p = blr(lambda t: [mp.cos(W * t), mp.sin(W * t)], [1, 1])
    analytic["linear_trend"], _ = blr(lambda t: [1, t / 15], [mp.mpf("0.6"), mp.mpf("0.4")])
    for nm in c.NAMES:
        a = analytic.get(nm)
        extra = "" if a is None else f"   analytic {mp.nstr(a, 22)}   |diff| {mp.nstr(abs(a - schur[nm]), 3)}"
        print(f"   {nm:15s} Schur {mp.nstr(schur[nm], 22)}{extra}   verifier-printed {VERIFIER_PER_MECH[nm]}")
    print(f"   periodic: Phi_h^T Phi_h = {mp.nstr(FtF_p[0,0],15)}, {mp.nstr(FtF_p[0,1],3)}, {mp.nstr(FtF_p[1,1],15)} "
          f"(two full periods -> 8 I); hence tr S/M = s2 + s2/(s2+8) = {mp.nstr(S2 + S2 / (S2 + 8), 22)} "
          f"(= 0.1 + 1/81 when s2 = 0.1: {mp.nstr(mp.mpf('0.1') + mp.mpf(1)/81, 15)})")

    print("\n" + "=" * 96)
    print("CK1-b  R_0 (exact rational), R_lin and R_oracle (50 digits) vs reported float64 values")
    print("=" * 96)
    trend_diag = sum(Fraction(6, 10) + Fraction(4, 10) * Fraction(t, 15) ** 2 for t in range(1, 9)) / 8
    R0_rat = (6 * Fraction(1) + trend_diag) / 7 + Fraction(1, 10)
    print(f"   R_0 = (6*1 + mean_t[0.6 + 0.4 (t/15)^2]) / 7 + 0.1 = {R0_rat} (+ 1e-10) = "
          f"{mp.nstr(mp.mpf(R0_rat.numerator) / R0_rat.denominator + mp.mpf('1e-10'), 22)}")
    Sbar = sigmas[c.NAMES[0]] * 0
    for nm in c.NAMES:
        Sbar += sigmas[nm]
    Sbar /= 7
    R0 = mp.fsum(Sbar[16 + i, 16 + i] for i in range(8)) / 8
    Rlin = mp_schur_trS(Sbar)
    Ror = mp.fsum(schur.values()) / 7
    Ror_an = mp.fsum([analytic[n] for n in analytic] + [schur["local_periodic"], schur["RBF"]]) / 7
    for lab, val in (("R_0", R0), ("R_lin", Rlin), ("R_oracle", Ror)):
        print(f"   {lab:9s} 50-digit {mp.nstr(val, 25)}   reported {REPORTED[lab]!r}   |diff| {mp.nstr(abs(val - REPORTED[lab]), 3)}")
    print(f"   R_oracle using the analytic routes for 5 of 7 mechanisms: {mp.nstr(Ror_an, 25)}")
    print(f"   gain identity R_0 - R_lin = {mp.nstr(R0 - Rlin, 18)}")

    print("\n" + "=" * 96)
    print("CK1-c  PD margins (finding 17) and the S_k-singularity caveat (finding 03)")
    print("=" * 96)
    for lab, noise, jit in (("prototype: noise 0.1 + jitter 1e-10", 0.1, 1e-10),
                            ("counterfactual: noise 0, jitter 1e-10 (verifier's 'concrete case')", 0.0, 1e-10)):
        mx = c.Mix(c.all_sigmas(noise, jit))
        print(f"-- {lab}")
        for k, nm in enumerate(c.NAMES):
            ec = np.linalg.eigvalsh(mx.C[k])
            es = np.linalg.eigvalsh(mx.S[k])
            print(f"   {nm:15s} lmin(C) {ec[0]:.4e} cond(C) {ec[-1]/ec[0]:.3e} | lmin(S) {es[0]:.4e} cond(S) {es[-1]/es[0]:.3e}"
                  f"  S>0: {bool(es[0] > 0)}")
        _, Cb, _, _ = mx.mixture_moments()
        print(f"   mixture Cbar lmin {np.linalg.eigvalsh(Cb)[0]:.4f}")
    print("   exact fact: Sigma_k >= jit*I  =>  S_k (Schur complement) >= jit*I > 0, so with the 1e-10 stabiliser")
    print("   every S_k is positive definite and N(y; m_k, S_k) IS a density (ill-conditioned, not singular).")
    print("   Exact counterexample to 'C_k > 0 implies S_k > 0': noise-free trend a + b t, Var a = Var b = 1,")
    tt = [Fraction(0), Fraction(1), Fraction(2)]
    cov = [[1 + a * b for b in tt] for a in tt]
    detC = cov[0][0] * cov[1][1] - cov[0][1] ** 2
    Cinv = [[cov[1][1] / detC, -cov[0][1] / detC], [-cov[1][0] / detC, cov[0][0] / detC]]
    Bv = [cov[2][0], cov[2][1]]
    Sx = cov[2][2] - sum(Bv[i] * Cinv[i][j] * Bv[j] for i in range(2) for j in range(2))
    print(f"   history t=(0,1), future t=2: det C = {detC} > 0 but S = D - B C^-1 B^T = {Sx} exactly (y = 2 x_2 - x_1).")

    print("\n   jitter sensitivity (finding 17):")
    base = c.Mix(c.all_sigmas(0.1, 1e-10)).closed_forms()
    nojit = c.Mix(c.all_sigmas(0.1, 0.0)).closed_forms()
    for kk in ("R_0", "R_lin", "R_oracle"):
        print(f"   d{kk} (remove 1e-10) = {base[kk] - nojit[kk]:.4e}")

    print("\n" + "=" * 96)
    print("CK1-d  finding 07 / P5b example: L=M=1, C=(1,4), B=(0.5,-0.5), D=(1,1), pi=(1/2,1/2)")
    print("=" * 96)
    A1, A2 = 0.5, -0.125

    def dens(x, v):
        return np.exp(-0.5 * x * x / v) / np.sqrt(2 * np.pi * v)

    def integrand(x):
        p1, p2 = 0.5 * dens(x, 1.0), 0.5 * dens(x, 4.0)
        lr = (-0.5 * x * x / 4.0 - 0.5 * np.log(4.0)) - (-0.5 * x * x)      # log p2/p1 (stable)
        w1 = 1.0 / (1.0 + np.exp(min(lr, 700.0)))
        mxx = (w1 * A1 + (1 - w1) * A2) * x
        return (p1 + p2) * mxx * mxx
    Em2, err = integrate.quad(integrand, -80.0, 80.0, epsabs=1e-14, epsrel=1e-13, limit=400, points=[0.0])
    S1, S2_ = 1 - 0.25, 1 - 0.25 / 4
    print(f"   Bbar = 0.5*0.5 + 0.5*(-0.5) = 0 -> R_lin = R_0 = 1;  R_oracle = (0.75 + 0.9375)/2 = {(S1 + S2_)/2}")
    print(f"   R_Bayes = 1 - E[m(x)^2] = {1 - Em2:.6f} (quad err {err:.1e})  [verifier: 0.957285]")

    print("\n" + "=" * 96)
    print("CK1-e  structure behind the 1590 / 1004 counts (finding 10)")
    print("=" * 96)
    mx = c.Mix(c.all_sigmas())
    s2 = 0.1 + 1e-10
    alpha = 1 / s2 - 1 / (1 + s2)
    Pw = mx.P[0]
    print(f"   P_white = I/(1+s2): max|P_white - I/(1+s2)| = {np.abs(Pw - np.eye(16)/(1+s2)).max():.1e}; alpha = {alpha:.6f}")
    for k, nm in enumerate(c.NAMES):
        sb = np.linalg.svd(mx.B[k], compute_uv=False)
        rB = int((sb > 1e-9 * max(sb[0], 1e-300)).sum()) if sb[0] > 0 else 0
        Q = mx.P[k] - Pw - alpha * np.eye(16)
        eq = np.sort(np.abs(np.linalg.eigvalsh(Q)))[::-1]
        rQ = int((eq > 1e-9 * eq[0]).sum()) if k else 0
        print(f"   {nm:15s} rank B_k (rel tol 1e-9) = {rB}; sigma_min(B_k) = {sb[-1]:.2e};"
              f" rank(P_k - P_white - alpha I) = {rQ:2d}; smallest |eig| = {eq[-1]:.2e}")
    r_exp = {"white": 0, "AR_pos": 1, "AR_neg": 1, "periodic": 2, "local_periodic": 8, "RBF": 8, "linear_trend": 2}
    n_exp = sum(r * (8 + 16 - r) for r in r_exp.values())
    n_gate = 4 * 137 + 2 * (1 + 1 + (2 * 16 - 1))
    print(f"   low-rank count: experts sum r(8+16-r) = {n_exp}; gates 4x137 + 2x(1 const + 1 alpha + 31 rank-2 sym) = {n_gate};"
          f" total {n_exp + n_gate}")
    print(f"   unstructured count: 2023 - 7x16 (linear gate rows) - 7x8 (intercepts) - 137 (gauge) - 128 (white expert) = "
          f"{2023 - 112 - 56 - 137 - 128}")
    print(f"   exact zeros: max|b_k| = {np.abs(mx.b).max():.1e}, max|A_white| = {np.abs(mx.A[0]).max():.1e}")


if __name__ == "__main__":
    main()
