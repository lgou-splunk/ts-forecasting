"""Why does MSE training learn the gate so much worse than CE-on-IDs?  Local asymptotic comparison at the truth.

Gate-only problem with the TRUE experts h_k(x)=A_k x fixed; gauge-fixed gate logits l_k = phi(x)'theta_k (k<K),
l_K = 0 (here K-1 = 6 free columns of the 153 prototype features -> p = 918); theta* gives q = w (Bayes posterior).

  CE with IDs  : Fisher information  I_CE = E[ (diag(w) - w w')_{<K,<K} (x) phi phi' ]
  cond. NLL    : score (r - w)_{<K} (x) phi with r = posterior given the full window (x,y);
                 I_NLL = E[(r-w)(r-w)' (x) phi phi'] <= I_CE (missing-information principle);
                 estimated with 16 draws of y ~ p(y|x) per x (Rao-Blackwellised over y)
  MSE (no IDs) : Jacobian J(x) = dg/dtheta = [w_1 (h_1-m) phi', ..., w_{K-1}(h_{K-1}-m) phi']  (M x p)
                 Hessian of the excess risk  H = E[J'J],  score covariance V = E[J' Cov(y|x) J],
                 Cov(y|x) = sum_k w_k (S_k + (h_k-m)(h_k-m)').
Standard M-estimation asymptotics (regular, well-specified, interior optimum):
  n E||g_CE  - m||^2 -> tr(H I_CE^{-1})        (CE estimator, plugged into the MSE excess)
  n E||g_NLL - m||^2 -> tr(H I_NLL^{-1})       (conditional-likelihood estimator, experts and S_k known)
  n E||g_MSE - m||^2 -> tr(H^{-1} V)           (least-squares M-estimator, sandwich)
Pointwise bound: J'J <= S(x) * Cov_w-term, S(x) = sum_k w_k ||h_k - m||^2 (expert disagreement), hence
  H <= E[S(x) (diag(w)-ww') (x) phi phi'] and V >= sigma2_min(x) H: MSE gets at most a fraction S(x)/sigma2(x)
of the ID information, direction by direction.
Monte Carlo over x only (fresh draws from the prior, seed 424242); reports per-step values (divide by M)
for n = 24k and 96k, to be compared with the observed CE-gate+true-experts and MSE-gate+true-experts errors.

usage: python diag_fisher.py N_MC
"""
import sys
from common import *  # noqa: F401,F403


def main():
    nmc = int(sys.argv[1])
    X, _, _ = make_set(424242, nmc)
    Schol = np.stack([np.linalg.cholesky(b["S"]) for b in BANK])
    rng_y = np.random.default_rng(424243)
    K = KT
    Wexact, _ = true_moe_params()
    S_list = [b["S"] for b in BANK]
    p = 153 * (K - 1)
    I_ce = np.zeros((p, p))
    I_nll = np.zeros((p, p))
    H = np.zeros((p, p))
    V = np.zeros((p, p))
    s_mean = 0.0
    ratio_num = 0.0
    chunk = 1000
    for s in range(0, nmc, chunk):
        Xc = X[s:s + chunk]
        nc = len(Xc)
        F = gate_features(Xc)                                  # (nc,153)
        m, _, w, h = bayes_prediction(Xc, BANK, PI)            # w (nc,K), h (nc,K,M)
        d = h - m[:, None, :]                                  # (nc,K,M)
        # CE information: sum_k w_k u_k u_k',  u_k = (e_k - w)_{<K} (x) phi
        for k in range(K):
            e = -w[:, :K - 1].copy()
            if k < K - 1:
                e[:, k] += 1.0
            U = (np.sqrt(w[:, k])[:, None, None] * e[:, :, None] * F[:, None, :]).reshape(nc, p)
            I_ce += U.T @ U
        # conditional-NLL (y | x) information, Rao-Blackwellised: R draws of y ~ p(y|x) per x,
        # Mx = mean_d (r_d - w)(r_d - w)' with r_d the posterior given (x, y_d); I_NLL += sum_x Mx (x) phi phi'
        Rd = 16
        Mx = np.zeros((nc, K - 1, K - 1))
        for _ in range(Rd):
            kk = (rng_y.random(nc)[:, None] > np.cumsum(w, axis=1)).sum(1)
            kk = np.minimum(kk, K - 1)
            Yd = h[np.arange(nc), kk] + np.einsum("nab,nb->na", Schol[kk], rng_y.normal(size=(nc, M)))
            lr = np.log(np.clip(w, 1e-300, None)) + np.stack(
                [-np.log(np.diag(Schol[k])).sum() - 0.5 * (np.linalg.solve(Schol[k], (Yd - h[:, k]).T) ** 2).sum(0)
                 for k in range(K)], axis=1)
            rd = np.exp(lr - logsumexp(lr, axis=1, keepdims=True))
            dlt = (rd - w)[:, :K - 1]
            Mx += dlt[:, :, None] * dlt[:, None, :] / Rd
        for j in range(K - 1):
            for l in range(j, K - 1):
                blk = (F * Mx[:, j, l][:, None]).T @ F
                I_nll[j * 153:(j + 1) * 153, l * 153:(l + 1) * 153] += blk
                if l != j:
                    I_nll[l * 153:(l + 1) * 153, j * 153:(j + 1) * 153] += blk.T
        # MSE Jacobian rows: J[:, m, j*153:(j+1)*153] = w_j d_j[m] phi
        J = (w[:, :K - 1, None, None] * d[:, :K - 1, :, None] * F[:, None, None, :])  # (nc,K-1,M,153)
        J = J.transpose(0, 2, 1, 3).reshape(nc, M, p)
        H += np.einsum("nmp,nmq->pq", J, J, optimize=True)
        Sig = np.einsum("nk,kab->nab", w, np.stack(S_list)) + np.einsum("nk,nka,nkb->nab", w, d, d)
        Lc = np.linalg.cholesky(Sig)                            # Sig = Lc Lc'
        Jt = np.einsum("nma,nmp->nap", Lc, J)                   # Lc' J
        V += np.einsum("nap,naq->pq", Jt, Jt, optimize=True)
        spread = np.sum(w * np.sum(d ** 2, axis=2), axis=1)
        s_mean += spread.sum()
        ratio_num += np.sum(spread / np.trace(Sig, axis1=1, axis2=2))
    I_ce /= nmc
    I_nll /= nmc
    H /= nmc
    V /= nmc
    ev_h, U_h = np.linalg.eigh(H)
    keep = ev_h > 1e-12 * ev_h.max()
    Hinv = (U_h[:, keep] / ev_h[keep]) @ U_h[:, keep].T
    tr_mse = float(np.trace(Hinv @ V))
    ev_v, U_v = np.linalg.eigh(V)
    keep_v = ev_v > 1e-12 * ev_v.max()
    Vinv = (U_v[:, keep_v] / ev_v[keep_v]) @ U_v[:, keep_v].T
    ev_i, U_i = np.linalg.eigh(I_ce)
    keep_i = ev_i > 1e-12 * ev_i.max()
    Iinv = (U_i[:, keep_i] / ev_i[keep_i]) @ U_i[:, keep_i].T
    tr_ce = float(np.trace(H @ Iinv))
    ev_n, U_n = np.linalg.eigh(I_nll)
    keep_n = ev_n > 1e-12 * ev_n.max()
    tr_nll = float(np.trace(H @ ((U_n[:, keep_n] / ev_n[keep_n]) @ U_n[:, keep_n].T)))
    # efficiency check: I_NLL >= H V^{-1} H must hold (MLE efficiency); generalized eigenvalues should be >= 1
    Hvh = H @ Vinv @ H
    eh, Uh = np.linalg.eigh(Hvh)
    kh = eh > 1e-12 * eh.max()
    Hh = Uh[:, kh] / np.sqrt(eh[kh])
    gen_eff = np.linalg.eigvalsh(Hh.T @ I_nll @ Hh)
    gen_nll = np.linalg.eigvalsh((U_i[:, keep_i] / np.sqrt(ev_i[keep_i])).T @ I_nll @ (U_i[:, keep_i] / np.sqrt(ev_i[keep_i])))
    # information of the least-squares estimator is H V^{-1} H (inverse sandwich); its generalized eigenvalues
    # relative to I_CE are the per-direction fractions of the ID information that MSE training retains
    Ih = U_i[:, keep_i] / np.sqrt(ev_i[keep_i])
    gen = np.linalg.eigvalsh(Ih.T @ (H @ Vinv @ H) @ Ih)
    out = dict(n_mc=nmc, p=p, rank_H=int(keep.sum()), rank_I_ce=int(keep_i.sum()),
               tr_H_Iinv_CE=tr_ce, tr_H_Iinv_NLL=tr_nll, tr_Hinv_V_MSE=tr_mse,
               asym_excess_per_step={str(n): dict(CE_gate=tr_ce / (n * M), NLL_gate=tr_nll / (n * M),
                                                  MSE_gate=tr_mse / (n * M)) for n in (24000, 96000)},
               efficiency_check_eig_INLL_vs_HVinvH=dict(min=float(gen_eff.min()), q01=float(np.quantile(gen_eff, 0.01)),
                                                        median=float(np.median(gen_eff))),
               info_fraction_NLL_vs_ICE=dict(median=float(np.median(gen_nll)), mean=float(gen_nll.mean()),
                                             q10=float(np.quantile(gen_nll, 0.1)), q90=float(np.quantile(gen_nll, 0.9)),
                                             max=float(gen_nll.max())),
               mean_spread_per_step=float(s_mean / nmc / M),
               mean_ratio_spread_to_noise=float(ratio_num / nmc),
               info_fraction_HVinvH_vs_ICE=dict(max=float(gen.max()), median=float(np.median(gen)),
                                                mean=float(gen.mean()), q10=float(np.quantile(gen, 0.1)),
                                                q90=float(np.quantile(gen, 0.9))),
               note="p = 918 gauge-fixed gate parameters; asymptotic predictions, not finite-sample results")
    save_json(out, os.path.join(RES, f"diag_fisher_nmc{nmc}.json"))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
