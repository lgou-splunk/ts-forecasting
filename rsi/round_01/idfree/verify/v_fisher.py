"""Verifier re-implementation of the local-asymptotic gate analysis (claims 04, 11, 12).

Independent choices vs the implementer: reference (gauge) component = white (index 0) instead of the last one;
standardized features (traces and generalized eigenvalues are invariant to linear reparameterization); different
Monte Carlo seed and size; own per-window coefficient-matrix formulation  sum_n C_n (x) phi_n phi_n'.
Also evaluates the quantity the pointwise bound of Prop. 2(iii) actually needs: S(x)/lambda_min(Cov(y|x)),
and the Var_w(a)-weighted bound per direction, versus the implementer's S(x)/tr Cov(y|x).

usage: python v_fisher.py N_MC N_YDRAWS
"""
import sys
from v_common import *  # noqa


def main():
    nmc, R = int(sys.argv[1]), int(sys.argv[2])
    X, _, _ = make_set(55555, nmc)
    Fraw = qfeat(X)
    mu, sd = Fraw.mean(0), Fraw.std(0)
    mu[0], sd[0] = 0.0, 1.0
    Phi_all = (Fraw - mu) / sd
    P = Phi_all.shape[1]
    J = K0 - 1                           # free gate columns 1..6 (white = reference)
    p = J * P
    S_k = np.stack([pt["S"] for pt in PARTS])
    LS = np.linalg.cholesky(S_k)
    Sinv = np.linalg.inv(S_k)
    logdetS = 2 * np.log(np.diagonal(LS, axis1=1, axis2=2)).sum(1)
    rng = np.random.default_rng(66666)
    acc = {k: np.zeros((J, J, P, P)) for k in ("CE", "H", "V", "NLL")}
    stats = dict(S=[], trSig=[], lmin=[])
    chunk = 4000
    for s in range(0, nmc, chunk):
        Xc, Phi = X[s:s + chunk], Phi_all[s:s + chunk]
        nc = len(Xc)
        m, w, h = bayes(Xc)
        d = h - m[:, None, :]
        Sig = np.einsum("nk,kab->nab", w, S_k) + np.einsum("nk,nka,nkb->nab", w, d, d)
        Sx = np.einsum("nk,nk->n", w, (d ** 2).sum(-1))
        stats["S"].append(Sx)
        stats["trSig"].append(np.trace(Sig, axis1=1, axis2=2))
        stats["lmin"].append(np.linalg.eigvalsh(Sig)[:, 0])
        wf = w[:, 1:]
        df = d[:, 1:]
        C = {}
        C["CE"] = np.einsum("nj,jl->njl", wf, np.eye(J)) - wf[:, :, None] * wf[:, None, :]
        C["H"] = wf[:, :, None] * wf[:, None, :] * np.einsum("nja,nla->njl", df, df)
        C["V"] = wf[:, :, None] * wf[:, None, :] * np.einsum("nja,nab,nlb->njl", df, Sig, df)
        # conditional-NLL information: E_y[(r-w)(r-w)'] with r = posterior given (x, y), y ~ p(y|x)
        Cn = np.zeros((nc, J, J))
        cw = np.cumsum(w, axis=1)
        for _ in range(R):
            kk = np.minimum((rng.random(nc)[:, None] > cw).sum(1), K0 - 1)
            yd = h[np.arange(nc), kk] + np.einsum("nab,nb->na", LS[kk], rng.standard_normal((nc, M)))
            e = yd[:, None, :] - h
            lr = np.log(np.clip(w, 1e-300, None)) - 0.5 * logdetS[None] - 0.5 * np.einsum("nka,kab,nkb->nk", e, Sinv, e)
            r = np.exp(lr - logsumexp(lr, axis=1, keepdims=True))
            dl = (r - w)[:, 1:]
            Cn += dl[:, :, None] * dl[:, None, :] / R
        C["NLL"] = Cn
        for key in acc:
            for j in range(J):
                for l in range(j, J):
                    blk = (Phi * C[key][:, j, l][:, None]).T @ Phi
                    acc[key][j, l] += blk
                    if l != j:
                        acc[key][l, j] += blk.T
        log(f"chunk {s // chunk + 1}/{(nmc + chunk - 1) // chunk}")
    mats = {k: v.transpose(0, 2, 1, 3).reshape(p, p) / nmc for k, v in acc.items()}
    I_ce, H, V, I_nll = mats["CE"], mats["H"], mats["V"], mats["NLL"]
    out = dict(n_mc=nmc, y_draws=R, p=p, gauge="white (component 0) fixed at 0", features="standardized")
    out["cond"] = {k: float(np.linalg.cond(v)) for k, v in mats.items()}
    tr_ce = float(np.trace(np.linalg.solve(I_ce, H)))
    tr_nll = float(np.trace(np.linalg.solve(I_nll, H)))
    tr_mse = float(np.trace(np.linalg.solve(H, V)))
    out["traces"] = dict(tr_H_Ice_inv=tr_ce, tr_H_Inll_inv=tr_nll, tr_V_H_inv=tr_mse)
    out["asym_excess_per_step"] = {str(n): dict(CE=tr_ce / (n * M), NLL=tr_nll / (n * M), MSE=tr_mse / (n * M))
                                   for n in (24000, 48000, 96000)}
    # generalized eigenvalues relative to I_CE
    Lc = np.linalg.cholesky(I_ce)
    Li = np.linalg.inv(Lc)
    HVH = H @ np.linalg.solve(V, H)
    HVH = 0.5 * (HVH + HVH.T)
    g_mse, U = np.linalg.eigh(Li @ HVH @ Li.T)
    g_nll = np.linalg.eigvalsh(Li @ I_nll @ Li.T)
    q = lambda a: dict(min=float(a.min()), q10=float(np.quantile(a, .1)), median=float(np.median(a)),
                       mean=float(a.mean()), q90=float(np.quantile(a, .9)), max=float(a.max()))
    out["gen_eig_HVinvH_vs_Ice"] = q(g_mse)
    out["gen_eig_Inll_vs_Ice"] = q(g_nll)
    Lh = np.linalg.cholesky(HVH)
    Lhi = np.linalg.inv(Lh)
    out["gen_eig_Inll_vs_HVinvH"] = q(np.linalg.eigvalsh(Lhi @ I_nll @ Lhi.T))
    out["min_eig_Ice_minus_Inll_rel"] = float(np.linalg.eigvalsh(Li @ (I_ce - I_nll) @ Li.T).min())
    # S / sigma^2 statistics
    Sx, trS, lmin = (np.concatenate(stats[k]) for k in ("S", "trSig", "lmin"))
    out["spread"] = dict(mean_S_per_step=float(Sx.mean() / M),
                         mean_S_over_trSig=float(np.mean(Sx / trS)),
                         mean_S_over_avg_step_var=float(np.mean(M * Sx / trS)),
                         mean_S_over_lmin=float(np.mean(Sx / lmin)), median_S_over_lmin=float(np.median(Sx / lmin)),
                         q90_S_over_lmin=float(np.quantile(Sx / lmin, .9)), frac_S_over_lmin_gt1=float(np.mean(Sx / lmin > 1)),
                         min_lmin=float(lmin.min()), median_lmin=float(np.median(lmin)))
    # Var_w(a)-weighted pointwise bound for the top-3 and median generalized eigen-directions of HV^-1H vs I_CE
    dirs = {"top1": U[:, -1], "top2": U[:, -2], "median": U[:, len(g_mse) // 2]}
    bnd = {}
    for nm, u in dirs.items():
        delta = (Li.T @ u).reshape(J, P)       # back to theta coordinates (I_ce-normalised direction)
        num_l = num_t = den = 0.0
        for s in range(0, nmc, chunk):
            Xc, Phi = X[s:s + chunk], Phi_all[s:s + chunk]
            _, w, _ = bayes(Xc)
            a = np.concatenate((np.zeros((len(Xc), 1)), Phi @ delta.T), axis=1)
            va = (w * a ** 2).sum(1) - (w * a).sum(1) ** 2
            sl = slice(s, s + len(Xc))
            num_l += np.sum(Sx[sl] / lmin[sl] * va)
            num_t += np.sum(Sx[sl] / trS[sl] * va)
            den += va.sum()
        frac = float(u @ (Li @ HVH @ Li.T) @ u)
        bnd[nm] = dict(actual_fraction=frac, bound_with_lambda_min=float(num_l / den),
                       implementer_style_S_over_trSig=float(num_t / den))
    out["pointwise_bound_check"] = bnd
    save_json(out, f"fisher_nmc{nmc}_R{R}.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
