"""Claim 15 check (parameter counts) by an independent route: numerical rank of the Jacobian of the predictor
g(x; theta) w.r.t. its parameters (local identifiability / dimension of the function class), plus independent
checks of the bank-specific structural facts.

  class F2023 : gate [1,x,x_i x_j] x 7 columns + affine experts 7x17x8  (prototype parameterisation)
  class F1870 : same, softmax gauge fixed (column 0 = 0)
  class F1718 : gate [1,x_i x_j] x 6 free columns + linear experts 7x16x8 (zero-mean, gauge fixed)
Jacobian rank evaluated at the exact Bayes parameters and at a random generic point, on 3000 test histories.
"""
from v_common import *  # noqa


def jac_gram(X, W, E, linear, icp, free_cols, mu, sd):
    """Accumulate J'J where J = d g / d theta, theta = [W[:, free_cols] (standardised feats), E]."""
    P = W.shape[0]
    Kf = len(free_cols)
    Dd = E.shape[1]
    p = P * Kf + E.size
    G = np.zeros((p, p))
    for s in range(0, len(X), 300):
        Xc = X[s:s + 300]
        n = len(Xc)
        Phi = (qfeat(Xc, linear) - mu) / sd
        Dx = np.column_stack((np.ones(n), Xc)) if icp else Xc
        q = softmax(Phi @ W)
        H = np.einsum("nd,kdm->nkm", Dx, E)
        g = np.einsum("nk,nkm->nm", q, H)
        Jg = np.einsum("nk,nkm,nf->nmkf", q[:, free_cols], H[:, free_cols] - g[:, None, :], Phi)  # n,M,Kf,P
        Jg = Jg.transpose(0, 1, 2, 3).reshape(n, M, Kf * P)
        Je = np.zeros((n, M, E.size))
        # dg_m / dE[k, d, m'] = q_k Dx_d delta_{m m'}
        Ek = np.einsum("nk,nd->nkd", q, Dx)                     # n,K,Dd
        for m in range(M):
            idx = (np.arange(E.shape[0])[:, None] * Dd * M + np.arange(Dd)[None, :] * M + m).ravel()
            Je[:, m, idx] = Ek.reshape(n, -1)
        Jm = np.concatenate((Jg, Je), axis=2).reshape(n * M, p)
        G += Jm.T @ Jm
    return G


def rank_info(G):
    d = np.sqrt(np.diag(G))
    d[d == 0] = 1.0
    C = G / d[:, None] / d[None, :]
    ev = np.linalg.eigvalsh(C)
    ev = ev[::-1]
    tol = 1e-9 * ev[0]
    return dict(p=int(len(ev)), rank=int((ev > tol).sum()), smallest_kept=float(ev[(ev > tol)].min()),
                largest_dropped=float(ev[ev <= tol].max()) if (ev <= tol).any() else None,
                gap_ratio=float(ev[(ev > tol)].min() / max(abs(ev[ev <= tol]).max(), 1e-300)) if (ev <= tol).any() else None)


def exact_params(linear, icp):
    P = 1 + (L if linear else 0) + len(QI[0])
    W = np.zeros((P, K0))
    E = np.zeros((K0, L + (1 if icp else 0), M))
    for k, pt in enumerate(PARTS):
        Pk = np.linalg.inv(COV[k][:L, :L])
        W[0, k] = np.log(PI[k]) - 0.5 * pt["logdet"]
        W[(1 + L if linear else 1):, k] = np.where(QI[0] == QI[1], -0.5 * Pk[QI], -Pk[QI])
        E[k, (1 if icp else 0):] = pt["A"].T
    return W, E


def main():
    T = test_set()
    X = T.X[:3000]
    out = {}
    rng = np.random.default_rng(2718)
    for cls, linear, icp, free in (("F2023", True, True, list(range(K0))), ("F1870", True, True, list(range(1, K0))),
                                   ("F1718", False, False, list(range(1, K0)))):
        F = qfeat(T.X[:50000], linear)
        mu, sd = F.mean(0), F.std(0)
        mu[0], sd[0] = 0.0, 1.0
        Wr, E = exact_params(linear, icp)
        # convert raw gate to standardized coordinates
        Ws = Wr * sd[:, None]
        Ws[0] = Wr[0] + (mu[1:, None] * Wr[1:]).sum(0)
        Ws = Ws - Ws[:, :1]
        res = {}
        for pt_name, (Wp, Ep) in {"truth": (Ws, E),
                                   "generic": (Ws + rng.normal(scale=0.3, size=Ws.shape) * (np.arange(K0) > 0),
                                               E + rng.normal(scale=0.1, size=E.shape))}.items():
            G = jac_gram(X, Wp, Ep, linear, icp, free, mu, sd)
            res[pt_name] = rank_info(G)
            log(cls, pt_name, res[pt_name])
        out[cls] = res
    # bank structure facts (independent re-derivation)
    sig2 = NOISE + JIT
    Jr = np.eye(L)[::-1]
    Pw = np.linalg.inv(COV[0][:L, :L])
    facts = {}
    for k, nm in enumerate(NAMES):
        A = PARTS[k]["A"]
        sv = np.linalg.svd(A, compute_uv=False)
        Pk = np.linalg.inv(COV[k][:L, :L])
        facts[nm] = dict(A_singular_values_rel=[float(x) for x in (sv[:4] / max(sv[0], 1e-300))],
                         centrosym_rel_err=float(np.abs(Jr @ Pk @ Jr - Pk).max() / np.abs(Pk).max()))
        if nm in ("periodic", "trend"):
            alpha = 1 / sig2 - 1 / (1 + sig2)
            ev = np.sort(np.abs(np.linalg.eigvalsh(alpha * np.eye(L) - (Pk - Pw))))[::-1]
            facts[nm]["alphaI_minus_dP_eig3_over_eig1"] = float(ev[2] / ev[0])
    t = np.arange(-L + 1, M + 1)
    Dx, Dy = np.diag((-1.0) ** t[:L]), np.diag((-1.0) ** t[L:])
    facts["AR_sign_flip_A_err"] = float(np.abs(Dy @ PARTS[1]["A"] @ Dx - PARTS[2]["A"]).max())
    facts["AR_sign_flip_logdet_diff"] = float(PARTS[1]["logdet"] - PARTS[2]["logdet"])
    out["bank_facts"] = facts
    # arithmetic of the counts
    cs = L * (L + 2) // 4
    out["counts"] = dict(F2023=153 * 7 + 7 * 17 * 8, F1870=153 * 6 + 7 * 17 * 8, F1718=137 * 6 + 7 * 16 * 8,
                         redundancy=dict(gauge=153, linear_gate_after_gauge=16 * 6, intercepts=7 * 8),
                         bank_652=dict(gate=(1 + cs) * 3 + 2 * (2 + (2 * L - 1)), expert=(L + M - 1) + 2 * (2 * (L + M) - 4) + 2 * L * M))
    out["counts"]["bank_652"]["total"] = out["counts"]["bank_652"]["gate"] + out["counts"]["bank_652"]["expert"]
    save_json(out, "params_rank.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
