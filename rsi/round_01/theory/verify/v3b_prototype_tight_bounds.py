"""Verifier: prototype tightened bounds re-computed with OWN closed-form code and checked by MC (fresh seeds).

(1) Regression upper bound, 43-feature dictionary (affine + tempered likelihoods p_k^tau, 6 taus): own implementation
    of the Gram matrix / cross moments / risk -> compare with the implementer's 0.6217853.
(2) Implementer's explicit 127-feature predictor (their regression_upper + regression_predict): MC of its excess over
    the Bayes mean with OWN posterior code (1.4e6 stratified histories, seed 8080) -> R(f) = R_Bayes + excess.
(3) Gaussian-weighted C-S: for the implementer's optimised weights h* (their gcs_optimize, deterministic), recompute
    b = int h sqrt(a_k a_j) g and G = int h^2 p g with OWN closed forms, and by stratified MC.
(4) Dictionary projection: implementer's candidate functions, OWN b, G, own pseudo-inverse -> value b'G^+b.
(5) Generalised Chernoff: re-optimise theta per pair with own objective (Nelder-Mead + multi-start), compare.
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
from vlib import Mix, gint, LOG2PI
import p1_lib as P1

t0 = time.time()
pm, bank = P1.prototype_mixture()
K, L, M = pm.K, pm.L, pm.M
cov = np.stack([b["covariance"] for b in bank])
mix = Mix.from_joint(np.full(K, 1 / K), np.zeros((K, L + M)), cov, L)
out = {}
ldk = mix.ld
Pk = mix.P
logpi = np.log(mix.pi)


# ------------------------------------------------------------------ (1) own regression closed form
def gauss_moments(P, c):
    """int exp(-x'Px/2 + c) * [1, x, xx'] dx for zero linear term: (mass, mean=0, second moment)."""
    ev, U = np.linalg.eigh(0.5 * (P + P.T))
    if ev.min() <= 0:
        return None
    logm = c + 0.5 * L * LOG2PI - 0.5 * np.sum(np.log(ev))
    Sig = (U / ev) @ U.T
    return np.exp(logm), Sig


def own_regression(taus):
    # features psi_r(x) = exp(-tau_r x'P_k x / 2) (r indexes (k, tau)) plus the constant; basis psi_r * (1, x)
    feats = [np.zeros((L, L))] + [t * Pk[k] for k in range(K) for t in taus]
    R = len(feats)
    d = L + 1
    # normalise each psi by sqrt(E psi^2)
    lsc = np.zeros(R)
    for r, Lr in enumerate(feats):
        s = 0.0
        for l in range(K):
            mass, _ = gauss_moments(2 * Lr + Pk[l], logpi[l] - 0.5 * L * LOG2PI - 0.5 * ldk[l])
            s += mass
        lsc[r] = 0.5 * np.log(s)
    G = np.zeros((R * d, R * d)); Cc = np.zeros((R * d, M))
    for r, Lr in enumerate(feats):
        for s_, Ls in enumerate(feats):
            if s_ < r:
                continue
            blk = np.zeros((d, d))
            for l in range(K):
                mass, Sig = gauss_moments(Lr + Ls + Pk[l], logpi[l] - 0.5 * L * LOG2PI - 0.5 * ldk[l] - lsc[r] - lsc[s_])
                blk[0, 0] += mass
                blk[1:, 1:] += mass * Sig            # zero mean -> E[x]=0, E[xx'] = Sig
            G[r * d:(r + 1) * d, s_ * d:(s_ + 1) * d] = blk
            G[s_ * d:(s_ + 1) * d, r * d:(r + 1) * d] = blk.T
        cb = np.zeros((d, M))
        for l in range(K):
            mass, Sig = gauss_moments(Lr + Pk[l], logpi[l] - 0.5 * L * LOG2PI - 0.5 * ldk[l] - lsc[r])
            cb[1:, :] += mass * Sig @ mix.A[l].T     # E[psi x (A_l x)'] = mass * Sig A_l'
        Cc[r * d:(r + 1) * d] = cb
    EY2 = sum(mix.pi[l] * (np.trace(mix.S[l]) + np.trace(mix.A[l] @ mix.C[l] @ mix.A[l].T)) for l in range(K))
    ev, U = np.linalg.eigh(G)
    keep = ev > 1e-11 * ev.max()
    Theta = (U[:, keep] @ ((U[:, keep].T @ Cc) / ev[keep][:, None])).T
    risk = (EY2 - 2 * np.trace(Theta @ Cc) + np.trace(Theta @ G @ Theta.T)) / M
    return float(risk), float(ev.max() / ev[keep].min())


r43, cond43 = own_regression([0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
out["own_regression_43"] = dict(value=r43, cond=cond43, implementer=0.6217853116093086, diff=r43 - 0.6217853116093086)
print(f"[{time.time() - t0:.0f}s] own regression 43: {out['own_regression_43']}", flush=True)

# ------------------------------------------------------------------ (2) MC of the implementer's 127-feature predictor
z = (np.zeros((L, L)), np.zeros(L), 0.0)
feats = [z]
for k in range(K):
    for t in [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]:
        feats.append((t * pm.P[k], np.zeros(L), 0.0))
for k in range(K):
    for j in range(k + 1, K):
        for t in [0.05, 0.1, 0.2, 0.4]:
            feats.append((t * 0.5 * (pm.P[k] + pm.P[j]), np.zeros(L), 0.0))
ru, info = P1.regression_upper(pm, feats)
rng = np.random.default_rng(8080)
n_per = 200_000
ex_m = []; ex_v = []; rk_m = []; rk_v = []
for l in range(K):
    X = mix.sample_comp(l, n_per, rng)
    f = P1.regression_predict(pm, feats, info, X)
    la = mix.log_a(X)
    w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
    H = mix.h(X)
    m = np.einsum("nk,nkm->nm", w, H)
    e2 = np.sum((f - m) ** 2, axis=1) / M
    a2 = np.sum((H[:, l] - f) ** 2, axis=1) / M
    ex_m.append(e2.mean()); ex_v.append(e2.var(ddof=1) / n_per)
    rk_m.append(a2.mean()); rk_v.append(a2.var(ddof=1) / n_per)
pi = mix.pi
exc = float(np.sum(pi * np.array(ex_m))); exc_se = float(np.sqrt(np.sum(pi ** 2 * np.array(ex_v))))
rk = float(mix.R_oracle + np.sum(pi * np.array(rk_m))); rk_se = float(np.sqrt(np.sum(pi ** 2 * np.array(rk_v))))
out["impl_regression_127"] = dict(closed_form=ru, MC_excess_over_Bayes=exc, MC_excess_se=exc_se, MC_risk=rk, MC_risk_se=rk_se,
                                  z_closed_vs_MC_risk=(ru - rk) / rk_se)
print(f"[{time.time() - t0:.0f}s] regression 127: {out['impl_regression_127']}", flush=True)

# ------------------------------------------------------------------ (3)/(4) lower bounds with own closed forms
def own_b(k, j, Lam, eta):
    """b = int h sqrt(a_k a_j) g ; sqrt(a_k a_j) = exp(-x'(P_k+P_j)x/4 + c), zero means."""
    dA = mix.A[k] - mix.A[j]
    c = 0.5 * (logpi[k] + logpi[j]) - 0.5 * L * LOG2PI - 0.25 * (ldk[k] + ldk[j])
    r = gint(0.5 * (Pk[k] + Pk[j]) + Lam, eta, c, dA, np.zeros(M))
    return None if r is None else r[0] + np.log(r[1])


def own_G(k, j, h1, h2):
    dA = mix.A[k] - mix.A[j]
    vals = []
    for l in range(K):
        r = gint(h1[0] + h2[0] + Pk[l], h1[1] + h2[1], logpi[l] - 0.5 * L * LOG2PI - 0.5 * ldk[l], dA, np.zeros(M))
        if r is None:
            return None
        vals.append(r[0] + np.log(r[1]))
    return float(logsumexp(vals))


gcs_terms, gcs_impl_terms, dict_terms, dict_impl_terms, mc_rows = {}, {}, {}, {}, []
rngm = np.random.default_rng(1357)
Xs = [mix.sample_comp(l, 200_000, rngm) for l in range(K)]
LAs = [mix.log_a(X) for X in Xs]
Hs = [mix.h(X) for X in Xs]
for k in range(K):
    for j in range(k + 1, K):
        F, Lam, eh, inf = P1.gcs_optimize(pm, k, j, maxiter=800)
        gcs_impl_terms[(k, j)] = float(np.exp(F) / M)
        lb = own_b(k, j, Lam, eh)
        lG = own_G(k, j, (Lam, eh), (Lam, eh))
        gcs_terms[(k, j)] = float(np.exp(2 * lb - lG) / M)
        # MC of b and G (stratified)
        bs, bv, Gs, Gv = [], [], [], []
        for l in range(K):
            X, la, H = Xs[l], LAs[l], Hs[l]
            lp = logsumexp(la, axis=1)
            hfun = np.exp(-0.5 * np.einsum("ni,ij,nj->n", X, Lam, X) + X @ eh)
            gg = np.sum((H[:, k] - H[:, j]) ** 2, axis=1)
            bb = hfun * np.exp(0.5 * (la[:, k] + la[:, j]) - lp) * gg
            GG = hfun ** 2 * gg
            bs.append(bb.mean()); bv.append(bb.var(ddof=1) / len(bb)); Gs.append(GG.mean()); Gv.append(GG.var(ddof=1) / len(GG))
        bmc = np.sum(pi * bs); bse = np.sqrt(np.sum(pi ** 2 * bv)); Gmc = np.sum(pi * Gs); Gse = np.sqrt(np.sum(pi ** 2 * Gv))
        val = bmc ** 2 / Gmc / M
        val_se = val * np.sqrt((2 * bse / bmc) ** 2 + (Gse / Gmc) ** 2)
        mc_rows.append(dict(pair=f"{k}-{j}", own_closed=gcs_terms[(k, j)], impl=gcs_impl_terms[(k, j)], MC=float(val), MC_se_approx=float(val_se),
                            z=float((val - gcs_terms[(k, j)]) / val_se), Lam_min_eig=float(np.linalg.eigvalsh(Lam).min())))
        # dictionary
        cands = P1.dict_candidates(pm, k, j, Lam, eh)
        LBd, dinfo = P1.dict_lower_pair_safe(pm, k, j, cands)
        dict_impl_terms[(k, j)] = max(float(LBd / M), gcs_impl_terms[(k, j)])
        used = []
        logb, rows_G = [], []
        for hc in cands:
            b_ = own_b(k, j, hc[0], hc[1])
            if b_ is None:
                continue
            row = []
            ok = True
            for u in used + [hc]:
                g_ = own_G(k, j, hc, u)
                if g_ is None:
                    ok = False
                    break
                row.append(g_)
            if not ok:
                continue
            used.append(hc); logb.append(b_); rows_G.append(row)
        R = len(used)
        LG = np.zeros((R, R))
        for r in range(R):
            for s_, v in enumerate(rows_G[r]):
                LG[r, s_] = LG[s_, r] = v
        scl = 0.5 * np.diag(LG)
        Gm = np.exp(LG - scl[:, None] - scl[None, :]); bvec = np.exp(np.array(logb) - scl)
        ev, U = np.linalg.eigh(Gm)
        keep = ev > 1e-9 * ev.max()
        cvec = U[:, keep] @ ((U[:, keep].T @ bvec) / ev[keep])
        valdict = float((bvec @ cvec) ** 2 / (cvec @ Gm @ cvec))
        dict_terms[(k, j)] = max(valdict / M, gcs_terms[(k, j)])
        mc_rows[-1].update(dict_own=dict_terms[(k, j)], dict_impl=dict_impl_terms[(k, j)], dict_n_used=R,
                           dict_Gcond=float(ev.max() / max(ev.min(), 1e-300)))
        print(f"[{time.time() - t0:.0f}s] pair {k}-{j}: {mc_rows[-1]}", flush=True)
out["gcs"] = dict(own_total=mix.R_oracle + sum(gcs_terms.values()), impl_total=mix.R_oracle + sum(gcs_impl_terms.values()),
                  implementer_reported=0.600211238028763, rows=mc_rows,
                  MC_total=mix.R_oracle + sum(r["MC"] for r in mc_rows),
                  MC_total_se=float(np.sqrt(sum(r["MC_se_approx"] ** 2 for r in mc_rows))))
out["dict"] = dict(own_total=mix.R_oracle + sum(dict_terms.values()), impl_total=mix.R_oracle + sum(dict_impl_terms.values()),
                   implementer_reported=0.6037282825320268)
print(f"[{time.time() - t0:.0f}s] gcs/dict: {json.dumps({k: v for k, v in out['gcs'].items() if k != 'rows'})} {out['dict']}", flush=True)


# ------------------------------------------------------------------ (5) generalised Chernoff, own re-optimisation
def gc_log(k, j, theta):
    e = -theta.copy(); e[k] += 1; e[j] += 1
    P = np.einsum("l,lij->ij", e, Pk)
    c = float(np.sum(e * (logpi - 0.5 * L * LOG2PI - 0.5 * ldk)))
    r = gint(P, np.zeros(L), c, mix.A[k] - mix.A[j], np.zeros(M))
    if r is None:
        return np.inf
    pos = theta > 0
    return float(np.sum(theta[pos] * np.log(theta[pos])) + r[0] + np.log(r[1]))


gc_total = 0.0
rng5 = np.random.default_rng(2468)
for k in range(K):
    for j in range(k + 1, K):
        best = np.inf
        starts = []
        for a in np.linspace(0.1, 0.9, 9):
            z0 = np.full(K, -10.0); z0[k] = np.log(1 - a); z0[j] = np.log(a)
            starts.append(z0)
        starts += [rng5.normal(size=K) * 2 for _ in range(10)]
        for z0 in starts:
            f = lambda zz: min(gc_log(k, j, np.exp(zz - logsumexp(zz))), 1e6)
            if f(z0) >= 1e6:
                continue
            r = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=8000, xatol=1e-9, fatol=1e-12))
            best = min(best, r.fun)
        gc_total += np.exp(best) / M
out["genchernoff_own"] = dict(value=mix.R_oracle + gc_total, implementer=0.6252918071291321)
print(f"[{time.time() - t0:.0f}s] genchernoff own: {out['genchernoff_own']}", flush=True)
out["elapsed_s"] = time.time() - t0
json.dump(out, open(os.path.join(HERE, "out_v3b_prototype_tight_bounds.json"), "w"), indent=1, default=float)
