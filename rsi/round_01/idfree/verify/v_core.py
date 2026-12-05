"""Verifier re-implementation of the core comparison of item I1 on a DIFFERENT test set (250k windows, entropy
31415926) and DIFFERENT training streams (entropy 16180339, keys 0..), with an own EM implementation.

Per (n, seed):
  a_full    : document recipe = prototype train_gate (CE on true IDs, 153 features) + per-mechanism OLS (with icpt)
  a_red     : same, no linear gate features, no expert intercepts (1718-parameter class)
  a2_free   : complete-data MLE (pi_k=n_k/n, sample mean, MLE cov) -> GMR (own GMR code)
  a2_zero   : complete-data MLE with zero means
  em_free   : OWN EM (full cov, free means), R restarts from OWN plain k-means++ seeding + hard assignment,
              selected by TRAINING log-likelihood
  em_zero   : OWN zero-mean EM, R restarts from sign-invariant plain k-means++ seeding, selected by training LL
  em_truth  : EM started at the true parameters (privileged diagnostic: location of the ML basin)
Optional warm start (96k): EM initialised at the selected 24k solution of the same stream (ID-free, legitimate).
usage: python v_core.py N SEED N_RESTART [warm]
"""
import sys
from sklearn.metrics import adjusted_rand_score
from v_common import *  # noqa

sys.path.insert(0, os.path.join(ROOT, "original"))
from closed_form_pipeline import train_gate, fit_linear, quadratic_features  # document recipe

REG = 1e-6


def mix_logp(Z, w, mu, cov):
    n, d = Z.shape
    lp = np.empty((n, len(w)))
    for k in range(len(w)):
        c = np.linalg.cholesky(cov[k])
        r = solve_triangular(c, (Z - mu[k]).T, lower=True)
        lp[:, k] = np.log(w[k]) - np.log(np.diag(c)).sum() - 0.5 * (r * r).sum(0) - 0.5 * d * np.log(2 * np.pi)
    return lp


def em(Z, K, R=None, params=None, zero_mean=False, max_iter=3000, tol=1e-7):
    n, d = Z.shape
    if params is not None:
        lp = mix_logp(Z, *params)
        R = np.exp(lp - logsumexp(lp, axis=1, keepdims=True))
    prev = -np.inf
    for it in range(1, max_iter + 1):
        Nk = R.sum(0) + 1e-10
        w = Nk / n
        mu = np.zeros((K, d)) if zero_mean else (R.T @ Z) / Nk[:, None]
        cov = np.empty((K, d, d))
        for k in range(K):
            Zc = Z - mu[k]
            cov[k] = (Zc * R[:, k:k + 1]).T @ Zc / Nk[k] + REG * np.eye(d)
        lp = mix_logp(Z, w, mu, cov)
        lse = logsumexp(lp, axis=1)
        ll = float(lse.mean())
        R = np.exp(lp - lse[:, None])
        if ll - prev < tol:
            break
        prev = ll
    return (w, mu, cov), ll, it


def kmpp_resp(Z, K, rng, sign_invariant=False):
    """Plain (non-greedy) k-means++ seeding, then hard nearest-seed assignment."""
    n = len(Z)
    idx = [int(rng.integers(n))]

    def dist(c):
        d1 = ((Z - c) ** 2).sum(1)
        return np.minimum(d1, ((Z + c) ** 2).sum(1)) if sign_invariant else d1
    d2 = dist(Z[idx[0]])
    for _ in range(1, K):
        j = int(rng.choice(n, p=d2 / d2.sum()))
        idx.append(j)
        d2 = np.minimum(d2, dist(Z[j]))
    Dm = np.stack([dist(Z[j]) for j in idx], axis=1)
    R = np.zeros((n, K))
    R[np.arange(n), Dm.argmin(1)] = 1.0
    return R


def recovery(T, params):
    w, mu, cov = params
    Zt = np.column_stack((T.X, T.Y))
    az = mix_logp(Zt, w, mu, cov).argmax(1)
    ax = bayes(T.X, gmr_parts(w, mu, cov), w)[1].argmax(1)
    conf = np.zeros((K0, len(w)), dtype=int)
    np.add.at(conf, (T.ids, az), 1)
    return dict(ARI_z=float(adjusted_rand_score(T.ids, az)), ARI_x=float(adjusted_rand_score(T.ids, ax)),
                confusion=conf.tolist())


def proto_predict(X, W, E, linear=True, icp=True):
    F = qfeat(X, linear)
    q = softmax(F @ W)
    Dx = np.column_stack((np.ones(len(X)), X)) if icp else X
    H = np.einsum("nd,kdm->nkm", Dx, E)
    return np.einsum("nk,nkm->nm", q, H), q


def main():
    n, seed, nres = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    warm = len(sys.argv) > 4 and sys.argv[4] == "warm"
    T = test_set()
    X, Y, ids = train_set(seed, n)
    Z = np.column_stack((X, Y))
    out = dict(n=n, seed=seed, n_restarts=nres, warm=warm)
    preds = {}
    t0 = time.time()
    # ---- (a) document recipe -------------------------------------------------------------------
    F, _ = quadratic_features(X)
    Wg, opt = train_gate(F, ids, K0, 800)
    E = np.stack([fit_linear(X[ids == k], Y[ids == k]) for k in range(K0)])
    g, q = proto_predict(T.X, Wg, E)
    preds["a_full"] = g
    Ht = np.stack([T.X @ p["A"].T for p in PARTS], axis=1)
    preds["a_full_gate_true_experts"] = np.einsum("nk,nkm->nm", q, Ht)
    out["a_full_opt"] = dict(nit=opt["iterations"], msg=opt["message"], gmax=opt["gradient_max_abs"])
    Fr = qfeat(X, linear=False)
    Wr, optr = train_gate(Fr, ids, K0, 800)
    Er = np.stack([np.linalg.lstsq(X[ids == k], Y[ids == k], rcond=None)[0] for k in range(K0)])
    preds["a_red"], _ = proto_predict(T.X, Wr, Er, linear=False, icp=False)
    log(f"(a) done {time.time() - t0:.0f}s nit={opt['iterations']},{optr['iterations']}")
    # ---- (a') complete-data MLE ----------------------------------------------------------------
    wk = np.array([np.mean(ids == k) for k in range(K0)])
    mu = np.stack([Z[ids == k].mean(0) for k in range(K0)])
    cv = np.stack([np.cov(Z[ids == k].T, bias=True) for k in range(K0)])
    preds["a2_free"] = gmr_predict(T.X, wk, mu, cv)
    cz = np.stack([Z[ids == k].T @ Z[ids == k] / np.sum(ids == k) for k in range(K0)])
    preds["a2_zero"] = gmr_predict(T.X, wk, np.zeros((K0, D)), cz)
    # expert identity check (a2_free experts == per-mechanism OLS)
    parts = gmr_parts(wk, mu, cv)
    out["a2_vs_ols_expert_maxdiff"] = float(max(np.abs(np.column_stack((p["my"] - p["A"] @ p["mx"], p["A"])).T - E[k]).max()
                                              for k, p in enumerate(parts)))
    # ---- EM ---------------------------------------------------------------------------------------
    (pt, ll_t, it_t) = em(Z, K0, params=(PI, np.zeros((K0, D)), COV.copy()))
    out["em_truth"] = dict(train_ll=ll_t, n_iter=it_t, true_param_ll=float(logsumexp(mix_logp(Z, PI, np.zeros((K0, D)), COV), axis=1).mean()))
    preds["em_truth"] = gmr_predict(T.X, *pt)
    out["em_truth"].update(recovery(T, pt))
    log(f"EM-from-truth LL={ll_t:.5f} it={it_t} true-param LL={out['em_truth']['true_param_ll']:.5f}")
    rows, best = [], None
    rng = np.random.default_rng([seed, n, 8080])
    starts = []
    if warm:
        p24 = np.load(os.path.join(VPAR, f"em_free_n24000_s{seed}.npz"))
        starts.append(("warm24k", dict(params=(p24["w"], p24["mu"], p24["cov"]))))
    for r in range(nres):
        starts.append((f"kmpp{r}", dict(R=kmpp_resp(Z, K0, rng))))
    for lab, kw in starts:
        t1 = time.time()
        p, ll, it = em(Z, K0, **kw)
        g = gmr_predict(T.X, *p)
        ev = evaluate(g, T)
        row = dict(start=lab, train_ll=ll, n_iter=it, approx=ev["approx"], seconds=round(time.time() - t1, 1),
                   in_ML_basin=bool(ll > ll_t - 1e-3))
        rows.append(row)
        log(f"EM free {lab}: LL={ll:.5f} it={it} approx={ev['approx']:.5f} basin={row['in_ML_basin']} {row['seconds']}s")
        if best is None or ll > best[0]:
            best = (ll, lab, p, g)
    out["em_free_restarts"] = rows
    out["em_free_selected"] = best[1]
    preds["em_free"] = best[3]
    out["em_free_recovery"] = recovery(T, best[2])
    np.savez_compressed(os.path.join(VPAR, f"em_free_n{n}_s{seed}.npz"), w=best[2][0], mu=best[2][1], cov=best[2][2])
    # zero-mean EM
    rowsz, bestz = [], None
    for r in range(nres if not warm else max(2, nres // 2)):
        t1 = time.time()
        p, ll, it = em(Z, K0, R=kmpp_resp(Z, K0, rng, sign_invariant=True), zero_mean=True)
        g = gmr_predict(T.X, *p)
        ev = evaluate(g, T)
        rowsz.append(dict(start=f"kmpp_si{r}", train_ll=ll, n_iter=it, approx=ev["approx"], seconds=round(time.time() - t1, 1)))
        log(f"EM zero kmpp_si{r}: LL={ll:.5f} it={it} approx={ev['approx']:.5f}")
        if bestz is None or ll > bestz[0]:
            bestz = (ll, f"kmpp_si{r}", p, g)
    if warm:
        p24 = np.load(os.path.join(VPAR, f"em_zero_n24000_s{seed}.npz"))
        p, ll, it = em(Z, K0, params=(p24["w"], np.zeros((K0, D)), p24["cov"]), zero_mean=True)
        g = gmr_predict(T.X, *p)
        rowsz.append(dict(start="warm24k", train_ll=ll, n_iter=it, approx=evaluate(g, T)["approx"]))
        log(f"EM zero warm24k: LL={ll:.5f} it={it} approx={rowsz[-1]['approx']:.5f}")
        if ll > bestz[0]:
            bestz = (ll, "warm24k", p, g)
    out["em_zero_restarts"] = rowsz
    out["em_zero_selected"] = bestz[1]
    preds["em_zero"] = bestz[3]
    np.savez_compressed(os.path.join(VPAR, f"em_zero_n{n}_s{seed}.npz"), w=bestz[2][0], cov=bestz[2][2])
    # ---- evaluation ------------------------------------------------------------------------------
    out["test"] = {k: evaluate(v, T) for k, v in preds.items()}
    pairs = [("a2_free", "a_full"), ("a2_zero", "a_red"), ("a_red", "a_full"), ("em_free", "a_full"),
             ("em_zero", "a_full"), ("em_zero", "a_red"), ("em_zero", "a2_zero"), ("em_free", "a2_free"),
             ("em_truth", "a2_free"), ("em_free", "em_truth")]
    out["paired"] = {f"{a}-{b}": paired(preds[a], preds[b], T) for a, b in pairs}
    for k, v in out["test"].items():
        log(f"  {k:28s} approx={v['approx']:.5f}+-{v['approx_se']:.5f} excess={v['excess']:.5f}+-{v['excess_se']:.5f}")
    for k, v in out["paired"].items():
        log(f"  {k:22s} dapprox={v['dapprox']:+.5f}+-{v['dapprox_se']:.5f} dmse={v['dmse']:+.5f}+-{v['dmse_se']:.5f}")
    save_json(out, f"core_n{n}_s{seed}.json")


if __name__ == "__main__":
    main()
