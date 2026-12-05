"""Verifier: local (second-order) gate-term / dCE ratio inside the quadratic-softmax gate class.

Own implementation.  Checks (i) stability of the extreme generalised eigenvalues of (F_pr, F_CE) with 4x larger
samples and different seeds, (ii) OUT-OF-SAMPLE Rayleigh quotients of the extreme eigenvectors (the in-sample
maximum of a noisy 918-dim pencil is biased upward), (iii) exact (not quadratic) dCE and gate term for finite
perturbations W* + s v of the exact Bayes gate on an independent sample, (iv) the quadratic prediction for the trained
student.
"""
import os, sys, json, time
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, "/home/user/ts-forecasting/original")
from closed_form_pipeline import pattern_bank, sample, bayes_prediction, quadratic_features, exact_gate_coefficients
HERE = os.path.dirname(os.path.abspath(__file__))
t0 = time.time()
L, M = 16, 8
bank = pattern_bank(L, M)
K = len(bank)
pi = np.full(K, 1 / K)
W_st = np.load("/home/user/ts-forecasting/original/artifacts/trained_model.npz")["gate"]
NPER = int(sys.argv[1]) if len(sys.argv) > 1 else 240_000

# fixed feature scale from a separate pilot sample (so that all pencils use the same parametrisation)
Zp, _ = sample(bank, pi, 100_000, np.random.default_rng(5))
Fp, idx = quadratic_features(Zp[:, :L])
sc = Fp.std(axis=0); sc[0] = 1.0
Wstar = exact_gate_coefficients(bank, pi, L, idx)
d = len(sc)
Kf = K - 1


def pencils(n, seed, chunk=40_000):
    rng = np.random.default_rng(seed)
    Fce = np.zeros((Kf * d, Kf * d)); Fpr = np.zeros((Kf * d, Kf * d))
    done = 0
    while done < n:
        m_ = min(chunk, n - done)
        Z, _ = sample(bank, pi, m_, rng)
        X = Z[:, :L]
        F, _ = quadratic_features(X, idx)
        Fs = F / sc
        mb, _, w, h = bayes_prediction(X, bank, pi)
        H = h - mb[:, None, :]
        Om = np.einsum("nk,kl->nkl", w, np.eye(K)) - np.einsum("nk,nl->nkl", w, w)
        Bm = np.einsum("nkl,nlm->nkm", Om, H)
        Gp = np.einsum("nkm,nlm->nkl", Bm, Bm)
        for k in range(Kf):
            for l in range(k, Kf):
                a = (Fs * Om[:, k, l][:, None]).T @ Fs
                b = (Fs * Gp[:, k, l][:, None]).T @ Fs
                Fce[k * d:(k + 1) * d, l * d:(l + 1) * d] += a
                Fpr[k * d:(k + 1) * d, l * d:(l + 1) * d] += b
        done += m_
    for k in range(Kf):
        for l in range(k + 1, Kf):
            Fce[l * d:(l + 1) * d, k * d:(k + 1) * d] = Fce[k * d:(k + 1) * d, l * d:(l + 1) * d].T
            Fpr[l * d:(l + 1) * d, k * d:(k + 1) * d] = Fpr[k * d:(k + 1) * d, l * d:(l + 1) * d].T
    return Fce / n, Fpr / n


def geig(Fce, Fpr):
    ev, U = np.linalg.eigh(Fce)
    keep = ev > 1e-10 * ev.max()
    T = U[:, keep] / np.sqrt(ev[keep])
    lam, V = np.linalg.eigh(T.T @ Fpr @ T)
    return lam, T @ V, int(keep.sum()), float(ev.min() / ev.max())


def rq(v, Fce, Fpr):
    return float(2 * (v @ Fpr @ v) / (v @ Fce @ v))


out = {}
P = {}
for nm, seed in (("A", 1111), ("B", 2222)):
    P[nm] = pencils(NPER, seed)
    lam, V, nk, cond = geig(*P[nm])
    P[nm] = P[nm] + (lam, V)
    out[f"sample{nm}"] = dict(n=NPER, n_kept=nk, Fce_cond=cond, ratio_max=float(2 * lam.max()), ratio_min=float(2 * lam.min()),
                             ratio_p50=float(2 * np.median(lam)), ratio_p99=float(2 * np.percentile(lam, 99)))
    print(f"[{time.time() - t0:.0f}s] sample {nm}: {out[f'sample{nm}']}", flush=True)
Fce_pool = 0.5 * (P["A"][0] + P["B"][0]); Fpr_pool = 0.5 * (P["A"][1] + P["B"][1])
lam, Vp, nk, cond = geig(Fce_pool, Fpr_pool)
out["pooled"] = dict(n=2 * NPER, ratio_max=float(2 * lam.max()), ratio_min=float(2 * lam.min()), ratio_p50=float(2 * np.median(lam)))
# out-of-sample Rayleigh quotients
vA_top, vA_bot = P["A"][3][:, -1], P["A"][3][:, 0]
vB_top, vB_bot = P["B"][3][:, -1], P["B"][3][:, 0]
out["out_of_sample"] = dict(
    topA_inA=rq(vA_top, *P["A"][:2]), topA_inB=rq(vA_top, *P["B"][:2]),
    topB_inB=rq(vB_top, *P["B"][:2]), topB_inA=rq(vB_top, *P["A"][:2]),
    botA_inA=rq(vA_bot, *P["A"][:2]), botA_inB=rq(vA_bot, *P["B"][:2]),
    botB_inB=rq(vB_bot, *P["B"][:2]), botB_inA=rq(vB_bot, *P["A"][:2]))
# best out-of-sample top: top-20 eigvecs of A evaluated in B
lamA, VA = P["A"][2], P["A"][3]
oos = [rq(VA[:, -i], *P["B"][:2]) for i in range(1, 21)]
out["out_of_sample"]["top20_of_A_max_in_B"] = float(max(oos))
print(f"[{time.time() - t0:.0f}s] pooled/oos: {out['pooled']} {out['out_of_sample']}", flush=True)

# exact finite perturbations on an independent sample C
rngC = np.random.default_rng(3333)
Zc, _ = sample(bank, pi, 200_000, rngC)
Xc = Zc[:, :L]
Fc, _ = quadratic_features(Xc, idx)
mc, _, wc, hc = bayes_prediction(Xc, bank, pi)
Hc = hc - mc[:, None, :]
logwc = np.log(np.clip(wc, 1e-300, None))
l_star = Fc @ Wstar


def exact_pair(v, s):
    dWs = np.zeros((d, K))
    dWs[:, :Kf] = v.reshape(Kf, d).T * s
    dl = Fc @ (dWs / sc[:, None])
    lg = l_star + dl
    logq = lg - logsumexp(lg, axis=1, keepdims=True)
    q = np.exp(logq)
    KL = np.sum(wc * (logwc - logq), axis=1)
    E2 = np.einsum("nk,nkm->nm", q - wc, Hc)
    gM = np.sum(E2 ** 2, axis=1)
    return float(KL.mean()), float(gM.mean())


rows = []
rng_dir = np.random.default_rng(77)
dirs = [("topA", vA_top), ("botA", vA_bot), ("topPooled", Vp[:, -1]), ("botPooled", Vp[:, 0])] + \
       [(f"rand{i}", rng_dir.standard_normal(Kf * d)) for i in range(4)]
for nm, v in dirs:
    v = v / np.sqrt(0.5 * v @ Fce_pool @ v)       # unit predicted dCE
    for target in (0.02, 0.002):
        s = np.sqrt(target)
        dce, gm = exact_pair(v, s)
        rows.append(dict(direction=nm, target_dCE=target, dCE_exact=dce, Mgate_exact=gm, ratio_exact=gm / dce,
                         ratio_quadratic_pooled=rq(v, Fce_pool, Fpr_pool)))
out["finite_perturbations_sampleC"] = rows
print(f"[{time.time() - t0:.0f}s] perturbations: {json.dumps(rows)}", flush=True)
# trained student, quadratic prediction
dW = W_st - Wstar
dW = dW - dW[:, [K - 1]]
dv = np.concatenate([dW[:, k] * sc for k in range(Kf)])
out["student_quadratic"] = dict(dCE=float(0.5 * dv @ Fce_pool @ dv), Mgate=float(dv @ Fpr_pool @ dv))
lg = Fc @ W_st
logq = lg - logsumexp(lg, axis=1, keepdims=True)
q = np.exp(logq)
out["student_exact_sampleC"] = dict(dCE=float(np.mean(np.sum(wc * (logwc - logq), axis=1))),
                                    Mgate=float(np.mean(np.sum(np.einsum("nk,nkm->nm", q - wc, Hc) ** 2, axis=1))))
out["elapsed_s"] = time.time() - t0
json.dump(out, open(os.path.join(HERE, "out_v5b_p2_local.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
