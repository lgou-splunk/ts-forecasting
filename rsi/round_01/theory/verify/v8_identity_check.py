"""Verifier: identity P1(a) checked against the deterministic quadrature truth.

For instances of v1's generator (L = 1, 2; nonzero means; random pi), draw n joint (Z, X, Y) samples (own sampler, seed
SeedSequence(8880000 + index)), estimate R_Bayes = E||Y - m(X)||^2 / M by plain MC, and compare with
R_oracle + ID_quad, where ID_quad = (1/M) sum_{k<j} E[w_k w_j g_kj] is the quadrature value from out_v1_quadrature_*.json.
Variance reduction: E||Y - m||^2 = E||Y - h_Z(X)||^2 + E||h_Z(X) - m(X)||^2 (cross term has mean 0 given X, Z) is NOT used,
to keep the check direct.
"""
import os, sys, json, glob
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from vlib import Mix
from v1_p1_quadrature import make

rows = []
for fn in sorted(glob.glob(os.path.join(HERE, "out_v1_quadrature_shard*.json"))):
    rows += json.load(open(fn))
quad = {r["index"]: r for r in rows if "error" not in r}
res = []
for idx in sorted(quad)[:60]:
    fam, L, K, M, pi, means, covs = make(idx)
    mix = Mix.from_joint(pi, means, covs, L)
    rng = np.random.default_rng(np.random.SeedSequence(8880000 + idx))
    n = 1_000_000
    z = rng.choice(K, size=n, p=pi)
    XY = np.empty((n, L + M))
    for k in range(K):
        r_ = np.flatnonzero(z == k)
        XY[r_] = means[k] + rng.standard_normal((len(r_), L + M)) @ np.linalg.cholesky(covs[k]).T
    X, Y = XY[:, :L], XY[:, L:]
    la = mix.log_a(X)
    w = np.exp(la - logsumexp(la, axis=1, keepdims=True))
    m = np.einsum("nk,nkm->nm", w, mix.h(X))
    loss = np.sum((Y - m) ** 2, axis=1) / M
    est, se = float(loss.mean()), float(loss.std(ddof=1) / np.sqrt(n))
    target = mix.R_oracle + quad[idx]["ID_true"]
    res.append(dict(index=idx, family=fam, L=L, K=K, M=M, MC=est, se=se, target=target, z=(est - target) / se))
zs = np.array([r["z"] for r in res])
out = dict(n_instances=len(res), max_abs_z=float(np.max(np.abs(zs))), n_abs_z_gt_3=int(np.sum(np.abs(zs) > 3)),
           mean_z=float(zs.mean()), sd_z=float(zs.std(ddof=1)), rows=res)
json.dump(out, open(os.path.join(HERE, "out_v8_identity_check.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
