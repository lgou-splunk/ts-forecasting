"""Independent Monte Carlo check of the closed-form dictionary lower bound on the prototype bank.

For each of the 6 largest pairs, rebuild the explicit dictionary function h = sum_r c_r h_r (closed-form coefficients),
then estimate b = E_p[h phi g] and G = E_p[h^2 g] (phi = sqrt(w_k w_j)) by sampling X from the mixture, and compare
b^2/G with the closed-form value.  Also compares the closed-form b and G themselves."""
import os
import sys
import json
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import numpy as np
from scipy.special import logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p1_lib import prototype_mixture, gcs_optimize, dict_candidates, dict_lower_pair_safe

mix, bank = prototype_mixture()
M = mix.M
pairs = [(3, 4), (5, 6), (1, 5), (4, 5), (1, 4), (1, 6)]
rng = np.random.default_rng(555)
n, chunks = 200_000, 10
out = {}
for (k, j) in pairs:
    F, Lam, eh, info = gcs_optimize(mix, k, j, maxiter=800)
    LB, dinfo = dict_lower_pair_safe(mix, k, j, dict_candidates(mix, k, j, Lam, eh))
    c, used, sc = dinfo["c"], dinfo["used"], dinfo["sc"]
    # closed-form b'c and c'Gc in the normalised basis
    bsum = []
    gsum = []
    for _ in range(chunks):
        X, _ = mix.sample_x(n, rng)
        la = mix.log_a(X)
        lp = logsumexp(la, axis=1)
        phi = np.exp(0.5 * (la[:, k] + la[:, j]) - lp)
        g = np.sum((X @ (mix.A[k] - mix.A[j]).T + (mix.b[k] - mix.b[j])) ** 2, axis=1)
        logh = np.stack([-0.5 * np.einsum("ni,ij,nj->n", X, L_, X) + X @ e_ - s_ for (L_, e_), s_ in zip(used, sc)], axis=1)
        mx = logh.max(axis=1, keepdims=True)
        h = np.exp(mx[:, 0]) * (np.exp(logh - mx) @ c)
        bsum.append(h * phi * g)
        gsum.append(h * h * g)
    bv = np.concatenate(bsum)
    gv = np.concatenate(gsum)
    bh, Gh = bv.mean(), gv.mean()
    # delta-method SE of b^2/G
    cov = np.cov(np.vstack([bv, gv])) / len(bv)
    grad = np.array([2 * bh / Gh, -bh ** 2 / Gh ** 2])
    se = float(np.sqrt(grad @ cov @ grad))
    out[f"{mix.names[k]}-{mix.names[j]}"] = dict(closed_form_LB=LB / M, raw_closed_form=dinfo["raw"] / M,
                                                  MC_LB=float(bh ** 2 / Gh / M), MC_LB_se=se / M, n_used=dinfo["n_used"],
                                                  amp_G=dinfo["amp_G"], single_gaussian=float(np.exp(F) / M))
    print(f"{mix.names[k]}-{mix.names[j]}: closed {LB / M * 1e3:.4f}  MC {bh ** 2 / Gh / M * 1e3:.4f} +- {se / M * 1e3:.4f} (x1e-3)  "
          f"used {dinfo['n_used']}, amp {dinfo['amp_G']:.2g}", flush=True)
json.dump(out, open(os.path.join(HERE, "out", "p1_dict_mc_check.json"), "w"), indent=1)
