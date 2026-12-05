"""Low-variance identification cost of the continuous parameter, on the SAME test sets as p1_run
(same seed construction):  R_Bayes = R_oracle(known theta) + E_x[ tr Var_{theta|x}( m_theta(x) ) ]/M.
The second term ('between-node' spread under the reference posterior) is non-negative per history and
has far smaller Monte-Carlo variance than R_ref - R_oracle (which subtracts two O(1) numbers)."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import sys
import time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import scaling_lib as sl  # noqa: E402

out = {}
for fam, L in [("ar", 16), ("ar", 64), ("ar", 256), ("ar", 1024), ("sin", 16), ("sin", 64)]:
    t0 = time.time()
    r = json.load(open(os.path.join(HERE, "results", f"p1_{fam}_L{L}.json")))
    rng = np.random.default_rng(np.random.SeedSequence([r["seed"], 1 if fam == "ar" else 2, L]))
    if fam == "ar":
        theta, X, Y = sl.ar_sample(L, r["N"], rng)
    else:
        (theta, a, b), X, Y = sl.sin_sample(L, r["N"], rng)
    lo, hi = r["prior"]["lo"], r["prior"]["hi"]
    W = hi - lo
    # rebuild the fine reference rule exactly as in p1_run
    gnodes, gw = sl.composite_gl(np.linspace(lo, hi, 33), 8)
    if fam == "ar":
        I = np.array([sl.ar_fisher_exact(p, L) for p in gnodes])
        fine = np.linspace(lo, hi, 4001)
        I_f = np.exp(np.interp(fine, gnodes, np.log(I)))
        P = int(np.ceil(r["theory"]["jeffreys_volume"] * 1.0))
        edges = sl.equal_mass_edges(fine, np.sqrt(I_f), 2 * P, lo, hi)
        ngl = 8
    else:
        I = sl.sin_fisher(gnodes, L)
        width = 1.0 / np.sqrt(10.0 * I.max())
        P = int(np.ceil(W / width))
        edges = np.linspace(lo, hi, 2 * P + 1)
        ngl = 8
    nodes, w = sl.composite_gl(edges, ngl)
    assert len(nodes) == r["reference"]["nodes_fine"], (len(nodes), r["reference"]["nodes_fine"])
    mean, var, logZ, within = sl.bank_predict(fam, X, nodes, np.log(w / W), return_within=True)
    between = (var - within).mean(axis=1)
    Rref = var.mean(axis=1)
    chk = abs(Rref.mean() - r["reference"]["R_Bayes_from_predictive_variance"])
    idc = float(between.mean())
    idc_se = float(between.std(ddof=1) / np.sqrt(len(between)))
    R_or = r["theory"]["R_oracle_known_theta"]
    out[f"{fam}_L{L}"] = dict(identification_cost_between=idc, se=idc_se, R_oracle_known_theta=R_or,
                              R_Bayes_lowvar=R_or + idc, R_Bayes_lowvar_se=idc_se,
                              R_Bayes_predvar_check_abs_diff=float(chk),
                              min_between=float(between.min()))
    print(f"{fam} L={L}: id-cost (between) = {idc:.6f} +- {idc_se:.6f}; R_Bayes = {R_or + idc:.6f}; "
          f"check vs stored R_ref |diff| = {chk:.2e}; {time.time()-t0:.1f}s", flush=True)
json.dump(out, open(os.path.join(HERE, "results", "p1_idcost.json"), "w"), indent=1)
