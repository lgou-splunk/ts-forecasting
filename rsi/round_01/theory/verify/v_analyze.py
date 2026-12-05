"""Verifier: summarise v1 (quadrature truth, L=1,2) and v2 (independent IS truth, L=4,8) falsification outputs."""
import os, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
LOW = ["own_seed_lower", "impl_seed_lower", "impl_gcs_lower", "impl_dict_lower"]
UP = ["own_seed_upper", "impl_seed_upper", "own_chernoff", "impl_chernoff", "impl_genchernoff", "impl_regression"]
summary = {}

# ---------------- v1
rows = []
for fn in sorted(glob.glob(os.path.join(HERE, "out_v1_quadrature_shard*.json"))):
    rows += json.load(open(fn))
err = [r for r in rows if "error" in r]
ok = [r for r in rows if "error" not in r]
S = dict(n=len(rows), n_errors=len(err), errors=[(r["index"], r["error"]) for r in err])
exact0 = [r for r in ok if r["family"] == "coincide" and r["K"] == 2]
rest = [r for r in ok if r not in exact0]
S["n_exact_zero"] = len(exact0)
S["exact_zero_max_abs_bound"] = float(max([abs(r[nm]) for r in exact0 for nm in LOW + UP] + [0.0]))
S["truth_relerr_max"] = float(max(r.get("truth_pair_relerr_max_refined", r["truth_pair_relerr_max"]) for r in rest))
S["n_truth_relerr_gt_1e-6"] = int(sum(r.get("truth_pair_relerr_max_refined", r["truth_pair_relerr_max"]) > 1e-6 for r in rest))
viol = {}
worst = {}
for nm in LOW + UP:
    rel = []
    for r in rest:
        ID = r["ID_true"]
        if ID <= 0:
            continue
        v = (r[nm] - ID) / ID if nm in LOW else (ID - r[nm]) / ID           # > 0 means violation
        tol_rel = (10 * r["ID_true_err"] + 1e-12) / ID + 1e-9
        if nm == "impl_regression":
            tol_rel += 1e-12 / ID          # computed as R(f) - R_oracle (absolute fp error ~1e-15..1e-12)
        rel.append((v, tol_rel, r["index"]))
    viol[nm] = int(sum(v > t for v, t, _ in rel))
    w = max(rel, key=lambda x: x[0])
    worst[nm] = dict(max_rel_violation=float(w[0]), index=w[2])
S["violations_beyond_tolerance"] = viol
S["worst_relative"] = worst
ratios = {}
for nm in LOW + UP:
    v = np.array([r[nm] / r["ID_true"] for r in rest if r["ID_true"] > 1e-12])
    ratios[nm] = {f"p{p}": float(np.percentile(v, p)) for p in (0, 5, 50, 95, 100)}
S["ratio_bound_over_truth"] = ratios
S["own_vs_impl_seed_maxrel"] = float(max(max(abs(r["own_seed_lower"] - r["impl_seed_lower"]) / max(abs(r["impl_seed_lower"]), 1e-300),
                                           abs(r["own_seed_upper"] - r["impl_seed_upper"]) / max(abs(r["impl_seed_upper"]), 1e-300)) for r in rest))
S["own_vs_impl_chernoff_rel_p100"] = float(max((r["own_chernoff"] - r["impl_chernoff"]) / r["impl_chernoff"] for r in rest if r["impl_chernoff"] > 0))
S["by_family"] = {}
for fam in sorted(set(r["family"] for r in rest)):
    sel = [r for r in rest if r["family"] == fam]
    S["by_family"][fam] = dict(n=len(sel), L1=sum(r["L"] == 1 for r in sel), L2=sum(r["L"] == 2 for r in sel),
                               ID_range=[float(min(r["ID_true"] for r in sel)), float(max(r["ID_true"] for r in sel))])
summary["v1_quadrature"] = S

# ---------------- v2
rows = []
for fn in sorted(glob.glob(os.path.join(HERE, "out_v2_highdim_shard*.json"))):
    rows += json.load(open(fn))
if rows:
    err = [r for r in rows if "error" in r]
    ok = [r for r in rows if "error" not in r]
    S2 = dict(n=len(rows), n_errors=len(err), errors=[(r["index"], r["error"]) for r in err])
    exact0 = [r for r in ok if r["family"] == "coincide" and r["K"] == 2]
    rest = [r for r in ok if r not in exact0]
    mins = {}
    for nm in rest[0]["slack_SE"]:
        v = [(r["slack_SE"][nm], r["index"]) for r in rest]
        mins[nm] = dict(min_slack_SE=float(min(v)[0]), at=min(v)[1], n_lt_0=int(sum(x < 0 for x, _ in v)), n_lt_m3=int(sum(x < -3 for x, _ in v)))
    S2["slack"] = mins
    z = [r["regression_implied_ID_z"] for r in rest]
    S2["regression_implied_ID_z"] = dict(min=float(min(z)), max=float(max(z)), n_abs_gt_3=int(sum(abs(x) > 3 for x in z)))
    un = [r for r in rest if r["family"] == "unident"]
    if un:
        S2["unident_IS_minus_exact_z"] = [float((r["ID_IS"] - r["ID_exact_unident"]) / r["ID_IS_se"]) for r in un]
        S2["unident_seed_lower_relerr"] = float(max(abs(r["impl_seed_lower"] - r["ID_exact_unident"]) / r["ID_exact_unident"] for r in un))
    S2["ratio_median"] = {nm: float(np.median([r["ratio"][nm] for r in rest if r["ratio"][nm] is not None])) for nm in rest[0]["ratio"]}
    S2["rel_SE_median"] = float(np.median([r["ID_IS_se"] / r["ID_IS"] for r in rest if r["ID_IS"] > 0]))
    summary["v2_highdim"] = S2
json.dump(summary, open(os.path.join(HERE, "out_v_analyze.json"), "w"), indent=1, default=float)
print(json.dumps(summary, indent=1, default=float))
