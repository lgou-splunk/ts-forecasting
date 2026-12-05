"""Summarise the P1 falsification runs (out/falsification_shard*.json) into out/p1_falsification_summary.json.

All bound comparisons are made on the identification-cost scale ID = R - R_oracle (sums of pair terms stored
directly), because values like 1e-25 are lost when added to R_oracle ~ 1 in double precision.
Primary reference: importance-sampling (IS) estimate of ID with its SE.  Plain MC (sampling X from the mixture,
scipy densities) is an independent code path but fails for rare-event instances (tiny Bhattacharyya overlap):
there it can even fall below proven lower bounds; we report such cases separately.
Exact-zero instances (coincide family with K=2: the only pair has identical experts, so ID = 0 exactly)
are checked against an absolute floor instead of SE units.
"""
import os
import json
import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for fn in sorted(glob.glob(os.path.join(HERE, "out", "falsification_shard*.json"))):
    rows += json.load(open(fn))
errors = [r for r in rows if "error" in r]
ok = [r for r in rows if "error" not in r]
LOWERS = ["seed_lower", "gcs_lower", "dict_lower"]
UPPERS = ["seed_upper", "chernoff_upper", "genchernoff_upper"]
FLOOR = 1e-25


def q(v, ps=(0, 5, 25, 50, 75, 95, 100)):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return {f"p{p}": float(np.percentile(v, p)) for p in ps} if len(v) else {}


summary = dict(n_total=len(rows), n_errors=len(errors), errors=[(e["spec"], e["error"]) for e in errors])
for fam in ("generic", "illcond", "unident", "coincide"):
    Rall = [r for r in ok if r["spec"]["family"] == fam]
    if not Rall:
        continue
    S = dict(n=len(Rall))
    exact_zero = [r for r in Rall if fam == "coincide" and r["spec"]["K"] == 2]
    R = [r for r in Rall if r not in exact_zero]
    if exact_zero:
        S["exact_zero_instances"] = dict(
            n=len(exact_zero),
            max_abs_bound=float(max(abs(r["ID_" + n]) for r in exact_zero for n in LOWERS + UPPERS)),
            max_IS=float(max(r["ID_IS"] for r in exact_zero)), max_plainMC=float(max(r["ID_MC"] for r in exact_zero)),
            all_below_floor=bool(all(max([abs(r["ID_" + n]) for n in LOWERS + UPPERS] + [r["ID_IS"], r["ID_MC"]]) < FLOOR
                                     for r in exact_zero)))
    S["n_compared"] = len(R)
    ID = np.array([r["ID_IS"] for r in R])
    se = np.array([r["ID_IS_se"] for r in R])
    IDm = np.array([r["ID_MC"] for r in R])
    sem = np.array([r["ID_MC_se"] for r in R])
    maxBC = np.array([r["maxBC"] for r in R])
    S["ID_true_quantiles"] = q(ID)
    S["relative_SE_IS_quantiles"] = q(se / np.maximum(ID, 1e-300))
    S["n_IS_refined"] = int(sum(r.get("IS_refined", False) for r in R))
    # IS vs plain MC, non-rare regime
    nonrare = (maxBC >= 1e-3) & (ID >= 1e-6)
    z = (ID - IDm) / np.sqrt(se ** 2 + sem ** 2)
    S["IS_vs_plainMC_nonrare"] = dict(n=int(nonrare.sum()), z=q(z[nonrare]), max_abs_z=float(np.max(np.abs(z[nonrare]))),
                                      frac_abs_z_gt_3=float(np.mean(np.abs(z[nonrare]) > 3)))
    dl = np.array([r["ID_dict_lower"] for r in R])
    contra = (IDm < dl - 3 * sem) & (dl > 0)
    S["plainMC_below_proven_lower_by_3SE"] = dict(n=int(contra.sum()), max_BC_of_those=float(maxBC[contra].max()) if contra.any() else None,
                                                  IS_consistent_with_bounds_in_those=bool(all(
                                                      (ID[i] >= dl[i] - 4 * se[i]) for i in np.flatnonzero(contra))))
    zid = np.array([r["identity_resid"] / r["identity_resid_se"] for r in Rall])
    S["identity_a_z"] = q(zid)
    S["identity_a_max_abs_z"] = float(np.max(np.abs(zid)))
    S["identity_a_n_abs_z_gt_3"] = int(np.sum(np.abs(zid) > 3))
    S["R_Bayes_le_R_lin_violations"] = int(np.sum(ID > np.array([r["R_lin"] - r["R_oracle"] for r in R]) + 5 * se + 1e-12))
    meaningful = ID > 1e-12          # tightness ratios only where ID is resolvable on the R scale and not degenerate
    S["n_ratio_meaningful"] = int(meaningful.sum())
    for nm in LOWERS:
        lb = np.array([r["ID_" + nm] for r in R])
        zz = (ID - lb) / se
        S[nm] = dict(min_slack_SE=float(zz.min()), n_slack_lt_0=int(np.sum(zz < 0)), n_slack_lt_m3=int(np.sum(zz < -3)),
                     ratio_bound_over_true=q((lb / ID)[meaningful]), worst=R[int(np.argmin(zz))]["spec"])
    for nm in UPPERS:
        ub = np.array([r["ID_" + nm] for r in R])
        zz = (ub - ID) / se
        S[nm] = dict(min_slack_SE=float(zz.min()), n_slack_lt_0=int(np.sum(zz < 0)), n_slack_lt_m3=int(np.sum(zz < -3)),
                     ratio_bound_over_true=q((ub / ID)[meaningful]), worst=R[int(np.argmin(zz))]["spec"])
    # regression upper bound (R scale): closed form vs MC risk of the explicit predictor; slack via IS
    reg = np.array([r["regression_upper"] for r in R])
    regmc = np.array([r["regression_upper_MC"] for r in R])
    regse = np.array([r["regression_upper_MC_se"] for r in R])
    diff = reg - regmc
    tiny = np.abs(diff) < 1e-12 * np.maximum(1, np.abs(reg))
    zr = np.where(tiny, 0.0, diff / np.maximum(regse, 1e-300))
    S["regression_closed_vs_MC_risk"] = dict(z=q(zr), max_abs_z=float(np.max(np.abs(zr))), n_abs_z_gt_3=int(np.sum(np.abs(zr) > 3)))
    ex_cf = reg - np.array([r["R_oracle"] for r in R]) - ID
    ex_mc = np.array([r["regression_excess_MC"] for r in R])
    ex_se = np.array([r["regression_excess_MC_se"] for r in R])
    zr2 = (ex_cf - ex_mc) / np.sqrt(ex_se ** 2 + se ** 2)
    S["regression_slack_vs_IS"] = dict(z=q(ex_cf / se), n_lt_m3=int(np.sum(ex_cf / se < -3)))
    S["regression_excess_closed_minus_pairedMC_z"] = dict(z=q(zr2), max_abs_z=float(np.max(np.abs(zr2))),
                                                          worst=R[int(np.argmax(np.abs(zr2)))]["spec"])
    S["regression_ratio_bound_over_true"] = q(((reg - np.array([r["R_oracle"] for r in R])) / ID)[meaningful])
    S["regression_cond_quantiles"] = q([r["regression_cond"] for r in R])
    S["dict_amp_max_quantiles"] = q([r["dict_amp_max"] for r in R])
    if fam == "generic":
        br = {}
        for key in ("K", "L", "M"):
            for val in sorted(set(r["spec"][key] for r in R)):
                sel = [i for i, r in enumerate(R) if r["spec"][key] == val and meaningful[i]]
                d = {nm: float(np.median([R[i]["ID_" + nm] / R[i]["ID_IS"] for i in sel])) for nm in LOWERS + UPPERS}
                d["regression_upper"] = float(np.median([(R[i]["regression_upper"] - R[i]["R_oracle"]) / R[i]["ID_IS"] for i in sel]))
                br[f"{key}={val}"] = d
        S["median_ratio_by_cell"] = br
        m_ = meaningful
        S["frac_gcs_gt_seed_lower"] = float(np.mean([R[i]["ID_gcs_lower"] > R[i]["ID_seed_lower"] * (1 + 1e-9) for i in np.flatnonzero(m_)]))
        S["frac_dict_gt_gcs"] = float(np.mean([R[i]["ID_dict_lower"] > R[i]["ID_gcs_lower"] * (1 + 1e-9) for i in np.flatnonzero(m_)]))
        S["frac_chernoff_lt_seed_upper"] = float(np.mean([R[i]["ID_chernoff_upper"] < R[i]["ID_seed_upper"] * (1 - 1e-9) for i in np.flatnonzero(m_)]))
        S["frac_genchernoff_lt_chernoff"] = float(np.mean([R[i]["ID_genchernoff_upper"] < R[i]["ID_chernoff_upper"] * (1 - 1e-9) for i in np.flatnonzero(m_)]))
        regID = reg - np.array([r["R_oracle"] for r in R])
        S["frac_regression_lt_genchernoff"] = float(np.mean((regID < np.array([r["ID_genchernoff_upper"] for r in R]))[m_]))
        best_lo = np.array([max(r["ID_" + n] for n in LOWERS) for r in R]) / ID
        best_up = np.minimum(np.array([r["ID_genchernoff_upper"] for r in R]), regID) / ID
        S["best_lower_ratio"] = q(best_lo[m_])
        S["best_upper_ratio"] = q(best_up[m_])
        S["best_closed_form_upper_ratio_excluding_regression"] = q((np.array([r["ID_genchernoff_upper"] for r in R]) / ID)[m_])
    if fam == "unident":
        ex = np.array([r["ID_exact_unident"] for r in R])
        S["unident_IS_minus_exact_z"] = q((ID - ex) / se)
        S["unident_plainMC_minus_exact_z"] = q((IDm - ex) / sem)
        S["unident_seed_lower_rel_err_vs_exact"] = float(np.max(np.abs(np.array([r["ID_seed_lower"] for r in R]) - ex) / ex))
        S["unident_genchernoff_rel_err_vs_exact"] = q((np.array([r["ID_genchernoff_upper"] for r in R]) - ex) / ex)
        S["unident_regression_rel_err_vs_exact"] = q((reg - np.array([r["R_oracle"] for r in R]) - ex) / ex)
    if fam == "coincide":
        S["coincide_pair01_I_max"] = float(max(abs(r["pair01_I"]) for r in Rall))
        S["coincide_pair01_upper_max"] = float(max(abs(r["pair01_seed_upper"]) for r in Rall))
    summary[fam] = S

with open(os.path.join(HERE, "out", "p1_falsification_summary.json"), "w") as fh:
    json.dump(summary, fh, indent=1, default=str)
print(json.dumps(summary, indent=1, default=str))
