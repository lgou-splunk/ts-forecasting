"""Collect my independent results and put them side by side with the implementer's numbers."""
import os
import json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
IMP = os.path.join(os.path.dirname(HERE), "results")


def slope(Ls, Ks):
    Ls, Ks = np.asarray(Ls, float), np.asarray(Ks, float)
    ok = np.isfinite(Ks)
    return float(np.polyfit(np.log(Ls[ok]), np.log(Ks[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")


def main():
    S = json.load(open(os.path.join(IMP, "p1_summary.json")))
    out = {}
    lines = []
    for fam in ("ar", "sin"):
        rows = []
        theirs = {r["L"]: r for r in S[fam]["rows"]}
        for L in (16, 64, 256, 1024):
            p = os.path.join(HERE, f"v_{fam}_L{L}.json")
            if not os.path.exists(p):
                continue
            m = json.load(open(p))
            t = theirs[L]
            tu = t["K"]["uniform"]
            if fam == "ar":
                mu = m["banks"]["uniform"]["K"]
                mj = m["banks"]["jeffreys"]["K"]
                row = dict(L=L, N_mine=m["N"], N_theirs=t["N"],
                           R_mine=m["R_Bayes_predvar"], R_theirs=t["R_ref"],
                           idcost_mine=m["idcost"], idcost_mine_se=m["idcost_se"], idcost_theirs=t["id_cost"],
                           idcost_theirs_se=t["id_cost_se"],
                           K1_mine=mu["1pct"]["K_interp"], K1_mine_band=mu["1pct"]["K_interp_2se"], K1_mine_int=mu["1pct"]["K_int"],
                           K1_theirs=tu["1pct_R"]["K"], K1_theirs_band=[tu["1pct_R"]["K_lo"], tu["1pct_R"]["K_hi"]],
                           K01_mine=mu["0.1pct"]["K_interp"], K01_theirs=tu["0.1pct_R"]["K"],
                           KL_mine=mu["KL0.01"]["K_interp"], KL_theirs=tu["historyKL_0.01"],
                           idc10_mine=mu["10pct_idcost"]["K_interp"], idc10_theirs=tu["10pct_idcost"]["K"],
                           K1J_mine=mj["1pct"]["K_interp"], K1J_theirs=t["K"]["jeffreys"]["1pct_R"]["K"],
                           K01J_mine=mj["0.1pct"]["K_interp"], K01J_theirs=t["K"]["jeffreys"]["0.1pct_R"]["K"],
                           J_mine=m["jeffreys_volume"], J_theirs=t["J"])
            else:
                mk = m["K"]
                row = dict(L=L, N_mine=m["N"], N_theirs=t["N"],
                           R_mine=m["R_Bayes_predvar"], R_theirs=t["R_ref"],
                           idcost_mine=m["idcost"], idcost_mine_se=m["idcost_se"], idcost_theirs=t["id_cost"],
                           idcost_theirs_se=t["id_cost_se"],
                           K1_mine=mk["1pct"]["K_interp"], K1_mine_band=mk["1pct"]["K_interp_2se"], K1_mine_int=mk["1pct"]["K_int"],
                           K1_theirs=tu["1pct_R"]["K"], K1_theirs_band=[tu["1pct_R"]["K_lo"], tu["1pct_R"]["K_hi"]],
                           K01_mine=mk["0.1pct"]["K_interp"], K01_theirs=tu["0.1pct_R"]["K"],
                           KL_mine=mk["KL0.01"]["K_interp"], KL_theirs=tu["historyKL_0.01"],
                           idc10_mine=mk["10pct_idcost"]["K_interp"], idc10_theirs=tu["10pct_idcost"]["K"],
                           K1fc_mine=mk["1pct_forecastable"]["K_interp"], K1fc_theirs=tu["1pct_forecastable"]["K"],
                           s_over_pi2L2_mine=float(np.mean(m["sensitivity_samples"]["s_over_pi2L2"])))
            rows.append(row)
        Ls = [r["L"] for r in rows]
        sl = {}
        for key in ("K1", "K01", "KL", "idc10", "idcost"):
            sl[key] = dict(mine=slope(Ls, [r[f"{key}_mine"] for r in rows]),
                           theirs=slope(Ls, [r[f"{key}_theirs"] for r in rows]))
        out[fam] = dict(rows=rows, slopes=sl)
        lines.append(f"=== {fam} ===")
        for r in rows:
            lines.append(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()
                                  if not isinstance(v, list)) + f" K1_mine_band={np.round(r['K1_mine_band'],2).tolist()}"
                         f" K1_theirs_band={np.round(r['K1_theirs_band'],2).tolist()}")
        lines.append("slopes " + json.dumps(sl))
    print("\n".join(lines))
    json.dump(out, open(os.path.join(HERE, "v_summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
