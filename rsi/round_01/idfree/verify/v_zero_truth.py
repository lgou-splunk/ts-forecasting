"""Is the selected zero-mean EM solution the zero-mean ML basin?  Zero-mean EM started at the true parameters."""
import sys
from v_core import em, mix_logp
from v_common import *  # noqa
out = {}
for n in (24000,):
    for s in (0, 1, 2):
        X, Y, _ = train_set(s, n)
        Z = np.column_stack((X, Y))
        p, ll, it = em(Z, K0, params=(PI, np.zeros((K0, D)), COV.copy()), zero_mean=True)
        sel = json.load(open(os.path.join(VRES, f"core_n{n}_s{s}.json")))
        best = max(r["train_ll"] for r in sel["em_zero_restarts"])
        out[f"n{n}_s{s}"] = dict(zero_em_from_truth_ll=ll, selected_zero_ll=best, n_iter=it)
        log(n, s, out[f"n{n}_s{s}"])
save_json(out, "zero_mean_em_from_truth.json")
