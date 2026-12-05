"""Power of the prototype's single directional-derivative gradient check (train_gate).

Replicates the check verbatim (rng seed 91, point ~ N(0, 0.005^2), one random unit
direction, central difference eps=1e-5, threshold 1e-7) on the document's training
features, with deliberately corrupted analytic gradients. Reports which corruptions
the check would have caught. Also repeats the check at the trained optimum (where
softmax probabilities are far from uniform) to show the point-dependence.
"""
import json

import numpy as np
from scipy.special import logsumexp

import common as c

cfp = c.cfp
s_train = np.random.SeedSequence(c.DOC_SEED).spawn(3)[0]
train, labels = cfp.sample(c.BANK, c.PI, 24000, np.random.default_rng(s_train))
features, _ = cfp.quadratic_features(train[:, :c.L])
classes = c.K
scale = features.std(axis=0)
scale[scale < 1e-8] = 1.0
design = features / scale
target = np.eye(classes)[labels]
reg = 1e-5


def make_objective(mut):
    def objective(flat):
        W = flat.reshape(design.shape[1], classes)
        logits = design @ W
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(target * logp).sum() / len(design)
        p = np.exp(logp)
        if mut == "G3_uniform_probs_in_gradient":
            p = np.full_like(p, 1.0 / classes)
        residual = p - target
        gradient = design.T @ residual / len(design)
        penalty = W.copy()
        penalty[0] = 0.0
        gpen = reg * penalty
        if mut == "G1_regularizer_missing_in_gradient":
            gpen = 0 * gpen
        if mut == "G2_bias_row_penalized_in_gradient_only":
            gpen = reg * W
        g = gradient + gpen
        if mut == "G4_gradient_scaled_1.001":
            g = 1.001 * g
        if mut == "G5_one_coordinate_off_by_1e-3":
            g = g.copy()
            g[100, 3] += 1e-3
        if mut == "G6_one_coordinate_off_by_1e-5":
            g = g.copy()
            g[100, 3] += 1e-5
        return loss + reg * np.square(penalty).sum() / 2, g.ravel()
    return objective


with np.load(c.REPO / "original" / "artifacts" / "trained_model.npz") as z:
    W_opt = (z["gate"] * scale[:, None]).ravel()

res = {}
for mut in ["G0_none", "G1_regularizer_missing_in_gradient", "G2_bias_row_penalized_in_gradient_only",
            "G3_uniform_probs_in_gradient", "G4_gradient_scaled_1.001", "G5_one_coordinate_off_by_1e-3",
            "G6_one_coordinate_off_by_1e-5"]:
    obj = make_objective(mut)
    rng = np.random.default_rng(91)  # verbatim check
    point = rng.normal(scale=0.005, size=design.shape[1] * classes)
    direction = rng.normal(size=point.shape)
    direction /= np.linalg.norm(direction)
    eps = 1e-5
    out = {}
    for where, x in (("prototype_point", point), ("trained_optimum", W_opt)):
        fd = (obj(x + eps * direction)[0] - obj(x - eps * direction)[0]) / (2 * eps)
        an = obj(x)[1] @ direction
        out[where] = dict(error=float(abs(fd - an)), caught=bool(abs(fd - an) >= 1e-7))
    res[mut] = out
    print(f"{mut:42s} at prototype point: err={out['prototype_point']['error']:.2e} caught={out['prototype_point']['caught']}"
          f" | at optimum: err={out['trained_optimum']['error']:.2e} caught={out['trained_optimum']['caught']}")
(c.RESULTS / "gradcheck_power.json").write_text(json.dumps(res, indent=1))
