"""Train ONE linear + gated student exactly as the prototype main() does (one process per model).

Usage: python train_one.py rep <r>   -> n = 24,000 on stream SeedSequence(CHECK_ROOT, (13, r))
       python train_one.py doc       -> n = 24,000 on the document's stream SeedSequence(20261204).spawn(3)[0]
Saves models/<tag>.npz; prints iterations, stop message and timing.
"""
import json
import sys
import time

import numpy as np

import ccommon as cc

cfp = cc.cfp


def main():
    kind = sys.argv[1]
    if kind == "doc":
        tag, seq = "doc_retrain", np.random.SeedSequence(cc.DOC_SEED).spawn(3)[0]
    else:
        r = int(sys.argv[2])
        tag, seq = f"rep{r}", cc.ss(13, r)
    n = 24000
    t0 = time.time()
    train, labels = cfp.sample(cc.BANK, cc.PI, n, np.random.default_rng(seq))
    X, Y = train[:, :cc.L], train[:, cc.L:]
    lin = cfp.fit_linear(X, Y)
    feats, idx = cfp.quadratic_features(X)
    gate, opt = cfp.train_gate(feats, labels, cc.K, 800)
    experts = np.stack([cfp.fit_linear(X[labels == k], Y[labels == k]) for k in range(cc.K)])
    opt["seconds"] = time.time() - t0
    opt["class_counts"] = np.bincount(labels, minlength=cc.K).tolist()
    np.savez_compressed(cc.MODELS / f"{tag}.npz", gate=gate, experts=experts, linear=lin,
                        optimizer=json.dumps(opt))
    msg = f"{tag}: {opt['seconds']:.1f}s it={opt['iterations']} success={opt['success']} " \
          f"gmax={opt['gradient_max_abs']:.2e} msg={opt['message']} env={json.dumps(cc.env())}"
    if kind == "doc":
        art = cc.doc_artifact()
        msg += " | max|diff| vs artifact: gate %.3g experts %.3g linear %.3g" % (
            np.abs(gate - art["gate"]).max(), np.abs(experts - art["experts"]).max(),
            np.abs(lin - art["linear"]).max())
    print(msg, flush=True)


if __name__ == "__main__":
    main()
