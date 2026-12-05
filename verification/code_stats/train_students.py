"""Train linear + gated students exactly as the prototype main() does.

Usage: python train_students.py --n 24000 --seeds 0 1 2 ...  [--doc]
Each (n, s) uses its own training stream SeedSequence(ROOT_ENTROPY, spawn_key=(1, n, s)).
--doc additionally re-trains on the document's own training stream
(SeedSequence(20261204).spawn(3)[0], n=24000) to test reproducibility.
Models are saved to models/n{n}_s{s}.npz (skipped if present).
"""
import argparse
import json
import time

import numpy as np

import common as c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[])
    ap.add_argument("--max-iter", type=int, default=800)
    ap.add_argument("--doc", action="store_true")
    args = ap.parse_args()
    print(json.dumps(c.env_info()))
    jobs = [(f"n{args.n}_s{s}", c.seed_seq(1, args.n, s)) for s in args.seeds]
    if args.doc:
        jobs.append(("doc_retrain_n24000", np.random.SeedSequence(c.DOC_SEED).spawn(3)[0]))
    for tag, ss in jobs:
        path = c.MODELS / f"{tag}.npz"
        if path.exists():
            print(f"{tag}: exists, skipped", flush=True)
            continue
        n = 24000 if tag.startswith("doc") else args.n
        t0 = time.time()
        model, opt = c.train_student(n, ss, args.max_iter)
        c.save_model(path, model, opt)
        print(f"{tag}: {time.time() - t0:.1f}s it={opt['iterations']} success={opt['success']} "
              f"gmax={opt['gradient_max_abs']:.2e} loss={opt['loss']:.6f} "
              f"trainCE_student={opt['train_ce_student']:.5f} trainCE_bayes={opt['train_ce_bayes']:.5f} "
              f"msg={opt['message']}", flush=True)


if __name__ == "__main__":
    main()
