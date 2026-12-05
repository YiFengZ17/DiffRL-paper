"""H1 (incremental validity) and H2 (localisation) from feature files.

Threshold discipline: the over-estimation label threshold is fixed on the
calibration features (``--calib``) and then applied unchanged to ``--test``.

    python code/scripts/analyze.py --calib results/raw/<calib_run>/features_x0_0200000.npz \
        --test results/raw/<heldout_run>/features_x0_0200000.npz --out results/analysis/h1_hopper_mr.json

NOT RUN in the drafting session.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common  # noqa: F401  (adds code/ to sys.path)
from dpad.evaluation import top_fraction_label
from dpad.stats import cv_predict, delta_auroc, level_importance


def load_many(paths):
    parts = [dict(np.load(p, allow_pickle=False)) for p in paths]
    names = [str(n) for n in parts[0]["base_names"]]
    K = int(parts[0]["K"])
    cat = lambda k: np.concatenate([p[k] for p in parts])
    # Episode ids are only unique within a file: offset them so groups never merge across files.
    groups = np.concatenate([p["episode_id"] + 100000 * j for j, p in enumerate(parts)])
    Xb = np.stack([cat(n) for n in names], 1)
    return dict(Xb=Xb, phi=cat("phi"), e_rel=cat("e_rel"), groups=groups, K=K, base_names=names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--h2", action="store_true")
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cal, te = load_many(args.calib), load_many(args.test)
    _, thr = top_fraction_label(cal["e_rel"], args.frac)
    y, _ = top_fraction_label(te["e_rel"], threshold=thr)
    res = dict(threshold=thr, positive_rate=float(y.mean()), n=int(len(y)), n_groups=int(len(np.unique(te["groups"]))),
               base_names=te["base_names"], calib=args.calib, test=args.test)
    if y.min() == y.max():
        res["status"] = "NO_LABEL_VARIANCE"   # pilot gate P1 fails
    else:
        p_base = cv_predict(te["Xb"], y, te["groups"])
        p_full = cv_predict(np.concatenate([te["Xb"], te["phi"]], 1), y, te["groups"])
        res["H1"] = delta_auroc(y, p_base, p_full, te["groups"], args.n_boot)
        if args.h2:
            res["H2"] = level_importance(te["Xb"], te["phi"], y, te["groups"], te["K"], args.n_perm, l2_grid=(1.0,))
        res["status"] = "OK"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res.get("H1", res), indent=2))


if __name__ == "__main__":
    main()
