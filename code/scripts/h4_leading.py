"""H4: does the checkpoint-level DPAD profile predict later collapse?

For every agent run directory, reads ``train_log.jsonl`` (eval_norm_mean per
checkpoint) and the per-checkpoint feature files ``features_x0_<step>.npz``
written by ``diagnose.py``. Builds one row per checkpoint i:

    x_i  = mean over states of [baselines | phi] at checkpoint i
    y_i  = 1 if some checkpoint j in i+1..i+m has
           norm_j <= max(norm_0..norm_i) - drop     (collapse)

and compares grouped-by-run CV AUROC of baselines vs baselines + phi.

    python code/scripts/h4_leading.py --runs results/raw/*__dql-* --out results/analysis/h4.json

NOT RUN in the drafting session.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import common  # noqa: F401
from dpad.stats import cv_predict, delta_auroc


def collapse_labels(norm: np.ndarray, m: int = 3, drop: float = 10.0) -> np.ndarray:
    """``y[i]`` (NaN where fewer than m future checkpoints exist)."""
    y = np.full(len(norm), np.nan)
    for i in range(len(norm) - m):
        best = norm[: i + 1].max()
        y[i] = float((norm[i + 1: i + 1 + m] <= best - drop).any())
    return y


def run_rows(run_dir: Path, m: int, drop: float, tag: str = "x0"):
    evals = {}
    for line in (run_dir / "train_log.jsonl").read_text().splitlines():
        d = json.loads(line)
        if "eval_norm_mean" in d:
            evals[d["step"]] = d["eval_norm_mean"]
    steps = sorted(evals)
    norm = np.array([evals[s] for s in steps])
    y = collapse_labels(norm, m, drop)
    X, keep = [], []
    names = None
    for i, s in enumerate(steps):
        f = run_dir / f"features_{tag}_{s:07d}.npz"
        if np.isnan(y[i]) or not f.exists():
            continue
        d = np.load(f)
        names = [str(n) for n in d["base_names"]]
        X.append(np.r_[[d[n].mean() for n in names], d["phi"].mean(0)])
        keep.append(i)
    return (np.array(X), y[keep], names) if X else (None, None, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--drop", type=float, default=10.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    Xs, ys, gs, names = [], [], [], None
    for j, r in enumerate(args.runs):
        X, y, nm = run_rows(Path(r), args.m, args.drop)
        if X is None:
            continue
        Xs.append(X); ys.append(y); gs.append(np.full(len(y), j)); names = nm
    X, y, g = np.concatenate(Xs), np.concatenate(ys).astype(int), np.concatenate(gs)
    nb = len(names)
    res = dict(n_rows=int(len(y)), n_runs=int(len(np.unique(g))), positive_rate=float(y.mean()), m=args.m, drop=args.drop)
    if y.min() == y.max():
        res["status"] = "NO_LABEL_VARIANCE"
    else:
        k = min(5, len(np.unique(g)))
        pb = cv_predict(X[:, :nb], y, g, k=k)
        pf = cv_predict(X, y, g, k=k)
        res.update(status="OK", H4=delta_auroc(y, pb, pf, g, 2000))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
