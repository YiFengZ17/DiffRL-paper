"""Statistics for the pre-registered analyses (numpy + torch only).

* :func:`auroc` — Mann-Whitney AUROC with tie handling.
* :func:`group_kfold` — folds that never split an evaluation episode.
* :func:`cv_predict` — out-of-fold probabilities from L2 logistic regression,
  with the L2 strength chosen by inner grouped CV.
* :func:`delta_auroc` — H1: AUROC(base + phi) - AUROC(base), group bootstrap CI.
* :func:`level_importance` — H2: drop-one-level importance + level-permutation null.
* :func:`iqm`, :func:`stratified_bootstrap_ci`, :func:`holm`.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


# ------------------------------------------------------------------ AUROC
def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auroc(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _rankdata(np.asarray(score, float))
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ------------------------------------------------------------------ folds
def group_kfold(groups: np.ndarray, k: int = 5, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    buckets = np.array_split(perm, min(k, len(uniq)))
    folds = []
    for b in buckets:
        test = np.isin(groups, b)
        folds.append((np.nonzero(~test)[0], np.nonzero(test)[0]))
    return folds


# ------------------------------------------------------------------ logistic
def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, max_iter: int = 200):
    """L2 logistic regression on standardised features; returns a predict-proba fn."""
    X = np.asarray(X, float)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float64)
    yt = torch.tensor(np.asarray(y, float), dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
    n = len(yt)

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt) + 0.5 * l2 * (w @ w) / n
        loss.backward()
        return loss

    opt.step(closure)
    w_, b_ = w.detach().numpy(), float(b.detach())

    def predict(Xn):
        z = ((np.asarray(Xn, float) - mu) / sd) @ w_ + b_
        return 1.0 / (1.0 + np.exp(-z))

    return predict


def cv_predict(X, y, groups, k: int = 5, l2_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0), seed: int = 0,
               inner_k: int = 3) -> np.ndarray:
    """Out-of-fold probabilities; L2 picked per outer fold by inner grouped-CV AUROC."""
    X, y, groups = np.asarray(X, float), np.asarray(y), np.asarray(groups)
    oof = np.full(len(y), np.nan)
    for tr, te in group_kfold(groups, k, seed):
        best_l2, best = l2_grid[0], -np.inf
        if len(l2_grid) > 1:
            for l2 in l2_grid:
                scores = []
                for itr, ite in group_kfold(groups[tr], inner_k, seed + 1):
                    p = fit_logistic(X[tr][itr], y[tr][itr], l2)(X[tr][ite])
                    scores.append(auroc(y[tr][ite], p))
                s = np.nanmean(scores)
                if s > best:
                    best, best_l2 = s, l2
        oof[te] = fit_logistic(X[tr], y[tr], best_l2)(X[te])
    return oof


# ------------------------------------------------------------------ H1
def group_bootstrap(groups: np.ndarray, n_boot: int, seed: int = 0):
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = [np.nonzero(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([idx_by_g[g] for g in pick])


def delta_auroc(y, p_base, p_full, groups, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Dict[str, float]:
    """Paired group-bootstrap CI for AUROC(p_full) - AUROC(p_base) on the same samples."""
    y, p_base, p_full = map(np.asarray, (y, p_base, p_full))
    point = auroc(y, p_full) - auroc(y, p_base)
    boots = []
    for idx in group_bootstrap(groups, n_boot, seed):
        boots.append(auroc(y[idx], p_full[idx]) - auroc(y[idx], p_base[idx]))
    boots = np.asarray(boots)
    boots = boots[~np.isnan(boots)]
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    p_one_sided = float((boots <= 0).mean())
    return dict(delta=float(point), ci_lo=float(lo), ci_hi=float(hi), p_le_0=p_one_sided,
                auroc_base=auroc(y, p_base), auroc_full=auroc(y, p_full), n_boot=len(boots))


# ------------------------------------------------------------------ H2
def level_columns(K: int, level: int, n_blocks: int = 3) -> List[int]:
    """Columns of phi belonging to level ``level`` (1-based) in the [A|logR|C] layout."""
    return [b * K + (level - 1) for b in range(n_blocks)]


def level_importance(X_base, phi, y, groups, K: int, n_perm: int = 200, seed: int = 0, **cv_kw):
    """Drop-one-level importance and a permutation null over level labels.

    importance[k-1] = AUROC(full) - AUROC(full without level k's columns).
    The null statistic is the summed importance of the top ceil(K/3) levels
    after randomly permuting level identities of rows (destroying any
    localisation); returns the observed statistic and its null percentile.
    """
    X_full = np.concatenate([X_base, phi], 1)
    nb = X_base.shape[1]
    a_full = auroc(y, cv_predict(X_full, y, groups, seed=seed, **cv_kw))
    imp = []
    for lv in range(1, K + 1):
        drop = [nb + c for c in level_columns(K, lv)]
        keep = [c for c in range(X_full.shape[1]) if c not in drop]
        imp.append(a_full - auroc(y, cv_predict(X_full[:, keep], y, groups, seed=seed, **cv_kw)))
    imp = np.asarray(imp)
    top = int(np.ceil(K / 3))
    stat = float(np.sort(imp)[::-1][:top].sum())
    # Null: per-row random level permutation (same permutation for all blocks of a row).
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(n_perm):
        phi_p = phi.copy()
        for r in range(phi.shape[0]):
            perm = rng.permutation(K)
            for b in range(phi.shape[1] // K):
                phi_p[r, b * K:(b + 1) * K] = phi[r, b * K:(b + 1) * K][perm]
        Xp = np.concatenate([X_base, phi_p], 1)
        ap = auroc(y, cv_predict(Xp, y, groups, seed=seed, **cv_kw))
        ip = []
        for lv in range(1, K + 1):
            drop = [nb + c for c in level_columns(K, lv)]
            keep = [c for c in range(Xp.shape[1]) if c not in drop]
            ip.append(ap - auroc(y, cv_predict(Xp[:, keep], y, groups, seed=seed, **cv_kw)))
        null.append(float(np.sort(ip)[::-1][:top].sum()))
    null = np.asarray(null)
    return dict(importance=imp.tolist(), stat=stat, null_q95=float(np.quantile(null, 0.95)),
                percentile=float((null < stat).mean()))


# ------------------------------------------------------------------ returns
def iqm(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean())


def stratified_bootstrap_ci(scores: np.ndarray, stat=iqm, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """``scores``: (n_runs, n_tasks). Resample runs independently within each task."""
    scores = np.asarray(scores, float)
    rng = np.random.default_rng(seed)
    n, m = scores.shape
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, (n, m))
        boots.append(stat(np.take_along_axis(scores, idx, 0)))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(point=float(stat(scores)), ci_lo=float(lo), ci_hi=float(hi))


def holm(pvals: Dict[str, float], alpha: float = 0.05) -> Dict[str, bool]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, stop = len(items), {}, False
    for r, (k, p) in enumerate(items):
        ok = (not stop) and p <= alpha / (m - r)
        stop = stop or not ok
        out[k] = ok
    return out
