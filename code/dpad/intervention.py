"""Level-selective test-time intervention (hypothesis H3).

At flagged levels the reverse mean becomes ``mu_beta + lam * (mu_pi - mu_beta)``,
i.e. the guidance-attributable drift ``d_k`` is shrunk by ``lam``; all other
levels are untouched. ``lam = 1`` is the identity, ``lam = 0`` replaces the step
by the behaviour model's step on the same latent.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np

from .diffusion import DiffusionPolicy


def level_shrink_hook(behavior: DiffusionPolicy, flagged_levels: Iterable[int], lam: float):
    flagged = {int(k) for k in flagged_levels}
    if any(k < 1 or k > behavior.K for k in flagged):
        raise ValueError(f"levels must be in 1..{behavior.K}: {sorted(flagged)}")

    def hook(i, x, state, mean):
        if (i + 1) not in flagged or lam == 1.0:
            return mean
        mu_b, _, _ = behavior.p_mean(x, i, state)
        return mu_b + lam * (mean - mu_b)

    return hook


def select_flagged_levels(level_importance: Sequence[float], n: int) -> List[int]:
    """Top-n levels by importance (importance[k-1] for level k); ties -> lower level."""
    imp = np.asarray(level_importance, dtype=float)
    order = sorted(range(len(imp)), key=lambda j: (-imp[j], j))
    return sorted(j + 1 for j in order[:n])


def random_levels(K: int, n: int, rng: np.random.Generator, exclude: Sequence[int] = ()) -> List[int]:
    """Equal-size random control set. ``exclude`` is avoided when enough levels remain."""
    pool = [k for k in range(1, K + 1) if k not in set(exclude)]
    if len(pool) < n:
        pool = list(range(1, K + 1))
    return sorted(rng.choice(pool, size=n, replace=False).tolist())


def intervention_arms(K: int, flagged: Sequence[int], lams=(0.5, 0.0), seed: int = 0):
    """The pre-registered H3 arms: none / targeted / random |F| / all, for each lam."""
    rng = np.random.default_rng(seed)
    rand = random_levels(K, len(flagged), rng, exclude=flagged)
    arms = {"none": ([], 1.0)}
    for lam in lams:
        arms[f"targeted_l{lam}"] = (list(flagged), lam)
        arms[f"random_l{lam}"] = (rand, lam)
        arms[f"all_l{lam}"] = (list(range(1, K + 1)), lam)
    return arms
