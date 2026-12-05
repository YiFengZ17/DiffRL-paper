"""Paired-noise evaluation protocol (C10) and over-estimation labels.

Every source of evaluation randomness is a deterministic function of
``(protocol_seed, episode_id, step)``:

* environment reset seed  -> ``reset_seed(protocol_seed, episode_id)``
* denoising noise stream  -> ``step_noise(protocol_seed, episode_id, step, ...)``

Two arms evaluated with the same ``protocol_seed`` therefore share common
random numbers. Pairing is only *useful* when the outcomes are positively
correlated (arXiv 2512.24145) and can hurt otherwise (arXiv 2605.04732), so
:func:`paired_contrast` always reports the correlation and both estimators.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

_M = (1 << 63) - 1


def _mix(*xs: int) -> int:
    h = 1469598103934665603
    for x in xs:
        h = ((h ^ (int(x) & _M)) * 1099511628211) & _M
    return h


def reset_seed(protocol_seed: int, episode_id: int) -> int:
    return _mix(protocol_seed, episode_id, 0xE5) % (2**31 - 1)


def step_noise(protocol_seed: int, episode_id: int, step: int, K: int, batch: int, action_dim: int,
               device="cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(_mix(protocol_seed, episode_id, step, 0xD1))
    return torch.randn(K + 1, batch, action_dim, generator=g).to(device)


@dataclass
class Episode:
    episode_id: int
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    terminated: bool
    truncated: bool
    q_hat: Optional[np.ndarray] = None
    extra: Dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def ret(self) -> float:
        return float(self.rewards.sum())


ActFn = Callable[[np.ndarray, torch.Tensor], np.ndarray]


def run_episode(env, act_fn: ActFn, protocol_seed: int, episode_id: int, K: int, action_dim: int,
                max_steps: int = 1000, noise_batch: int = 1, q_fn=None, device="cpu") -> Episode:
    obs, _ = env.reset(seed=reset_seed(protocol_seed, episode_id))
    S, A, R, Q = [], [], [], []
    terminated = truncated = False
    for t in range(max_steps):
        noise = step_noise(protocol_seed, episode_id, t, K, noise_batch, action_dim, device)
        a = np.asarray(act_fn(obs, noise), dtype=np.float32).reshape(-1)
        if q_fn is not None:
            Q.append(float(q_fn(obs, a)))
        S.append(np.asarray(obs, dtype=np.float32))
        A.append(a)
        obs, r, terminated, truncated, _ = env.step(a)
        R.append(float(r))
        if terminated or truncated:
            break
    if not (terminated or truncated):
        truncated = True
    return Episode(episode_id, np.stack(S), np.stack(A), np.asarray(R, np.float64), bool(terminated),
                   bool(truncated), np.asarray(Q) if q_fn is not None else None)


def evaluate(env_fn, act_fn: ActFn, protocol_seed: int, n_episodes: int, **kw) -> List[Episode]:
    env = env_fn()
    try:
        return [run_episode(env, act_fn, protocol_seed, e, **kw) for e in range(n_episodes)]
    finally:
        if hasattr(env, "close"):
            env.close()


# ------------------------------------------------------------ labels
def discounted_return_to_go(rewards: np.ndarray, gamma: float) -> np.ndarray:
    g = np.zeros(len(rewards), dtype=np.float64)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        g[t] = acc
    return g


def overestimation_records(ep: Episode, gamma: float = 0.99, tail: int = 300, reward_scale: float = 1.0,
                           reward_shift: float = 0.0) -> Dict[str, np.ndarray]:
    """Per-step ``e_j = Q_hat(s_j, a_j) - G_j`` on steps whose truncated tail is bounded.

    Terminated episodes: all steps kept (G_j exact). Truncated episodes: only
    ``j <= T - tail`` kept, so the ignored tail is at most ``gamma**tail`` of the value scale.
    Rewards are transformed exactly as in the critic's training buffer.
    """
    if ep.q_hat is None:
        raise ValueError("episode was run without q_fn")
    G = discounted_return_to_go(ep.rewards * reward_scale + reward_shift, gamma)
    T = len(ep.rewards)
    keep = np.ones(T, bool) if ep.terminated else (np.arange(T) <= T - tail)
    e = ep.q_hat - G
    return dict(step=np.nonzero(keep)[0], e=e[keep], e_rel=(e / (np.abs(G) + 1.0))[keep], G=G[keep],
                episode_id=np.full(int(keep.sum()), ep.episode_id))


def top_fraction_label(values: np.ndarray, frac: float = 0.2, threshold: Optional[float] = None):
    """Binary label ``values >= threshold``; threshold = (1 - frac) quantile if not given.

    Fix ``threshold`` on the calibration fold and pass it explicitly elsewhere.
    """
    if threshold is None:
        threshold = float(np.quantile(values, 1 - frac))
    return (values >= threshold).astype(np.int64), threshold


# ------------------------------------------------------------ pairing
def paired_contrast(x_a: np.ndarray, x_b: np.ndarray) -> Dict[str, float]:
    """Contrast ``mean(x_a - x_b)`` under the paired vs independent estimators.

    ``x_a[i]`` and ``x_b[i]`` must share common random numbers (same episode id).
    ``var_ratio = var_paired / var_independent``; < 1 means pairing helped.
    """
    x_a, x_b = np.asarray(x_a, float), np.asarray(x_b, float)
    n = len(x_a)
    assert n == len(x_b) and n >= 2
    d = x_a - x_b
    var_p = d.var(ddof=1) / n
    var_i = (x_a.var(ddof=1) + x_b.var(ddof=1)) / n
    sa, sb = x_a.std(ddof=1), x_b.std(ddof=1)
    rho = float(np.corrcoef(x_a, x_b)[0, 1]) if sa > 0 and sb > 0 else float("nan")
    return dict(mean_diff=float(d.mean()), se_paired=float(np.sqrt(var_p)), se_independent=float(np.sqrt(var_i)),
                var_ratio=float(var_p / var_i) if var_i > 0 else float("nan"), rho=rho, n=n,
                recommended="paired" if (rho == rho and rho > 0.05) else "independent")


# ------------------------------------------------------------ storage
def pack_episodes(eps: List[Episode]) -> Dict[str, np.ndarray]:
    """Flatten episodes into arrays (the raw per-step evaluation record format)."""
    return dict(
        episode_id=np.concatenate([np.full(len(e.rewards), e.episode_id) for e in eps]),
        step=np.concatenate([np.arange(len(e.rewards)) for e in eps]),
        states=np.concatenate([e.states for e in eps]),
        actions=np.concatenate([e.actions for e in eps]),
        rewards=np.concatenate([e.rewards for e in eps]),
        q_hat=np.concatenate([e.q_hat if e.q_hat is not None else np.full(len(e.rewards), np.nan) for e in eps]),
        ep_ids=np.array([e.episode_id for e in eps]),
        ep_terminated=np.array([e.terminated for e in eps]),
        ep_truncated=np.array([e.truncated for e in eps]),
    )


def unpack_episodes(d) -> List[Episode]:
    out = []
    for j, eid in enumerate(d["ep_ids"]):
        m = d["episode_id"] == eid
        q = d["q_hat"][m]
        out.append(Episode(int(eid), d["states"][m], d["actions"][m], d["rewards"][m], bool(d["ep_terminated"][j]),
                           bool(d["ep_truncated"][j]), None if np.isnan(q).all() else q))
    return out
