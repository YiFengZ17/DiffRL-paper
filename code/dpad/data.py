"""Offline datasets (D4RL MuJoCo via Minari) and a GPU replay buffer.

Minari is imported lazily so unit tests do not need it. Dataset ids follow
Minari's D4RL mirror, e.g. ``mujoco/hopper/medium-replay-v0``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

# D4RL reference returns (random, expert) for normalised scores. Used only if
# the Minari dataset does not ship ``ref_min_score``/``ref_max_score``.
D4RL_REF = {
    "hopper": (-20.272305, 3234.3),
    "halfcheetah": (-280.178953, 12135.0),
    "walker2d": (1.629008, 4592.3),
}

PILOT_DATASETS = ["mujoco/hopper/medium-replay-v0", "mujoco/walker2d/medium-replay-v0"]
MAIN_DATASETS = [f"mujoco/{e}/{q}-v0" for e in ("hopper", "walker2d", "halfcheetah") for q in ("medium", "medium-replay")]


@dataclass
class OfflineData:
    name: str
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminals: np.ndarray
    ref_min: Optional[float] = None
    ref_max: Optional[float] = None

    @property
    def state_dim(self):
        return self.observations.shape[1]

    @property
    def action_dim(self):
        return self.actions.shape[1]

    def normalized_score(self, ret: float) -> float:
        if self.ref_min is None:
            return float("nan")
        return 100.0 * (ret - self.ref_min) / (self.ref_max - self.ref_min)


def load_minari(name: str, download: bool = True) -> OfflineData:
    import minari  # lazy

    ds = minari.load_dataset(name, download=download)
    O, A, R, O2, D = [], [], [], [], []
    for ep in ds.iterate_episodes():
        obs = np.asarray(ep.observations, np.float32)
        O.append(obs[:-1]); O2.append(obs[1:])
        A.append(np.asarray(ep.actions, np.float32))
        R.append(np.asarray(ep.rewards, np.float32))
        # Only true terminations stop bootstrapping; time-limit truncations do not.
        D.append(np.asarray(ep.terminations, np.float32))
    ref_min = getattr(ds.spec, "ref_min_score", None) if hasattr(ds, "spec") else None
    ref_max = getattr(ds.spec, "ref_max_score", None) if hasattr(ds, "spec") else None
    if ref_min is None:
        env_key = name.split("/")[1]
        ref_min, ref_max = D4RL_REF.get(env_key, (None, None))
    return OfflineData(name, np.concatenate(O), np.concatenate(A), np.concatenate(R), np.concatenate(O2),
                       np.concatenate(D), ref_min, ref_max)


def make_env_fn(name: str):
    """Evaluation-environment factory recovered from the Minari dataset."""
    def env_fn():
        import minari
        return minari.load_dataset(name, download=False).recover_environment(eval_env=True)
    return env_fn


class ReplayBuffer:
    def __init__(self, data: OfflineData, device="cpu", reward_scale: float = 1.0, reward_shift: float = 0.0):
        t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
        self.s, self.a = t(data.observations), t(data.actions)
        self.r = t(data.rewards * reward_scale + reward_shift)
        self.s2, self.not_done = t(data.next_observations), t(1.0 - data.terminals)
        self.n, self.device = len(self.s), device

    def sample(self, batch_size: int, generator: Optional[torch.Generator] = None):
        idx = torch.randint(0, self.n, (batch_size,), device=self.device, generator=generator)
        return self.s[idx], self.a[idx], self.r[idx], self.s2[idx], self.not_done[idx]

    def sa_stats(self) -> Dict[str, torch.Tensor]:
        sa = torch.cat([self.s, self.a], -1)
        return dict(mean=sa.mean(0), std=sa.std(0) + 1e-6)
