"""Q-function ensemble (Diffusion-QL critic architecture, generalised to N heads)."""
from __future__ import annotations

import torch
import torch.nn as nn


def _q_mlp(in_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.Mish(),
        nn.Linear(hidden, hidden), nn.Mish(),
        nn.Linear(hidden, hidden), nn.Mish(),
        nn.Linear(hidden, 1),
    )


class QEnsemble(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, n: int = 2, hidden: int = 256):
        super().__init__()
        self.n = n
        self.qs = nn.ModuleList([_q_mlp(state_dim + action_dim, hidden) for _ in range(n)])

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Returns ``(n, B)``."""
        sa = torch.cat([state, action], dim=-1)
        return torch.stack([q(sa).squeeze(-1) for q in self.qs], dim=0)

    def q_min(self, state, action):
        return self(state, action).min(0).values
