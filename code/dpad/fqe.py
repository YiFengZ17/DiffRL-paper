"""Fitted Q Evaluation (FQE) of a fixed diffusion policy with an independent critic.

Purpose (plan section 10, critic-sharing confound): recompute the DPAD profile
with critic gradients from a network that was *not* used by the agent, while
the over-estimation label still refers to the agent's own critic. If the
incremental predictive value survives, it is not an artefact of sharing one
network between the features and the label.
"""
from __future__ import annotations

import copy

import torch

from .critic import QEnsemble
from .diffusion import DiffusionPolicy


class FQE:
    def __init__(self, policy: DiffusionPolicy, state_dim: int, action_dim: int, n: int = 2, hidden: int = 256,
                 lr: float = 3e-4, gamma: float = 0.99, tau: float = 0.005, device="cpu", seed: int = 0):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.policy = policy.requires_grad_(False)
        self.critic = QEnsemble(state_dim, action_dim, n, hidden).to(self.device)
        self.target = copy.deepcopy(self.critic).requires_grad_(False)
        self.opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.gamma, self.tau, self.step = gamma, tau, 0

    def update(self, batch) -> dict:
        s, a, r, s2, not_done = batch
        with torch.no_grad():
            a2 = self.policy.sample(s2, generator=self.gen)
            # Policy evaluation: mean over heads (no min), so the estimate is not pessimistic by construction.
            target = r + not_done * self.gamma * self.target(s2, a2).mean(0)
        loss = ((self.critic(s, a) - target[None]) ** 2).mean(1).sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            for tp, p in zip(self.target.parameters(), self.critic.parameters()):
                tp.mul_(1 - self.tau).add_(p, alpha=self.tau)
        self.step += 1
        return dict(fqe_loss=loss.item())

    def state_dict(self):
        return dict(step=self.step, critic=self.critic.state_dict(), target=self.target.state_dict())

    def load_state_dict(self, sd):
        self.step = sd["step"]
        self.critic.load_state_dict(sd["critic"])
        self.target.load_state_dict(sd["target"])
