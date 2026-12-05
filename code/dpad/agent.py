"""Diffusion-QL agent and a pure behaviour-cloning diffusion model.

Re-implementation of the Diffusion-QL update rule (Wang et al., arXiv 2208.06193)
for this project. Update order, losses, EMA warm-up, critic learning rate and
evaluation sampling were checked line by line against the official code
(github.com/Zhendong-Wang/Diffusion-Policies-for-Offline-RL@master,
``agents/ql_diffusion.py``) on 2026-12-05; see ``findings.md``.

``loss="dac_like"`` swaps the actor objective for :meth:`DiffusionPolicy.dac_like_loss`
(second guidance mechanism, hypothesis H5).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from .critic import QEnsemble
from .diffusion import DiffusionPolicy


@dataclass
class AgentConfig:
    K: int = 5
    hidden: int = 256
    n_critics: int = 2
    lr: float = 3e-4              # actor lr (official: per-dataset 'lr')
    critic_lr: float = 3e-4       # official code hard-codes 3e-4 for the critic
    gamma: float = 0.99
    tau: float = 0.005
    eta: float = 1.0              # Q-loss weight (Diffusion-QL eta) or DAC temperature
    grad_norm: float = 1.0        # <= 0 disables clipping
    ema_decay: float = 0.995
    ema_every: int = 5
    ema_start: int = 1000
    ema_warmup: str = "freeze"    # before ema_start: "freeze" (EMA stays at init; VERIFIED official
                                  # behaviour, step_ema() returns early) or "copy" (track actor)
    max_q_backup: bool = False
    lr_decay_steps: int = 0       # cosine decay horizon; 0 disables
    loss: str = "dql"             # "dql" | "dac_like"

    def to_dict(self):
        return asdict(self)


def _soft_update(target: nn.Module, src: nn.Module, tau: float):
    with torch.no_grad():
        for tp, p in zip(target.parameters(), src.parameters()):
            tp.mul_(1 - tau).add_(p, alpha=tau)


def _clip(params, max_norm: float):
    if max_norm > 0:
        return float(nn.utils.clip_grad_norm_(params, max_norm))
    return float("nan")


class DiffusionQL:
    def __init__(self, state_dim: int, action_dim: int, max_action: float, cfg: AgentConfig, device="cpu", seed: int = 0):
        self.cfg, self.device = cfg, torch.device(device)
        torch.manual_seed(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.actor = DiffusionPolicy(state_dim, action_dim, max_action, cfg.K, cfg.hidden).to(self.device)
        self.actor_ema = copy.deepcopy(self.actor).requires_grad_(False)
        self.critic = QEnsemble(state_dim, action_dim, cfg.n_critics, cfg.hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.scheds = []
        if cfg.lr_decay_steps > 0:
            for opt in (self.actor_opt, self.critic_opt):
                self.scheds.append(torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.lr_decay_steps, eta_min=0.0))
        self.step = 0

    # ------------------------------------------------------------- updates
    def _critic_target(self, r, s2, not_done):
        with torch.no_grad():
            if self.cfg.max_q_backup:
                B, R = s2.shape[0], 10
                s2r = s2.repeat_interleave(R, 0)
                a2 = self.actor_ema.sample(s2r, generator=self.gen)
                tq = self.critic_target(s2r, a2).view(self.cfg.n_critics, B, R).max(-1).values.min(0).values
            else:
                a2 = self.actor_ema.sample(s2, generator=self.gen)
                tq = self.critic_target.q_min(s2, a2)
            return r + not_done * self.cfg.gamma * tq

    def update(self, batch) -> dict:
        s, a, r, s2, not_done = batch
        cfg = self.cfg

        # critic
        target = self._critic_target(r, s2, not_done)
        q = self.critic(s, a)
        critic_loss = ((q - target[None]) ** 2).mean(1).sum()
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        c_gn = _clip(self.critic.parameters(), cfg.grad_norm)
        self.critic_opt.step()

        # actor
        if cfg.loss == "dql":
            bc = self.actor.bc_loss(a, s, self.gen)
            new_a = self.actor.sample(s, generator=self.gen)
            qn = self.critic(s, new_a)
            j = int(torch.randint(0, cfg.n_critics, (1,), generator=self.gen, device=self.device))
            other = torch.cat([qn[:j], qn[j + 1:]]) if cfg.n_critics > 1 else qn
            q_loss = -qn[j].mean() / other.abs().mean().detach().clamp(min=1e-6)
            actor_loss = bc + cfg.eta * q_loss
        elif cfg.loss == "dac_like":
            bc = q_loss = torch.tensor(float("nan"))
            actor_loss = self.actor.dac_like_loss(a, s, self.critic, cfg.eta, self.gen)
        else:
            raise ValueError(cfg.loss)
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        a_gn = _clip(self.actor.parameters(), cfg.grad_norm)
        self.actor_opt.step()
        self.critic_opt.zero_grad(set_to_none=True)  # actor loss back-propagated into critic

        # targets
        # Order as in the official Diffusion_QL.train(): EMA check on the pre-increment
        # step counter, then critic target update, then step += 1.
        if self.step % cfg.ema_every == 0:
            if self.step < cfg.ema_start:
                if cfg.ema_warmup == "copy":
                    self.actor_ema.load_state_dict(self.actor.state_dict())
            else:
                _soft_update(self.actor_ema, self.actor, 1 - cfg.ema_decay)
        _soft_update(self.critic_target, self.critic, cfg.tau)
        self.step += 1
        for sch in self.scheds:
            sch.step()
        return dict(
            critic_loss=critic_loss.item(), actor_loss=actor_loss.item(), bc_loss=float(bc.detach()),
            q_loss=float(q_loss.detach()), q_mean=q.mean().item(), critic_gn=c_gn, actor_gn=a_gn,
        )

    # ------------------------------------------------------------ acting
    @torch.no_grad()
    def act(self, state: torch.Tensor, noise: torch.Tensor, num_candidates: int = 1, drift_hook=None,
            select: str = "softmax", policy: str = "ema"):
        """Evaluation action.

        ``num_candidates == 1`` (primary protocol): a single policy sample.
        ``num_candidates > 1``: candidate resampling with ``critic_target.q_min``.
        ``select="softmax"`` reproduces the official ``sample_action`` (multinomial
        over softmax(Q), 50 candidates); the categorical draw uses Gumbel-max with
        uniforms derived from ``noise[K]``, which the reverse chain never uses, so
        paired evaluation stays exact. ``select="argmax"`` is deterministic.

        ``policy``: the official ``sample_action`` uses the *online* actor
        (``self.actor``), not the EMA model; ``"ema"`` is our primary choice and
        ``"online"`` reproduces the official evaluation.
        """
        net = self.actor_ema if policy == "ema" else self.actor
        if num_candidates == 1:
            return net.sample(state, noise=noise, drift_hook=drift_hook)
        B = state.shape[0]
        sr = state.repeat_interleave(num_candidates, 0)
        cand = net.sample(sr, noise=noise, drift_hook=drift_hook)
        qv = self.critic_target.q_min(sr, cand).view(B, num_candidates)
        if select == "softmax":
            u = torch.special.ndtr(noise[-1][:, 0]).clamp(1e-12, 1 - 1e-12).view(B, num_candidates)
            idx = (qv - torch.log(-torch.log(u))).argmax(1)
        elif select == "argmax":
            idx = qv.argmax(1)
        else:
            raise ValueError(select)
        return cand.view(B, num_candidates, -1)[torch.arange(B), idx]

    def state_dict(self):
        return dict(
            cfg=self.cfg.to_dict(), step=self.step, actor=self.actor.state_dict(),
            actor_ema=self.actor_ema.state_dict(), critic=self.critic.state_dict(),
            critic_target=self.critic_target.state_dict(),
        )

    def load_state_dict(self, sd):
        self.step = sd["step"]
        for k in ("actor", "actor_ema", "critic", "critic_target"):
            getattr(self, k).load_state_dict(sd[k])


class BehaviorModel:
    """Frozen-after-training BC diffusion model (same architecture as the actor)."""

    def __init__(self, state_dim, action_dim, max_action, K=5, hidden=256, lr=3e-4, device="cpu", seed=0):
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)
        self.model = DiffusionPolicy(state_dim, action_dim, max_action, K, hidden).to(self.device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.step = 0

    def update(self, batch) -> dict:
        s, a = batch[0], batch[1]
        loss = self.model.bc_loss(a, s, self.gen)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.step += 1
        return dict(bc_loss=loss.item())

    def state_dict(self):
        return dict(step=self.step, model=self.model.state_dict())

    def load_state_dict(self, sd):
        self.step = sd["step"]
        self.model.load_state_dict(sd["model"])
