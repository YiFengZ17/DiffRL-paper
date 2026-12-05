"""Diffusion policy (Diffusion-QL style, arXiv 2208.06193) with explicit noise control.

Conventions
-----------
* K denoising steps, 0-indexed step ``i`` in ``{K-1, ..., 0}``; the paper-facing
  "noise level" is ``k = i + 1`` (k = K is the noisiest).
* A *noise stream* is a tensor ``noise`` of shape ``(K + 1, B, A)``:
  ``noise[0]`` is the initial latent ``a_K``; ``noise[j]`` for ``j >= 1`` is the
  Gaussian used by the j-th reverse step (step ``i = K - j``). ``noise[K]``
  belongs to the final step ``i = 0``, which adds no noise, so it is unused.
  Passing the same stream to two models gives common random numbers (CRN).
* ``drift_hook(i, x, state, mean) -> mean`` lets callers rewrite the reverse
  mean at step ``i`` (used by the level-selective intervention in
  :mod:`dpad.intervention`).
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

DriftHook = Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def vp_beta_schedule(K: int) -> torch.Tensor:
    """Variance-preserving discrete schedule used by Diffusion-QL."""
    t = torch.arange(1, K + 1, dtype=torch.float64)
    b_max, b_min = 10.0, 0.1
    alpha = torch.exp(-b_min / K - 0.5 * (b_max - b_min) * (2 * t - 1) / K**2)
    return (1.0 - alpha).float()


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        emb = t.float()[:, None] * freqs[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class NoiseMLP(nn.Module):
    """epsilon_theta(x, t, s): the Diffusion-QL MLP (3 x 256, Mish)."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 256, t_dim: int = 16):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(t_dim), nn.Linear(t_dim, t_dim * 2), nn.Mish(), nn.Linear(t_dim * 2, t_dim)
        )
        self.mid = nn.Sequential(
            nn.Linear(state_dim + action_dim + t_dim, hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.Mish(),
            nn.Linear(hidden, hidden), nn.Mish(),
        )
        self.out = nn.Linear(hidden, action_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self.out(self.mid(torch.cat([x, self.time_mlp(t), state], dim=-1)))


class DiffusionPolicy(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, max_action: float, K: int = 5, hidden: int = 256):
        super().__init__()
        self.state_dim, self.action_dim, self.max_action, self.K = state_dim, action_dim, float(max_action), K
        self.model = NoiseMLP(state_dim, action_dim, hidden)

        betas = vp_beta_schedule(K)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, 0)
        ac_prev = torch.cat([torch.ones(1), ac[:-1]])
        post_var = betas * (1.0 - ac_prev) / (1.0 - ac)
        buffers = dict(
            betas=betas,
            alphas_cumprod=ac,
            sqrt_ac=ac.sqrt(),
            sqrt_one_minus_ac=(1.0 - ac).sqrt(),
            sqrt_recip_ac=(1.0 / ac).sqrt(),
            sqrt_recipm1_ac=(1.0 / ac - 1.0).sqrt(),
            post_coef1=betas * ac_prev.sqrt() / (1.0 - ac),
            post_coef2=(1.0 - ac_prev) * alphas.sqrt() / (1.0 - ac),
            post_std=torch.exp(0.5 * torch.log(post_var.clamp(min=1e-20))),
        )
        for name, val in buffers.items():
            self.register_buffer(name, val)

    # ------------------------------------------------------------------ core
    def _tvec(self, i: int, B: int, device) -> torch.Tensor:
        return torch.full((B,), i, device=device, dtype=torch.long)

    def eps(self, x: torch.Tensor, i: int, state: torch.Tensor) -> torch.Tensor:
        return self.model(x, self._tvec(i, x.shape[0], x.device), state)

    def predict_x0(self, x: torch.Tensor, i: int, eps: torch.Tensor) -> torch.Tensor:
        """Tweedie / DDPM clean-action estimate, clipped to the action box."""
        x0 = self.sqrt_recip_ac[i] * x - self.sqrt_recipm1_ac[i] * eps
        return x0.clamp(-self.max_action, self.max_action)

    def p_mean(self, x: torch.Tensor, i: int, state: torch.Tensor):
        """Reverse-step mean. Returns ``(mean, x0_hat, eps)``."""
        e = self.eps(x, i, state)
        x0 = self.predict_x0(x, i, e)
        mean = self.post_coef1[i] * x0 + self.post_coef2[i] * x
        return mean, x0, e

    def make_noise(self, B: int, generator: Optional[torch.Generator] = None, device=None) -> torch.Tensor:
        device = device or self.betas.device
        return torch.randn(self.K + 1, B, self.action_dim, generator=generator, device=device)

    def sample(
        self,
        state: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        drift_hook: Optional[DriftHook] = None,
        return_chain: bool = False,
    ):
        """Run the reverse chain. Differentiable w.r.t. parameters (Diffusion-QL actor loss)."""
        B = state.shape[0]
        if noise is None:
            noise = self.make_noise(B, generator, state.device)
        assert noise.shape == (self.K + 1, B, self.action_dim), noise.shape
        x = noise[0]
        chain = [x]
        for j, i in enumerate(reversed(range(self.K)), start=1):
            mean, _, _ = self.p_mean(x, i, state)
            if drift_hook is not None:
                mean = drift_hook(i, x, state, mean)
            x = mean + (self.post_std[i] * noise[j] if i > 0 else 0.0)
            chain.append(x)
        a = x.clamp(-self.max_action, self.max_action)
        return (a, chain) if return_chain else a

    forward = sample

    # ---------------------------------------------------------------- losses
    def q_sample(self, x0: torch.Tensor, i: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return self.sqrt_ac[i][:, None] * x0 + self.sqrt_one_minus_ac[i][:, None] * eps

    def bc_loss(self, action: torch.Tensor, state: torch.Tensor, generator: Optional[torch.Generator] = None):
        B = action.shape[0]
        i = torch.randint(0, self.K, (B,), device=action.device, generator=generator)
        eps = torch.randn(action.shape, device=action.device, generator=generator)
        x = self.q_sample(action, i, eps)
        return F.mse_loss(self.model(x, i, state), eps)

    def dac_like_loss(self, action, state, critic, eta: float, generator=None):
        """Noise regression toward a soft-Q-guided target.

        Target ``eps - sqrt(1 - abar_i) * grad_x Q(s, x_i) / eta``, i.e. the score of
        ``mu(a|s) exp(Q/eta)`` with Q evaluated at the noisy action. This is our
        reading of DAC (arXiv 2405.20555); it MUST be checked against the paper
        before it is used for hypothesis H5.
        """
        B = action.shape[0]
        i = torch.randint(0, self.K, (B,), device=action.device, generator=generator)
        eps = torch.randn(action.shape, device=action.device, generator=generator)
        x = self.q_sample(action, i, eps)
        xg = x.detach().requires_grad_(True)
        q = critic(state, xg).mean(0).sum()
        g = torch.autograd.grad(q, xg)[0].detach()
        target = eps - self.sqrt_one_minus_ac[i][:, None] * g / eta
        return F.mse_loss(self.model(x, i, state), target)
