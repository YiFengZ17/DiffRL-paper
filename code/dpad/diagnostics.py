"""DPAD: per-noise-level alignment profile and baseline predictors.

Definitions follow ``refine-logs/EXPERIMENT_PLAN.md`` section 2. For each reverse
step ``i`` (level ``k = i + 1``) on the *policy's own* chain ``a_K -> ... -> a_0``:

    d_k = mu_pi(a_k) - mu_beta(a_k)    guidance-attributable drift
    b_k = mu_beta(a_k) - a_k           behaviour drift
    g_k = grad_a mean_i Q_i(s, a) at a = x0_hat_k   (grad_at="x0", primary in the DRAFT plan)
          or at a_k (grad_at="xk", ablation)
          or at the BEHAVIOUR model's Tweedie estimate (grad_at="x0_beta"): proposed
          revision after the synthetic study, where A_k(x0) was strongly negative for
          policies that had already reached the critic's maximum (sign ambiguity).
    A_k = cos(d_k, g_k);  R_k = |d_k| / (|b_k| + eps);  C_k = cos(mu_pi(a_k) - a_k, b_k)

Arrays returned have columns ordered by level ``k = 1..K`` (column ``k-1``).
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from .critic import QEnsemble
from .diffusion import DiffusionPolicy

EPS = 1e-6


def _cos(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(u, v, dim=-1, eps=1e-12)


def critic_grad(critic: QEnsemble, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    with torch.enable_grad():
        a = action.detach().requires_grad_(True)
        q = critic(state, a).mean(0).sum()
        return torch.autograd.grad(q, a)[0]


@torch.no_grad()
def dpad_profile_single(
    policy: DiffusionPolicy,
    behavior: DiffusionPolicy,
    critic: QEnsemble,
    state: torch.Tensor,
    noise: torch.Tensor,
    grad_at: str = "x0",
) -> Dict[str, torch.Tensor]:
    """Profile for one noise stream. Returns dict of ``(B, K)`` tensors plus ``a0``."""
    K, B = policy.K, state.shape[0]
    out = {n: torch.zeros(B, K, device=state.device) for n in ("A", "R", "C", "d_norm", "b_norm", "g_norm")}
    x = noise[0]
    for j, i in enumerate(reversed(range(K)), start=1):
        mu_p, x0_p, _ = policy.p_mean(x, i, state)
        mu_b, x0_b, _ = behavior.p_mean(x, i, state)
        d, b, u = mu_p - mu_b, mu_b - x, mu_p - x
        at = {"x0": x0_p, "xk": x, "x0_beta": x0_b}[grad_at]
        g = critic_grad(critic, state, at)
        out["A"][:, i] = _cos(d, g)
        out["C"][:, i] = _cos(u, b)
        out["d_norm"][:, i] = d.norm(dim=-1)
        out["b_norm"][:, i] = b.norm(dim=-1)
        out["g_norm"][:, i] = g.norm(dim=-1)
        out["R"][:, i] = out["d_norm"][:, i] / (out["b_norm"][:, i] + EPS)
        x = mu_p + (policy.post_std[i] * noise[j] if i > 0 else 0.0)
    out["a0"] = x.clamp(-policy.max_action, policy.max_action)
    return out


@torch.no_grad()
def dpad_features(
    policy: DiffusionPolicy,
    behavior: DiffusionPolicy,
    critic: QEnsemble,
    state: torch.Tensor,
    noises: torch.Tensor,
    grad_at: str = "x0",
) -> Dict[str, torch.Tensor]:
    """Average the profile over M noise streams ``noises`` of shape ``(M, K+1, B, A)``.

    Returns ``phi`` of shape ``(B, 3K)`` = [A_1..A_K, log R_1..log R_K, C_1..C_K]
    and the per-component means.
    """
    acc = None
    for m in range(noises.shape[0]):
        p = dpad_profile_single(policy, behavior, critic, state, noises[m], grad_at)
        p["logR"] = torch.log(p["R"] + EPS)
        if acc is None:
            acc = {k: v.clone() for k, v in p.items() if k != "a0"}
        else:
            for k in acc:
                acc[k] += p[k]
    acc = {k: v / noises.shape[0] for k, v in acc.items()}
    acc["phi"] = torch.cat([acc["A"], acc["logR"], acc["C"]], dim=1)
    return acc


# ----------------------------------------------------------------- baselines
@torch.no_grad()
def denoising_error(behavior: DiffusionPolicy, state, action, noises: torch.Tensor, levels=None) -> torch.Tensor:
    """B1: DOSER-style denoising reconstruction error of the behaviour model.

    Mean over the chosen steps ``levels`` (0-indexed; default all) and M fixed
    noises of ``|eps_beta(x_i, i, s) - eps|^2`` with ``x_i = q(x_i | a)``.
    DOSER (arXiv 2605.08202, ICLR 2026) uses a *single-step* denoising
    reconstruction error (per search-result summaries, 2026-12-05); pass e.g.
    ``levels=[0]`` for a single-step variant. The exact step and error form
    (noise vs action reconstruction) are still UNVERIFIED (arXiv blocked here).
    ``noises``: (M, B, A).
    """
    errs = []
    for m in range(noises.shape[0]):
        for i in (range(behavior.K) if levels is None else levels):
            iv = torch.full((state.shape[0],), i, device=state.device, dtype=torch.long)
            x = behavior.q_sample(action, iv, noises[m])
            errs.append(((behavior.eps(x, i, state) - noises[m]) ** 2).mean(-1))
    return torch.stack(errs, 0).mean(0)


@torch.no_grad()
def knn_distance(query_sa: torch.Tensor, data_sa: torch.Tensor, k: int = 5, chunk: int = 4096) -> torch.Tensor:
    """B4: mean distance to the k nearest dataset (s, a) pairs (inputs pre-normalised)."""
    outs = []
    for q in query_sa.split(chunk):
        best = None
        for d in data_sa.split(65536):
            dist = torch.cdist(q, d)
            cand = dist.topk(min(k, dist.shape[1]), largest=False).values
            best = cand if best is None else torch.cat([best, cand], 1).topk(k, largest=False).values
        outs.append(best.mean(1))
    return torch.cat(outs)


@torch.no_grad()
def baseline_features(
    behavior: DiffusionPolicy,
    critic: QEnsemble,
    state: torch.Tensor,
    action: torch.Tensor,
    eps_noises: torch.Tensor,
    data_sa: Optional[torch.Tensor] = None,
    sa_mean: Optional[torch.Tensor] = None,
    sa_std: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    q = critic(state, action)
    feats = dict(
        B1_denoise_err=denoising_error(behavior, state, action, eps_noises),
        B1_denoise_err_1step=denoising_error(behavior, state, action, eps_noises, levels=[0]),
        B2_q_std=q.std(0, unbiased=False),
        B3_q_abs=q.mean(0).abs(),
        B3_q_signed=q.mean(0),
        B3_a_norm=action.norm(dim=-1),
        # B5: critic local geometry WITHOUT any policy/behaviour alignment. The label
        # e = Q_hat - G shares Q_hat with phi's critic gradients, so H1 must show an
        # increment beyond these to be attributable to alignment itself.
        B5_grad_norm=critic_grad(critic, state, action).norm(dim=-1),
    )
    if data_sa is not None:
        sa = torch.cat([state, action], -1)
        if sa_mean is not None:
            sa = (sa - sa_mean) / sa_std
        feats["B4_knn"] = knn_distance(sa, data_sa)
    return feats
