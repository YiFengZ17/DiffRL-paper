"""Compute DPAD profiles, baseline predictors and over-estimation labels for one checkpoint.

Inputs: agent checkpoint, behaviour checkpoint, and the paired evaluation record
(``eval_XXXXXXX.npz``) written by ``train.py`` for that checkpoint.
Output: ``features_<step>.npz`` next to the evaluation record (or ``--out``).

NOT RUN in the drafting session.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from common import load_agent, load_behavior, require_plan_lock
from dpad.data import ReplayBuffer, load_minari
from dpad.diagnostics import baseline_features, dpad_features
from dpad.evaluation import overestimation_records, unpack_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-ckpt", required=True)
    ap.add_argument("--behavior-ckpt", required=True)
    ap.add_argument("--eval-npz", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--M", type=int, default=4, help="noise streams per state")
    ap.add_argument("--grad-at", choices=["x0", "xk", "x0_beta"], default="x0")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--tail", type=int, default=300)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--diag-seed", type=int, default=12345)
    ap.add_argument("--no-knn", action="store_true")
    ap.add_argument("--grad-critic", default=None,
                    help="FQE checkpoint (scripts/fqe.py): compute g_k with this independent critic (plan §10)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-draft-plan", action="store_true")
    args = ap.parse_args()
    require_plan_lock(args.allow_draft_plan, "diagnose.py")

    agent, meta = load_agent(args.agent_ckpt, args.device)
    beh, bmeta = load_behavior(args.behavior_ckpt, args.device)
    assert meta["dataset"] == bmeta["dataset"], "agent and behaviour model must share the dataset"
    eps = unpack_episodes(np.load(args.eval_npz))
    grad_critic = agent.critic
    if args.grad_critic:
        from dpad.critic import QEnsemble
        ck = torch.load(args.grad_critic, map_location=args.device, weights_only=False)
        n_heads = len({k.split(".")[1] for k in ck["state"]["critic"] if k.startswith("qs.")})
        grad_critic = QEnsemble(meta["state_dim"], meta["action_dim"], n_heads, agent.cfg.hidden).to(args.device)
        grad_critic.load_state_dict(ck["state"]["critic"])

    recs = [overestimation_records(e, args.gamma, args.tail, meta["reward_scale"], meta["reward_shift"]) for e in eps]
    S = np.concatenate([e.states[r["step"]] for e, r in zip(eps, recs)])
    A = np.concatenate([e.actions[r["step"]] for e, r in zip(eps, recs)])
    lab = {k: np.concatenate([r[k] for r in recs]) for k in ("e", "e_rel", "G", "episode_id", "step")}

    data_sa = sa_mean = sa_std = None
    if not args.no_knn:
        buf = ReplayBuffer(load_minari(meta["dataset"], download=False), args.device)
        st = buf.sa_stats()
        sa_mean, sa_std = st["mean"], st["std"]
        data_sa = (torch.cat([buf.s, buf.a], -1) - sa_mean) / sa_std

    g = torch.Generator().manual_seed(args.diag_seed)
    K, adim = agent.cfg.K, meta["action_dim"]
    out = {k: [] for k in ("phi", "A", "logR", "C", "d_norm", "b_norm", "g_norm")}
    base = {}
    for lo in range(0, len(S), args.batch):
        s = torch.as_tensor(S[lo:lo + args.batch], device=args.device)
        a = torch.as_tensor(A[lo:lo + args.batch], device=args.device)
        B = s.shape[0]
        noises = torch.randn(args.M, K + 1, B, adim, generator=g).to(args.device)
        f = dpad_features(agent.actor_ema, beh.model, grad_critic, s, noises, args.grad_at)
        for k in out:
            out[k].append(f[k].cpu().numpy())
        bf = baseline_features(beh.model, agent.critic, s, a, torch.randn(args.M, B, adim, generator=g).to(args.device),
                               data_sa, sa_mean, sa_std)
        for k, v in bf.items():
            base.setdefault(k, []).append(v.cpu().numpy())

    res = {k: np.concatenate(v) for k, v in out.items()}
    res.update({k: np.concatenate(v) for k, v in base.items()})
    res.update(lab)
    res["base_names"] = np.array(sorted(base))
    res["K"] = np.array(K)
    tag = args.grad_at + ("_fqe" if args.grad_critic else "")
    dst = Path(args.out) if args.out else Path(args.eval_npz).with_name(Path(args.eval_npz).name.replace("eval_", f"features_{tag}_"))
    np.savez_compressed(dst, **res)
    print(f"wrote {dst}: {len(S)} states")


if __name__ == "__main__":
    main()
