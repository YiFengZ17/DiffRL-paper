"""Fit an independent FQE critic for an agent checkpoint's EMA policy (plan §10 sensitivity).

    python code/scripts/fqe.py --agent-ckpt .../ckpt_0500000.pt --steps 200000 --seed 100

Output: ``fqe_<step>_s<seed>.pt`` next to the agent checkpoint; pass it to
``diagnose.py --grad-critic``. NOT RUN in the drafting session.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import load_agent, require_plan_lock
from dpad.data import ReplayBuffer, load_minari
from dpad.fqe import FQE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-ckpt", required=True)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-draft-plan", action="store_true")
    args = ap.parse_args()
    require_plan_lock(args.allow_draft_plan, "fqe.py")
    agent, meta = load_agent(args.agent_ckpt, args.device)
    buf = ReplayBuffer(load_minari(meta["dataset"], download=False), args.device, meta["reward_scale"], meta["reward_shift"])
    fqe = FQE(agent.actor_ema, meta["state_dim"], meta["action_dim"], device=args.device, seed=args.seed,
              gamma=agent.cfg.gamma)
    log = []
    for step in range(1, args.steps + 1):
        info = fqe.update(buf.sample(args.batch, fqe.gen))
        if step % 5000 == 0:
            log.append(dict(step=step, **info))
    dst = Path(args.agent_ckpt).with_name(f"fqe_{meta.get('step', 0):07d}_s{args.seed}.pt")
    torch.save(dict(state=fqe.state_dict(), meta=dict(meta, fqe_seed=args.seed, fqe_steps=args.steps)), dst)
    dst.with_suffix(".log.json").write_text(json.dumps(log))
    print(f"wrote {dst}")


if __name__ == "__main__":
    main()
