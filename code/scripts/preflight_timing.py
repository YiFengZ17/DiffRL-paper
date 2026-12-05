"""Measure update cost on synthetic batches and project plan GPU-hours.

Needs no dataset. Stage 07 owner runs this on one RTX 2080 Ti and pastes the
JSON into ``refine-logs/EXPERIMENT_PLAN.md`` section 8 (replacing estimates).

    python code/scripts/preflight_timing.py --device cuda --steps 300

NOT RUN in the drafting session (no GPU available there).
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from common import load_config  # noqa: F401  (sets sys.path)
from dpad.agent import AgentConfig, BehaviorModel, DiffusionQL

DIMS = {"hopper": (11, 3), "walker2d": (17, 6), "halfcheetah": (17, 6)}


def bench(learner, sd, ad, batch, steps, device):
    def mk():
        return (torch.randn(batch, sd, device=device), torch.rand(batch, ad, device=device) * 2 - 1,
                torch.randn(batch, device=device), torch.randn(batch, sd, device=device), torch.ones(batch, device=device))
    for _ in range(20):
        learner.update(mk())
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(steps):
        learner.update(mk())
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--agent-steps", type=int, default=500_000)
    ap.add_argument("--bc-steps", type=int, default=100_000)
    args = ap.parse_args()
    out = dict(device=args.device, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, envs={})
    for env, (sd, ad) in DIMS.items():
        ms_a = bench(DiffusionQL(sd, ad, 1.0, AgentConfig(), args.device), sd, ad, args.batch, args.steps, args.device)
        ms_b = bench(BehaviorModel(sd, ad, 1.0, device=args.device), sd, ad, args.batch, args.steps, args.device)
        out["envs"][env] = dict(ms_per_agent_step=ms_a, ms_per_bc_step=ms_b,
                                agent_gpu_h=ms_a * args.agent_steps / 3.6e6, bc_gpu_h=ms_b * args.bc_steps / 3.6e6)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
