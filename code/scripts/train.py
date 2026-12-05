"""Train a Diffusion-QL agent or a BC behaviour model on a Minari D4RL dataset.

NOT RUN in the drafting session. Stage 07 owner: run ``--dry-run`` first, then
``preflight_timing.py``; science runs require the locked plan.

Example (pilot, after lock):
    python code/scripts/train.py --config code/configs/pilot.json \
        --dataset mujoco/hopper/medium-replay-v0 --kind agent --eta-mult 1 --seed 0
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from common import make_run_dir, require_plan_lock, save_ckpt, load_config
from dpad.agent import AgentConfig, BehaviorModel, DiffusionQL
from dpad.data import ReplayBuffer, load_minari, make_env_fn
from dpad.evaluation import evaluate, pack_episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--kind", choices=["agent", "behavior"], default="agent")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eta-mult", type=float, default=1.0, help="multiplier on the per-dataset default eta")
    ap.add_argument("--loss", default=None, help="override agent loss: dql | dac_like")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out-root", default="results/raw")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="2 updates + 1 short eval episode, then exit")
    ap.add_argument("--allow-draft-plan", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["datasets"][args.dataset]
    steps = 2 if args.dry_run else (args.steps or cfg["steps"][args.kind])
    if not args.dry_run:
        require_plan_lock(args.allow_draft_plan, "train.py")

    data = load_minari(args.dataset)
    buf = ReplayBuffer(data, args.device, ds_cfg.get("reward_scale", 1.0), ds_cfg.get("reward_shift", 0.0))
    max_action = float(np.abs(data.actions).max().round(3)) if cfg.get("max_action") is None else cfg["max_action"]
    meta = dict(dataset=args.dataset, state_dim=data.state_dim, action_dim=data.action_dim, max_action=max_action,
                K=cfg["agent"]["K"], hidden=cfg["agent"]["hidden"], seed=args.seed, kind=args.kind,
                reward_scale=ds_cfg.get("reward_scale", 1.0), reward_shift=ds_cfg.get("reward_shift", 0.0))

    if args.kind == "agent":
        acfg = dict(cfg["agent"], **{k: v for k, v in ds_cfg.get("agent", {}).items()})
        acfg["eta"] = acfg["eta"] * args.eta_mult
        if args.loss:
            acfg["loss"] = args.loss
        learner = DiffusionQL(data.state_dim, data.action_dim, max_action, AgentConfig(**acfg), args.device, args.seed)
        tag = f"dql-{acfg['loss']}-eta{args.eta_mult:g}"
    else:
        learner = BehaviorModel(data.state_dim, data.action_dim, max_action, cfg["agent"]["K"], cfg["agent"]["hidden"],
                                cfg["agent"]["lr"], args.device, args.seed)
        tag = "bc"
    run_id = f"{args.dataset.replace('/', '_')}__{tag}__s{args.seed}" + ("__dry" if args.dry_run else "")
    out = make_run_dir(args.out_root, run_id, dict(cli=vars(args), cfg=cfg, meta=meta))
    log = open(out / "train_log.jsonl", "a")
    ev_cfg = cfg["eval"]
    every = cfg["checkpoint_every"][args.kind]
    t0 = time.time()

    for step in range(1, steps + 1):
        info = learner.update(buf.sample(cfg["batch_size"], learner.gen))
        if step % 1000 == 0 or args.dry_run:
            log.write(json.dumps(dict(step=step, t=time.time() - t0, **info)) + "\n"); log.flush()
        if step % every == 0 or step == steps:
            meta["step"] = step
            save_ckpt(learner, out / f"ckpt_{step:07d}.pt", meta)
            if args.kind == "agent":
                n_ep = 1 if args.dry_run else ev_cfg["episodes"]
                max_steps = 50 if args.dry_run else ev_cfg["max_steps"]
                nc, pol = ev_cfg.get("num_candidates", 1), ev_cfg.get("policy", "ema")
                act = lambda o, z: learner.act(torch.as_tensor(o, dtype=torch.float32, device=args.device)[None], z,
                                               num_candidates=nc, policy=pol).cpu().numpy()[0]
                qf = lambda o, a: learner.critic(torch.as_tensor(o, dtype=torch.float32, device=args.device)[None],
                                                 torch.as_tensor(a, dtype=torch.float32, device=args.device)[None]).mean().item()
                with torch.no_grad():
                    eps = evaluate(make_env_fn(args.dataset), act, ev_cfg["protocol_seed"], n_ep, K=learner.cfg.K,
                                   action_dim=data.action_dim, max_steps=max_steps, q_fn=qf, device=args.device,
                                   noise_batch=nc)
                np.savez_compressed(out / f"eval_{step:07d}.npz", **pack_episodes(eps))
                rets = [e.ret for e in eps]
                log.write(json.dumps(dict(step=step, eval_return_mean=float(np.mean(rets)),
                                          eval_norm_mean=float(np.mean([data.normalized_score(r) for r in rets])))) + "\n")
                log.flush()
    print(f"done: {out}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
