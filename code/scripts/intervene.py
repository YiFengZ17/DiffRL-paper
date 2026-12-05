"""H3: level-selective test-time intervention under the paired-noise protocol.

All arms share reset seeds and denoising noise streams (C10 protocol). Arms
differ only in the reverse mean at the modified levels, so the coupling between
arms is meaningful.

    python code/scripts/intervene.py --agent-ckpt ... --behavior-ckpt ... \
        --flagged-from results/analysis/h2_calib.json --n-flag 2 --out results/raw/<run>/h3.json

NOT RUN in the drafting session.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import load_agent, load_behavior, load_config, require_plan_lock
from dpad.data import load_minari, make_env_fn
from dpad.evaluation import evaluate, overestimation_records, pack_episodes, paired_contrast
from dpad.intervention import intervention_arms, level_shrink_hook, select_flagged_levels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--agent-ckpt", required=True)
    ap.add_argument("--behavior-ckpt", required=True)
    ap.add_argument("--flagged", default=None, help="comma-separated levels, e.g. 2,3")
    ap.add_argument("--flagged-from", default=None, help="analysis JSON with H2 importance (calibration seed only)")
    ap.add_argument("--n-flag", type=int, default=2)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-draft-plan", action="store_true")
    args = ap.parse_args()
    require_plan_lock(args.allow_draft_plan, "intervene.py")

    cfg = load_config(args.config)
    agent, meta = load_agent(args.agent_ckpt, args.device)
    beh, _ = load_behavior(args.behavior_ckpt, args.device)
    K = agent.cfg.K
    if args.flagged:
        flagged = sorted(int(x) for x in args.flagged.split(","))
    else:
        imp = json.loads(Path(args.flagged_from).read_text())["H2"]["importance"]
        flagged = select_flagged_levels(imp, args.n_flag)
    arms = intervention_arms(K, flagged, tuple(cfg["h3"]["lams"]), cfg["h3"]["control_seed"])
    data = load_minari(meta["dataset"], download=False)
    n_ep = args.episodes or cfg["h3"]["episodes"]
    dev = args.device

    results, per_arm = dict(flagged=flagged, arms={k: dict(levels=v[0], lam=v[1]) for k, v in arms.items()}), {}
    for name, (levels, lam) in arms.items():
        hook = level_shrink_hook(beh.model, levels, lam) if levels else None
        act = lambda o, z: agent.act(torch.as_tensor(o, dtype=torch.float32, device=dev)[None], z, drift_hook=hook).cpu().numpy()[0]
        qf = lambda o, a: agent.critic(torch.as_tensor(o, dtype=torch.float32, device=dev)[None],
                                       torch.as_tensor(a, dtype=torch.float32, device=dev)[None]).mean().item()
        with torch.no_grad():
            eps = evaluate(make_env_fn(meta["dataset"]), act, cfg["h3"]["protocol_seed"], n_ep, K=K,
                           action_dim=meta["action_dim"], max_steps=cfg["eval"]["max_steps"], q_fn=qf, device=dev)
        np.savez_compressed(Path(args.out).with_name(f"h3_{name}.npz"), **pack_episodes(eps))
        rets = np.array([data.normalized_score(e.ret) for e in eps])
        over = np.array([overestimation_records(e, 0.99, 300, meta["reward_scale"], meta["reward_shift"])["e_rel"].mean()
                         if len(e.rewards) > 300 or e.terminated else np.nan for e in eps])
        per_arm[name] = dict(norm_return=rets, mean_e_rel=over)
        results.setdefault("summary", {})[name] = dict(norm_return_mean=float(rets.mean()), mean_e_rel=float(np.nanmean(over)))
    for name in arms:
        if name == "none":
            continue
        ok = ~np.isnan(per_arm[name]["mean_e_rel"]) & ~np.isnan(per_arm["none"]["mean_e_rel"])
        results.setdefault("contrasts_vs_none", {})[name] = dict(
            norm_return=paired_contrast(per_arm[name]["norm_return"], per_arm["none"]["norm_return"]),
            mean_e_rel=paired_contrast(per_arm[name]["mean_e_rel"][ok], per_arm["none"]["mean_e_rel"][ok]),
        )
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
