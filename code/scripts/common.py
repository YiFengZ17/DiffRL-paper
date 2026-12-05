"""Shared helpers for scripts: run directories, provenance, plan-lock guard, checkpoint IO."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # repository root
sys.path.insert(0, str(ROOT / "code"))

import torch  # noqa: E402

from dpad.agent import AgentConfig, BehaviorModel, DiffusionQL  # noqa: E402

PLAN = ROOT / "refine-logs" / "EXPERIMENT_PLAN.md"


def git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", str(ROOT), "diff", "--quiet"]) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def plan_is_locked() -> bool:
    return PLAN.exists() and "**Status**: DRAFT" not in PLAN.read_text(encoding="utf-8")


def require_plan_lock(allow_draft: bool, what: str):
    """Project rule: no science runs before the Stage-06 plan is locked by Kimi."""
    if plan_is_locked():
        return
    if allow_draft:
        print(f"[WARN] {what}: experiment plan is still DRAFT; running only because --allow-draft-plan "
              "was given. Results are implementation checks, not pilot evidence.", file=sys.stderr)
        return
    sys.exit(f"[REFUSED] {what}: {PLAN.relative_to(ROOT)} is DRAFT (not locked). "
             "Pass --allow-draft-plan only for Stage-07 implementation checks.")


def make_run_dir(root: str, run_id: str, config: dict) -> Path:
    out = Path(root) / run_id
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(run_id=run_id, git_sha=git_sha(), started=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                argv=sys.argv, host=os.uname().nodename,
                cuda=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, config=config)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_ckpt(obj, path: Path, meta: dict):
    torch.save(dict(state=obj.state_dict(), meta=meta), path)
    with open(path.parent / "checkpoints.jsonl", "a") as f:
        f.write(json.dumps(dict(file=path.name, sha256=sha256(path), **{k: meta[k] for k in ("step",) if k in meta})) + "\n")


def load_agent(path: str, device="cpu") -> tuple[DiffusionQL, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ck["meta"]
    agent = DiffusionQL(m["state_dim"], m["action_dim"], m["max_action"], AgentConfig(**ck["state"]["cfg"]), device)
    agent.load_state_dict(ck["state"])
    return agent, m


def load_behavior(path: str, device="cpu") -> tuple[BehaviorModel, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ck["meta"]
    bm = BehaviorModel(m["state_dim"], m["action_dim"], m["max_action"], m["K"], m["hidden"], device=device)
    bm.load_state_dict(ck["state"])
    bm.model.requires_grad_(False)
    return bm, m


def load_config(path: str) -> dict:
    return json.loads(Path(path).read_text())
