"""End-to-end script test on synthetic checkpoints + a toy environment (CPU, seconds).

Exercises the diagnose.py -> analyze.py path exactly as the Stage-07 owner will
run it, except that the episodes come from a toy env instead of MuJoCo.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

from dpad.agent import AgentConfig, BehaviorModel, DiffusionQL  # noqa: E402
from dpad.evaluation import evaluate, pack_episodes  # noqa: E402
from test_dpad import ToyEnv  # noqa: E402

SD, AD, K = 4, 2, 5


def _run(script, *args, guarded=True):
    extra = ["--allow-draft-plan"] if guarded else []
    r = subprocess.run([sys.executable, str(CODE / "scripts" / script), *args, *extra],
                       capture_output=True, text=True, cwd=CODE.parent)
    assert r.returncode == 0, r.stderr + r.stdout
    return r


def test_diagnose_and_analyze(tmp_path):
    meta = dict(dataset="toy", state_dim=SD, action_dim=AD, max_action=1.0, K=K, hidden=32, seed=0,
                reward_scale=1.0, reward_shift=0.0, step=1)
    ag = DiffusionQL(SD, AD, 1.0, AgentConfig(hidden=32), seed=0)
    torch.save(dict(state=ag.state_dict(), meta=dict(meta, kind="agent")), tmp_path / "agent.pt")
    bm = BehaviorModel(SD, AD, 1.0, K, 32, seed=1)
    torch.save(dict(state=bm.state_dict(), meta=dict(meta, kind="behavior")), tmp_path / "bc.pt")

    act = lambda o, z: ag.act(torch.as_tensor(o)[None], z).numpy()[0]
    qf = lambda o, a: ag.critic(torch.as_tensor(o)[None], torch.as_tensor(a)[None]).mean().item()
    for name, seed in (("calib", 1), ("test", 2)):
        with torch.no_grad():
            eps = evaluate(ToyEnv, act, seed, 12, K=K, action_dim=AD, max_steps=30, q_fn=qf)
        np.savez_compressed(tmp_path / f"eval_{name}.npz", **pack_episodes(eps))
        _run("diagnose.py", "--agent-ckpt", str(tmp_path / "agent.pt"), "--behavior-ckpt", str(tmp_path / "bc.pt"),
             "--eval-npz", str(tmp_path / f"eval_{name}.npz"), "--out", str(tmp_path / f"feat_{name}.npz"),
             "--no-knn", "--tail", "10", "--M", "2", "--device", "cpu")
    f = np.load(tmp_path / "feat_test.npz")
    assert f["phi"].shape[1] == 3 * K and len(f["e"]) == len(f["phi"]) > 0

    out = tmp_path / "h1.json"
    _run("analyze.py", "--calib", str(tmp_path / "feat_calib.npz"), "--test", str(tmp_path / "feat_test.npz"),
         "--n-boot", "50", "--out", str(out), guarded=False)
    res = json.loads(out.read_text())
    assert res["status"] in ("OK", "NO_LABEL_VARIANCE")
    if res["status"] == "OK":
        assert -1.0 <= res["H1"]["delta"] <= 1.0


def test_refuses_without_lock_flag(tmp_path):
    r = subprocess.run([sys.executable, str(CODE / "scripts" / "analyze.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    import common
    if not common.plan_is_locked():
        r = subprocess.run([sys.executable, str(CODE / "scripts" / "diagnose.py"), "--agent-ckpt", "x",
                            "--behavior-ckpt", "y", "--eval-npz", "z"], capture_output=True, text=True)
        assert r.returncode != 0 and "REFUSED" in r.stderr
