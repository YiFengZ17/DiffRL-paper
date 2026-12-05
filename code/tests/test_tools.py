"""Tests for FQE, H4 labels and the job graph / local queue (CPU, fast)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "scripts"))

from dpad.diffusion import DiffusionPolicy  # noqa: E402
from dpad.fqe import FQE  # noqa: E402
from h4_leading import collapse_labels  # noqa: E402
from make_jobs import build  # noqa: E402
from run_queue import blockers, schedule_order, simulate_makespan  # noqa: E402


def test_fqe_learns_constant_reward():
    torch.manual_seed(0)
    pol = DiffusionPolicy(3, 2, 1.0, 5, 32)
    fqe = FQE(pol, 3, 2, hidden=32, gamma=0.0, lr=1e-2, seed=0)
    for _ in range(300):
        s = torch.randn(64, 3)
        batch = (s, torch.rand(64, 2) * 2 - 1, torch.full((64,), 2.0), s, torch.ones(64))
        fqe.update(batch)
    q = fqe.critic(torch.randn(32, 3), torch.rand(32, 2) * 2 - 1).mean()
    assert abs(q.item() - 2.0) < 0.2
    assert all(not p.requires_grad for p in pol.parameters())


def test_collapse_labels():
    norm = np.array([10, 50, 60, 55, 45, 70, 70, 70.0])
    y = collapse_labels(norm, m=2, drop=10)
    # i=0: best 10, future 50,60 -> no; i=1: best 50, future 60,55 -> no; i=2: best 60, future 55,45 -> yes
    assert y[:3].tolist() == [0, 0, 1]
    assert np.isnan(y[-2:]).all()


@pytest.mark.parametrize("phase", ["pilot", "main"])
def test_job_graph_valid(phase):
    jobs = build(phase, 3.5)
    order = schedule_order(jobs)
    assert len(order) == len(jobs) == len({j["id"] for j in jobs})
    assert all(j["cmd"].startswith("python code/scripts/") for j in jobs)
    assert simulate_makespan(jobs, 3) <= sum(j["est_gpu_h"] for j in jobs) + 1e-9
    assert simulate_makespan(jobs, 6) <= simulate_makespan(jobs, 3) + 1e-9


def test_schedule_errors_and_blockers():
    with pytest.raises(ValueError):
        schedule_order([dict(id="a", deps=["b"], gpu=True, est_gpu_h=1)])
    with pytest.raises(ValueError):
        schedule_order([dict(id="a", deps=["b"]), dict(id="b", deps=["a"])])
    jobs = [dict(id="a", deps=[]), dict(id="b", deps=["a"]), dict(id="c", deps=["b"]), dict(id="d", deps=[])]
    assert blockers({"a": "failed:1"}, jobs) == {"a", "b", "c"}
