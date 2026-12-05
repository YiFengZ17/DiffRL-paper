"""Minimal local dependency-aware job runner for N GPUs × P processes per GPU.

    python code/scripts/run_queue.py refine-logs/jobs_pilot.jsonl --gpus 0,1,2 --per-gpu 2 --dry-run
    python code/scripts/run_queue.py refine-logs/jobs_pilot.jsonl --gpus 0,1,2 --per-gpu 2

* GPU jobs get ``CUDA_VISIBLE_DEVICES`` set to one slot's GPU; CPU jobs run
  with ``CUDA_VISIBLE_DEVICES=""`` and at most ``--cpu-slots`` at a time.
* State is kept in ``<jobs>.state.json``; completed jobs are skipped on restart.
* A failed job blocks its dependants; the rest of the graph continues.
* Use this only where the project's authorised queue (``aris-automation
  submit``) is not required; on the origin machine translate the JSONL instead.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def schedule_order(jobs):
    """Topological sanity check; raises on unknown deps or cycles."""
    ids = {j["id"] for j in jobs}
    for j in jobs:
        for d in j["deps"]:
            if d not in ids:
                raise ValueError(f"{j['id']} depends on unknown job {d}")
    done, order = set(), []
    pending = list(jobs)
    while pending:
        ready = [j for j in pending if all(d in done for d in j["deps"])]
        if not ready:
            raise ValueError("dependency cycle among: " + ", ".join(j["id"] for j in pending[:5]))
        for j in ready:
            done.add(j["id"]); order.append(j["id"])
        pending = [j for j in pending if j["id"] not in done]
    return order


def simulate_makespan(jobs, n_gpu_slots: int) -> float:
    """List-scheduling estimate of wall-clock hours (GPU jobs only, by est_gpu_h)."""
    finish = {}
    slots = [0.0] * n_gpu_slots
    for jid in schedule_order(jobs):
        j = next(x for x in jobs if x["id"] == jid)
        ready = max([finish[d] for d in j["deps"]], default=0.0)
        if j["gpu"]:
            k = min(range(n_gpu_slots), key=lambda i: max(slots[i], ready))
            start = max(slots[k], ready)
            slots[k] = finish[jid] = start + j["est_gpu_h"]
        else:
            finish[jid] = ready
    return max(finish.values(), default=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpus", default="0,1,2")
    ap.add_argument("--per-gpu", type=int, default=1)
    ap.add_argument("--cpu-slots", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--logdir", default="results/queue_logs")
    args = ap.parse_args()
    jobs = [json.loads(l) for l in Path(args.jobs).read_text().splitlines() if l.strip()]
    gpus = [g for g in args.gpus.split(",") if g != ""]
    slots = [g for g in gpus for _ in range(args.per_gpu)]
    schedule_order(jobs)
    est = sum(j["est_gpu_h"] for j in jobs)
    # Running P processes on one GPU does not make each one P times faster; the
    # makespan below assumes no slow-down, so treat it as a lower bound for per_gpu > 1.
    print(f"{len(jobs)} jobs, est {est:.1f} GPU-h; makespan estimate on {len(gpus)} GPU(s) x {args.per_gpu}: "
          f"{simulate_makespan(jobs, len(slots)):.1f} h (lower bound if per-gpu>1)")
    if args.dry_run:
        return
    state_path = Path(args.jobs + ".state.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    logdir = Path(args.logdir); logdir.mkdir(parents=True, exist_ok=True)
    running = {}   # id -> (proc, slot or None)
    free_gpu = list(range(len(slots)))
    cpu_busy = 0
    while True:
        for jid, (p, slot) in list(running.items()):
            if p.poll() is not None:
                state[jid] = "done" if p.returncode == 0 else f"failed:{p.returncode}"
                if slot is None:
                    cpu_busy -= 1
                else:
                    free_gpu.append(slot)
                del running[jid]
                state_path.write_text(json.dumps(state, indent=1))
                print(f"[{time.strftime('%H:%M:%S')}] {jid}: {state[jid]}", flush=True)
        blocked = {j["id"] for j in jobs if any(str(state.get(d, "")).startswith("failed") or d in blockers(state, jobs)
                                                 for d in j["deps"])}
        ready = [j for j in jobs if j["id"] not in state and j["id"] not in running and j["id"] not in blocked
                 and all(state.get(d) == "done" for d in j["deps"])]
        for j in ready:
            if j["gpu"] and free_gpu:
                slot = free_gpu.pop(0); env = dict(os.environ, CUDA_VISIBLE_DEVICES=slots[slot])
            elif not j["gpu"] and cpu_busy < args.cpu_slots:
                slot = None; cpu_busy += 1; env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            else:
                continue
            log = open(logdir / f"{j['id']}.log", "w")
            running[j["id"]] = (subprocess.Popen(j["cmd"], shell=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), slot)
            print(f"[{time.strftime('%H:%M:%S')}] start {j['id']} on {'cpu' if slot is None else 'gpu' + slots[slot]}", flush=True)
        if not running and not ready:
            break
        time.sleep(5)
    n_done = sum(v == "done" for v in state.values())
    print(f"finished: {n_done}/{len(jobs)} done; see {state_path}")
    sys.exit(0 if n_done == len(jobs) else 1)


def blockers(state, jobs):
    """Jobs that can never run because an ancestor failed."""
    failed = {k for k, v in state.items() if str(v).startswith("failed")}
    changed = True
    while changed:
        changed = False
        for j in jobs:
            if j["id"] not in failed and any(d in failed for d in j["deps"]):
                failed.add(j["id"]); changed = True
    return failed


if __name__ == "__main__":
    main()
