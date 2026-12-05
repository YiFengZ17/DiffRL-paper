"""Generate the pilot or main job graph as JSONL (one job per line, with dependencies).

Each job: ``{"id", "cmd", "deps", "gpu": bool, "est_gpu_h", "stage"}``. Feed the
file to ``run_queue.py`` (local multi-GPU runner) or translate it for the
project's ``aris-automation submit`` queue on the origin machine.

    python code/scripts/make_jobs.py --phase pilot --out refine-logs/jobs_pilot.jsonl
    python code/scripts/make_jobs.py --phase main  --out refine-logs/jobs_main.jsonl

``est_gpu_h`` values are the plan's estimates; scale them with
``--ms-per-step`` from ``preflight_timing.py`` (default 3.5 ms).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def ds_tag(d: str) -> str:
    return d.replace("/", "_")


def build(phase: str, ms_per_step: float):
    cfg_path = f"code/configs/{'pilot' if phase == 'pilot' else 'main'}.json"
    cfg = json.loads((ROOT / cfg_path).read_text())
    datasets = list(cfg["datasets"])
    etas = [1.0, 3.0] if phase == "pilot" else cfg["eta_mults"]
    seeds = [0] if phase == "pilot" else cfg["seeds"]
    a_steps, b_steps = cfg["steps"]["agent"], cfg["steps"]["behavior"]
    every = cfg["checkpoint_every"]["agent"]
    raw = "results/raw"
    scale = ms_per_step / 3.5
    a_h = scale * (a_steps * 3.5 / 3.6e6 + 0.15 * a_steps / 500_000)   # updates + evaluation overhead
    b_h = scale * b_steps * 1.2 / 3.6e6
    py = "python"
    jobs = []

    def add(id_, cmd, deps=(), gpu=True, est=0.0, stage=""):
        jobs.append(dict(id=id_, cmd=cmd, deps=list(deps), gpu=gpu, est_gpu_h=round(est, 3), stage=stage))

    for d in datasets:
        for s in seeds:
            bc = f"bc__{ds_tag(d)}__s{s}"
            add(bc, f"{py} code/scripts/train.py --config {cfg_path} --dataset {d} --kind behavior --seed {s}",
                est=b_h, stage="train-bc")
            bc_ck = f"{raw}/{ds_tag(d)}__bc__s{s}/ckpt_{b_steps:07d}.pt"
            for e in etas:
                ag = f"agent__{ds_tag(d)}__eta{e:g}__s{s}"
                run = f"{raw}/{ds_tag(d)}__dql-dql-eta{e:g}__s{s}"
                add(ag, f"{py} code/scripts/train.py --config {cfg_path} --dataset {d} --kind agent --eta-mult {e:g} --seed {s}",
                    est=a_h, stage="train-agent")
                ckpts = [a_steps] if phase == "pilot" else list(range(every, a_steps + 1, every))
                for st in ckpts:
                    add(f"diag__{ds_tag(d)}__eta{e:g}__s{s}__{st}",
                        f"{py} code/scripts/diagnose.py --agent-ckpt {run}/ckpt_{st:07d}.pt --behavior-ckpt {bc_ck} "
                        f"--eval-npz {run}/eval_{st:07d}.npz", deps=[ag, bc], est=0.15 * scale / len(ckpts) * 3,
                        stage="diagnose")
    # analysis jobs (CPU)
    for d in datasets:
        cal = " ".join(f"{raw}/{ds_tag(d)}__dql-dql-eta{e:g}__s0/features_x0_{a_steps:07d}.npz" for e in etas)
        test_seeds = seeds if phase == "pilot" else [s for s in seeds if s != cfg.get("calibration_seed", 0)]
        test = " ".join(f"{raw}/{ds_tag(d)}__dql-dql-eta{e:g}__s{s}/features_x0_{a_steps:07d}.npz" for e in etas for s in test_seeds)
        deps = [f"diag__{ds_tag(d)}__eta{e:g}__s{s}__{a_steps}" for e in etas for s in seeds]
        add(f"h1h2__{ds_tag(d)}", f"{py} code/scripts/analyze.py --calib {cal} --test {test} --h2 "
            f"--out results/analysis/{phase}_h1h2_{ds_tag(d)}.json", deps=deps, gpu=False, stage="analyze")
        for e in etas:
            for s in test_seeds:
                run = f"{raw}/{ds_tag(d)}__dql-dql-eta{e:g}__s{s}"
                add(f"h3__{ds_tag(d)}__eta{e:g}__s{s}",
                    f"{py} code/scripts/intervene.py --config {cfg_path} --agent-ckpt {run}/ckpt_{a_steps:07d}.pt "
                    f"--behavior-ckpt {raw}/{ds_tag(d)}__bc__s{s}/ckpt_{b_steps:07d}.pt "
                    f"--flagged-from results/analysis/{phase}_h1h2_{ds_tag(d)}.json --out {run}/h3.json",
                    deps=[f"h1h2__{ds_tag(d)}", f"agent__{ds_tag(d)}__eta{e:g}__s{s}"], est=0.2 * scale, stage="intervene")
    if phase == "main":
        runs = " ".join(f"{raw}/{ds_tag(d)}__dql-dql-eta{e:g}__s{s}" for d in datasets for e in etas for s in seeds)
        add("h4", f"{py} code/scripts/h4_leading.py --runs {runs} --out results/analysis/main_h4.json",
            deps=[j["id"] for j in jobs if j["stage"] == "diagnose"], gpu=False, stage="analyze")
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["pilot", "main"], required=True)
    ap.add_argument("--ms-per-step", type=float, default=3.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    jobs = build(args.phase, args.ms_per_step)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    tot = sum(j["est_gpu_h"] for j in jobs)
    print(f"{len(jobs)} jobs, est {tot:.1f} GPU-h -> {args.out}")


if __name__ == "__main__":
    main()
