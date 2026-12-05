# `code/` — DPAD implementation scaffold (pre-approval)

> **Status**: written 2026-12-05 by a Claude Code session, ahead of the Stage 06 lock. It is **not** the Stage 07 deliverable of the assigned owner (DeepSeek V4.1 Flash). That owner must review it, run the checks below and then take responsibility for it. **No training, pilot or GPU job has been run.** The only things that have run are CPU unit tests on tiny random tensors and a toy environment.

The plan is in `refine-logs/EXPERIMENT_PLAN.md` (DRAFT). The scripts refuse to start science runs while the plan is marked DRAFT. `--allow-draft-plan` exists only for Stage 07 implementation checks.

## Layout

| Path | Content |
|---|---|
| `dpad/diffusion.py` | Diffusion-QL diffusion policy with explicit noise streams (CRN), Tweedie estimate, a drift hook, BC loss and a DAC-like loss |
| `dpad/critic.py` | Q-ensemble |
| `dpad/agent.py` | `DiffusionQL` agent (dql / dac_like) and the `BehaviorModel` (BC-only) |
| `dpad/diagnostics.py` | DPAD profile (A_k, R_k, C_k) and baselines B1–B5 |
| `dpad/intervention.py` | level-selective drift shrinkage and the H3 arms |
| `dpad/evaluation.py` | C10 paired-noise protocol, over-estimation labels, episode storage |
| `dpad/stats.py` | AUROC, grouped CV logistic regression, ΔAUROC group bootstrap, level importance with permutation null, IQM, Holm |
| `dpad/data.py` | Minari D4RL loader and replay buffer |
| `scripts/train.py` | train an agent or BC model; writes checkpoints and paired evaluation records |
| `scripts/diagnose.py` | features and labels for one checkpoint |
| `scripts/analyze.py` | H1 / H2 analysis (threshold fixed on the calibration seed) |
| `scripts/intervene.py` | H3 paired intervention arms |
| `scripts/preflight_timing.py` | measured ms/step, used to project GPU-hours |
| `dpad/fqe.py`, `scripts/fqe.py` | independent FQE critic; `diagnose.py --grad-critic` recomputes φ with it (plan §10) |
| `scripts/h4_leading.py` | H4 checkpoint-level collapse prediction |
| `scripts/make_jobs.py` | pilot/main job graph (JSONL with dependencies and GPU-h estimates) → `refine-logs/jobs_{pilot,main}.jsonl` |
| `scripts/run_queue.py` | local dependency-aware runner: N GPUs × P processes per GPU, resumable; `--dry-run` prints the makespan estimate |
| `configs/{pilot,main}.json` | DRAFT configs. Diffusion-QL per-dataset values were verified against the official repo; deviations are listed in `_status` |
| `tests/` | 34 CPU tests (unit tests, tool tests, and a diagnose → analyze pipeline on a toy environment) |

## Stage 07 checklist (owner: DeepSeek V4.1 Flash)

1. `pip install -r code/requirements.txt`, then `pytest -q code/tests` (expected: 34 passed).
2. Diffusion-QL was verified against the official code on 2026-12-05 (see `findings.md`). Two items still need verification before H5 or the B1 comparison is claimed: the DAC target in `dac_like_loss`, and the DOSER error definition in `denoising_error`.
3. `python code/scripts/train.py --config code/configs/pilot.json --dataset mujoco/hopper/medium-replay-v0 --dry-run`. This checks that the Minari download, environment recovery, evaluation records and checkpoint IO all work.
4. `python code/scripts/preflight_timing.py --device cuda` on one RTX 2080 Ti. Paste the JSON into plan §8 and re-project the budget.
5. Only after Kimi locks the plan: run the pilot (P0–P3) as listed in plan §7, e.g.
   `python code/scripts/run_queue.py refine-logs/jobs_pilot.jsonl --gpus 0,1,2 --per-gpu 2`. Regenerate the job files with `--ms-per-step <measured>` first.

## Known gaps (deliberately left for after the lock)

- No `aris-automation submit` wrapper is included, because its interface is not visible from this repository. `refine-logs/jobs_*.jsonl` is the translation source; `run_queue.py` is the local fallback.
- H5 (`--loss dac_like`) jobs are not yet in `make_jobs.py`. Add them after the DAC target has been verified.

## Synthetic mechanism study

`experiments/synthetic/` contains a pre-registered CPU study on an offline bandit with known reward. Its protocol is `PROTOCOL.md` and its results are under `results/synthetic/`. It is exploratory and pre-lock: not pilot evidence.
