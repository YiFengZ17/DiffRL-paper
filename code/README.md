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
| `configs/{pilot,main}.json` | DRAFT configs; Diffusion-QL per-dataset values are **TO-VERIFY** |
| `tests/` | 27 CPU tests (unit tests plus a diagnose → analyze pipeline on a toy environment) |

## Stage 07 checklist (owner: DeepSeek V4.1 Flash)

1. `pip install -r code/requirements.txt`, then `pytest -q code/tests` (expected: 27 passed).
2. Verify the TO-VERIFY items against the primary sources and record the outcome in `findings.md`:
   - Diffusion-QL per-dataset `eta` and `grad_norm`, EMA warm-up behaviour (`ema_warmup`), LR decay, and the evaluation action selection (the official code uses Q-softmax over 50 candidates; our primary protocol uses a single sample, and `num_candidates>1` uses argmax);
   - the DAC target in `dac_like_loss`;
   - the DOSER error definition in `denoising_error`.
3. `python code/scripts/train.py --config code/configs/pilot.json --dataset mujoco/hopper/medium-replay-v0 --dry-run`. This checks that the Minari download, environment recovery, evaluation records and checkpoint IO all work.
4. `python code/scripts/preflight_timing.py --device cuda` on one RTX 2080 Ti. Paste the JSON into plan §8 and re-project the budget.
5. Only after Kimi locks the plan: run the pilot (P0–P3) as listed in plan §7.

## Known gaps (deliberately left for after the lock)

- Independent-critic (FQE) label sensitivity analysis (plan §10) is not implemented yet.
- H4 checkpoint-level collapse analysis needs a small aggregation script over `train_log.jsonl` and per-checkpoint features.
- No `aris-automation submit` wrapper is included. GPU jobs must go through the project's authorised queue on the origin machine.
