# Research Contract — DRAFT (C5 / DPAD)

- **Status**: DRAFT, written 2026-12-05 by a Claude Code session. The owner is Kimi 3.1 Pro (Stage 06). The contract becomes binding only when Kimi locks it together with `refine-logs/EXPERIMENT_PLAN.md`.
- **Purpose**: fix in advance which claims the paper may make and what evidence each claim requires, so that Stage 12 cannot move the goalposts.

## Working title

*Where Does Value Guidance Fail? Per-Noise-Level Alignment Diagnostics for Diffusion Actor-Critic Methods*

## Claim ledger

| # | Claim the paper may make | Required evidence (from the locked plan) | If the evidence is missing |
|---|---|---|---|
| C-1 | The DPAD profile predicts critic exploitation beyond existing per-sample signals: DOSER-style denoising error, critic disagreement, Q scale, critic-gradient norm, and support distance | H1: ΔAUROC ≥ 0.03, 95 % CI > 0 on ≥ 4/6 datasets and pooled; holds within η arms; holds when φ is computed with an independent FQE critic | Drop C-1. Report the null: "alignment carries no information beyond B1–B5". |
| C-2 | The predictive signal is concentrated at specific noise levels | H2: top-⌈K/3⌉ importance above the 95th percentile of the level-permutation null on ≥ 4/6 datasets | Say the signal is level-agnostic; no localisation claim. |
| C-3 | Intervening only at the flagged levels reduces over-estimation at lower return cost than global shrinkage (a causal, not merely correlational, link) | H3 on held-out seeds: targeted arm paired-CI reduction in e vs none, **and** a better return–over-estimation trade-off than the all-level arm, beating the random equal-size control | Keep C-1/C-2 as correlational only. |
| C-4 | The profile is a leading indicator of training collapse | H4: ΔAUROC ≥ 0.03 with CI > 0, pooled across runs | Omit C-4. |
| C-5 | The findings transfer to a second guidance mechanism | H5 (DAC-style) replicates the sign and significance of C-1/C-3 on ≥ 2 datasets | Restrict the scope statement to Diffusion-QL. |
| C-6 | Methodological: paired-noise evaluation reduces between-arm contrast variance in diffusion-policy RL | Report `var_ratio` and ρ for every paired comparison | State the result only where ρ > 0.05. This is not claimed as a contribution in itself (see `NOVELTY_DOSSIER.md` C10). |

Holm–Bonferroni correction applies across H1–H4. A claim counts only if it survives the correction.

## Explicit non-claims

- No state-of-the-art return claim. DPAD is a diagnostic. The intervention arm is a causal probe, not a proposed algorithm, unless C-3 holds with a large margin **and** Kimi approves a follow-up method study through stages 07–11.
- No claim beyond D4RL MuJoCo locomotion and the second guidance mechanism, unless further benchmarks are run.
- The synthetic bandit study (`experiments/synthetic/`) may appear only as a labelled motivating or illustrative experiment. It is never evidence for C-1 to C-5 on MuJoCo.

## Reporting obligations

- Every empirical number must trace to a raw file under `results/` indexed in `refine-logs/EVIDENCE_INDEX.md`.
- Planned, pilot, exploratory-synthetic and confirmed results must be labelled distinctly in text and tables.
- Report all datasets, η arms and seeds that were run, including failures and runs that crashed.
- Record and justify any deviation from the locked plan in `findings.md` before the result is looked at, or flag it as post hoc.

## Deviations already known at drafting time

- Training is 500k steps, against the official Diffusion-QL 2M (budget). Published Diffusion-QL scores are therefore not directly comparable; P0 uses a sanity floor, not reproduction parity.
- The primary evaluation uses a single EMA-policy sample. The official protocol (online actor, softmax over 50 candidates) is available as a robustness setting.
