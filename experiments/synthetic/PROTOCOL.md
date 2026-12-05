# Synthetic mechanism study — pre-registered protocol (written before any run)

- **Date**: 2026-12-05. Written and committed to this file *before* the first training run.
- **Producer**: Claude Code session. Classification: **exploratory synthetic check, pre-lock**.
- **Status of the evidence**: this is *not* Stage-08 pilot evidence and *not* MuJoCo evidence. It answers one feasibility question: in a setting where the true reward is known, does the DPAD analysis pipeline detect, localise and causally test value-guidance failure? It also re-checks the critic-sharing confound.
- **Compute**: CPU only (4 cores, torch 1 thread per process). No GPU.

## Environment: offline contextual bandit with known reward (γ = 0)

- State `s ~ U[-1, 1]` (1-D). Action `a ∈ [-1, 1]^2`.
- True reward:
  `r(s,a) = 1 + 1.0·exp(-|a-c1(s)|²/(2·0.15²)) + 0.7·exp(-|a-c2(s)|²/(2·0.15²)) - 0.5·|a|²`,
  with `c1(s) = (-0.5, 0.6s)` and `c2(s) = (0.5, -0.6s)`.
- Behaviour policy: 45 % `N(c1(s), 0.12²I)`, 45 % `N(c2(s), 0.12²I)`, 10 % `N(0, 0.5²I)`, clipped to the box.
- Observed reward = `r + N(0, 0.3²)`. N = 10,000 transitions; dataset seed 0, shared by all runs.
- The sparse wide component creates thinly covered regions where a regression critic can over-estimate.

## Runs

- Diffusion-QL as implemented in `code/dpad/agent.py`: K = 5, hidden 256, batch 256, 15,000 updates, `not_done = 0` (bandit), all other settings at their defaults.
- η ∈ {0.3, 1, 3, 10}, crossed with training seeds {0, 1, 2}: 12 agents.
- One BC behaviour model per seed (15,000 updates): 3 models.
- Seed 0 is used for **calibration** (the label threshold and the flagged levels). Seeds 1 and 2 are **held-out test** seeds.

## Measurement

- 200 evaluation states, evenly spaced in [-1, 1], with 5 evaluation draws each. Evaluation noise streams are fixed by `(state id, draw)` and shared by every arm (C10 protocol).
- The DPAD profile φ is computed with M = 4 diagnostic noise streams, independent of the evaluation noise.
- Labels:
  - `e = Q̂(s,a0) - r(s,a0)`, exact over-estimation;
  - `regret = r*(s) - r(s,a0)`, where `r*(s)` is the maximum on a 201×201 action grid.
- Baselines: B1 behaviour denoising error, B2 critic std, B3 |Q̂| / signed Q̂ / |a0|, B4 5-NN distance to the dataset, B5 |∇_a Q̂|.
- Binary label: `e` in the top 20 % (threshold fixed on seed 0 and pooled over η).

## Pre-registered checks and thresholds

| ID | Check | Pass criterion |
|---|---|---|
| S1 | The toy induces exploitation | mean `e` at η = 10 > mean `e` at η = 0.3 on held-out seeds (paired by state and draw; 95 % CI of the difference > 0) |
| S2 | H1 analogue | pooled held-out ΔAUROC(B+φ vs B) ≥ 0.03 with 95 % group-bootstrap CI > 0 (groups = run × state) |
| S2b | Same, with the regret label (top 20 % regret) | reported regardless of outcome |
| S3 | H2 analogue (localisation) | top-⌈K/3⌉ drop-one importance above the 95th percentile of the level-permutation null (computed on seed 0, n_perm = 100) |
| S4 | H3 analogue (causal) | on held-out seeds, the targeted arm (λ = 0, flagged levels from seed 0) lowers mean `e` vs "none" (paired 95 % CI < 0). Random and all-level arms are reported alongside, with the true-reward change for every arm |

**Interpretation rules.**
- If S1 fails, the toy does not create the failure mode, so S2–S4 cannot be interpreted.
- If S2 fails while S1 passes, that is negative feasibility evidence for C5 and is reported to Kimi as such.
- Nothing from this toy is extrapolated to MuJoCo.
