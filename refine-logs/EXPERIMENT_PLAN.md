# Experiment Plan — DRAFT (not locked)

- **Status**: DRAFT for the Stage 06 → 07 handoff. Not approved; **no GPU job is authorised.**
- **Drafted**: 2026-12-05 by a Claude Code session (Anthropic family). The assigned Stage 06 owner is `kimi-k3.1-pro`. Kimi must review this draft and then lock or replace it, together with the novelty verdict (`idea-stage/novelty/`).
- **Candidate**: C5 (DPAD) as the primary study. C1-style level-selective gating is the causal intervention arm. C10 paired-noise evaluation is the evaluation protocol. C7 is parked pending reformulation.
- **Code**: `code/` (pre-approval scaffolding, CPU-tested only). See `code/README.md`.
- All numbers in this file are **planned thresholds or estimates**, not results.

## 1. Research question

In diffusion actor-critic offline RL, **at which denoising noise levels does value guidance go wrong?** We ask two things:
- Can a per-noise-level alignment profile, computed from quantities the method already has, predict critic exploitation and policy collapse better than existing per-sample signals?
- Is that predictive signal causally relevant, i.e. does intervening only at the flagged levels change the failure?

## 2. Definitions (measured per state *s*, with one fixed noise stream)

Reverse chain `a_K → … → a_0` (Diffusion-QL VP schedule, K = 5). Write `μ^π_k = μ_θ(a_k,k,s)` for the trained policy and `μ^β_k = μ_β(a_k,k,s)` for a **separately trained, frozen behaviour-cloning diffusion model** with identical architecture. Both are evaluated at the *same* latent `a_k` taken from the policy's own chain.

| Symbol | Definition | Meaning |
|---|---|---|
| `d_k` | `μ^π_k − μ^β_k` | guidance-attributable drift at level k |
| `b_k` | `μ^β_k − a_k` | behaviour drift |
| `â0_k` | Tweedie estimate `(a_k − √(1−ᾱ_k) ε_θ)/√ᾱ_k`, clipped to the action bounds | predicted clean action |
| `g_k` | `∇_a mean_i Q_i(s,a)` at `a = â0_k` | critic ascent direction |
| `A_k` | `cos(d_k, g_k)` | **alignment**: does the policy depart from behaviour in the critic's ascent direction? |
| `R_k` | `‖d_k‖ / (‖b_k‖ + 1e-6)` | **guidance dominance** |
| `C_k` | `cos(μ^π_k − a_k, b_k)` | agreement between total drift and behaviour drift |

**DPAD profile**: `φ(s) = (A_1…A_K, log R_1…log R_K, C_1…C_K)`, a 3K-dimensional vector averaged over M = 4 fixed noise streams.

The sign is not presupposed. Two mechanisms predict opposite signs of `A_k`:
- *exploitation*: the policy follows the critic gradient into a region where the critic over-estimates, so high A and high R go with failure;
- *incoherence*: the guidance drift is unrelated to the critic, so low A goes with failure.

The **primary test is sign-agnostic** (cross-validated predictive value). Sign-specific claims are secondary.

## 3. Failure labels

1. **State-level over-estimation** (primary). During evaluation episodes, `e_j = Q̂(s_j,a_j) − G_j`, where `G_j` is the observed discounted return-to-go. Only steps with `j ≤ T_end − 300` or terminal-ended episodes are kept (γ³⁰⁰ ≈ 0.049 at γ = 0.99, so the truncated tail is bounded and no bootstrap from Q̂ is needed). Binary label `y_j = 1` if `e_j / (|G_j| + 1)` lies in the top 20 % of the pooled distribution for that dataset (threshold fixed on the calibration fold).
2. **Episode-level**: D4RL-normalised return.
3. **Checkpoint-level collapse**: a drop of ≥ 10 normalised points relative to the best previous checkpoint, occurring within the next m = 3 checkpoints (checkpoints every 25k steps).

## 4. Baseline predictors (for incremental validity)

| ID | Feature | Rationale |
|---|---|---|
| B1 | DOSER-style denoising reconstruction error of the behaviour model at `(s,a_0)`, in two variants: averaged over all levels, and single-step (DOSER uses a single-step error per its abstract; the exact step is unverified) | closest neighbour (2605.08202, ICLR 2026) |
| B2 | critic disagreement `std_i Q_i(s,a_0)` (N = 2 as in Diffusion-QL; ablation N = 5) | uncertainty-weighted guidance literature |
| B3 | `|Q̂(s,a_0)|`, signed `Q̂(s,a_0)` and `‖a_0‖` | scale confounds |
| B4 | distance from `(s,a_0)` to its nearest dataset neighbour (state-normalised, 5-NN mean) | support proxy |
| B5 | `‖∇_a Q̂(s,a_0)‖` | **critic-geometry confound.** The label `e = Q̂ − G` and the profile φ both depend on the critic. Without B5 (and signed Q̂), a positive ΔAUROC could reflect critic shape rather than policy alignment. This was found in the 2026-12-05 pipeline smoke test: untrained random networks gave a spurious positive ΔAUROC. |

Predictor models are L2-logistic regression for `y`, with ridge regression for continuous `e` as a secondary analysis. **Folds are grouped by evaluation episode** (5-fold GroupKFold), and all hyper-parameters, including the L2 strength, are selected by inner CV.

## 5. Hypotheses and pre-specified tests

| ID | Hypothesis | Test | Supported if |
|---|---|---|---|
| H1 (primary) | The profile adds predictive value beyond B1–B4 | ΔAUROC = AUROC(B+φ) − AUROC(B); episode-level paired bootstrap, 2,000 resamples | ΔAUROC ≥ 0.03 and 95 % CI > 0 on ≥ 4/6 datasets and pooled |
| H2 | The signal is localised in noise level rather than uniform | per-level drop-one importance; compare against a permutation null over levels | importance of the top ⌈K/3⌉ levels exceeds the 95th percentile of the null |
| H3 (causal) | Shrinking `d_k` **only at flagged levels** reduces over-estimation with less return loss than equal-size random or all-level shrinkage | test-time drift `μ^β_k + λ d_k` for k ∈ F (λ ∈ {0.5, 0}); arms: targeted F, random \|F\|, all levels, none; C10 paired protocol | targeted arm: mean e lower than "none" (paired 95 % CI) **and** return loss smaller than the "all levels" arm at matched e-reduction |
| H4 | Leading indicator | the checkpoint-level profile mean at *i* predicts collapse at *i+1…i+3*; compared with B1–B4 at *i* | ΔAUROC ≥ 0.03, CI > 0 (pooled across runs) |
| H5 | Generality | repeat H1/H3 on a second guidance mechanism (DAC-style noise-regression target, `--loss dac_like`) | sign and significance replicate on ≥ 2 datasets |

Holm–Bonferroni correction is applied across H1–H4. The flagged set F is chosen on the calibration seeds and evaluated on held-out seeds, with no reuse.

**Negative result handling.** A clean H1 null is reported as a finding: per-level alignment carries no information beyond DOSER or ensemble signals. The paper's claims would then be downgraded rather than tuned.

## 6. Setup

- **Data**: D4RL MuJoCo via Minari: hopper, walker2d and halfcheetah, each at medium and medium-replay (6 datasets). AntMaze-umaze is an optional seventh, run only if budget remains.
- **Algorithms**: Diffusion-QL (2208.06193) re-implemented in `code/dpad/agent.py`, with K = 5, MLP 3×256, Adam 3e-4, batch 256, EMA actor, max-Q backup off for locomotion. The behaviour model uses the same diffusion network trained with BC loss only.
- **Failure variation**: a Q-loss weight grid η ∈ {0.5×, 1×, 3×} of the per-dataset Diffusion-QL default. The larger value deliberately induces exploitation so that the labels have variance. This is a declared design choice, not tuning.
- **Seeds**: 3 training seeds per (dataset, η). Calibration seed = 0, held-out seeds = 1 and 2.
- **Evaluation (C10 protocol)**: 20 episodes per checkpoint. Environment reset seeds and the denoising noise stream are derived deterministically from `(episode_id, step)` and shared across all arms that are compared. Each table reports the paired correlation ρ. If ρ ≤ 0.05, the independent-sample estimator is reported instead, following the warning in 2605.04732. Returns are aggregated with IQM and stratified bootstrap CIs.
- **Reproducibility**: each run stores its config JSON, git SHA, seed, checkpoint hashes and raw per-step evaluation records (`results/raw/<run_id>/`, gitignored but indexed in `refine-logs/EVIDENCE_INDEX.md`).

## 7. Pilot (Stage 08) and acceptance criteria (Stage 09)

**Pilot scope.**
- Datasets: hopper-medium-replay (first) and walker2d-medium-replay (second).
- η ∈ {1×, 3×}, seed 0, 200k gradient steps, checkpoints every 25k.
- One behaviour model per dataset (100k steps).
- Diagnostics plus the H3 intervention on the final checkpoint.

| Gate | Criterion | Decision |
|---|---|---|
| P0 implementation | All CPU unit tests pass. The η = 1× agent reaches ≥ 60 normalised points on hopper-medium-replay at 200k steps (sanity floor; the published 1M-step Diffusion-QL value is about 101). | Fail → debug only; no science claims. |
| P1 label variance | ≥ 10 % of kept states have `y = 1` in at least one η arm, **and** the two η arms differ in mean e (paired CI). | Fail → escalate to Kimi (the η grid needs changing). |
| P2 signal | Within-pilot grouped-CV ΔAUROC (B+φ vs B). | ≥ 0.03 with 90 % CI > 0 on ≥ 1 dataset and point estimate > 0 on both → **GO** to main. < 0.01 on both → **NO-GO**. Otherwise → **escalate (ambiguous)**. |
| P3 intervention (exploratory) | Targeted vs random-level shrink, same direction as H3 | Informational only; does not block. |

## 8. GPU budget (estimates; must be replaced by measured preflight)

`code/scripts/preflight_timing.py` measures ms/step on the target GPU. Estimates below assume about 3.5 ms per actor-critic step on an RTX 2080 Ti.

| Item | Runs | GPU-h each (est.) | Total |
|---|---:|---:|---:|
| Pilot (P0–P3), 2 datasets | 4 agents + 2 BC + diagnostics | ≈ 0.3–0.5 | ≤ 4 (cap 8) |
| Main agents: 6 datasets × 3 η × 3 seeds, 500k steps | 54 | ≈ 0.6 | ≈ 33 |
| Behaviour models: 6 × 3 seeds | 18 | ≈ 0.2 | ≈ 4 |
| Diagnostics + checkpoint profiles (H1, H2, H4) | 54 | ≈ 0.15 | ≈ 8 |
| Intervention arms (H3): 4 arms × 2 λ, paired | 36 held-out runs | ≈ 0.2 | ≈ 7 |
| H5 DAC-like replication (2 datasets × 2 η × 3 seeds) | 12 | ≈ 0.75 | ≈ 9 |
| Reserve | | | ≈ 15 |
| **Total** | | | **≈ 76 ≤ 96** |

**Job graph and wall-clock (2026-12-05).** `code/scripts/make_jobs.py` builds the dependency graph (`refine-logs/jobs_{pilot,main}.jsonl`), and `run_queue.py --dry-run` gives a list-scheduling makespan. Both use the 3.5 ms/step estimate. H5 and the reserve are excluded.

| Graph | Jobs | GPU-h | 3 GPUs × 1 proc | 3 GPUs × 2 procs (lower bound) | 4 GPUs × 1 proc |
|---|---:|---:|---:|---:|---:|
| Pilot | 16 | 3.7 | 1.4 h | 0.9 h | — |
| Main | 1195 | 65.9 | 22.0 h | 11.0 h | 16.5 h |
| Main at 2 ms/step | | 38.1 | 12.7 h | | |
| Main at 6 ms/step | | 114.4 | 38.1 h | | |

The 6 ms/step scenario would exceed the 96 GPU-h cap. If the measured preflight is above about 4.5 ms/step, reduce to 2 seeds × 3 η or 400k steps and escalate to Kimi before the main phase.

The brief's per-task pilot cap (≤ 2 GPU-h) is respected by the pilot design. Any overrun beyond 20 % on an item is logged and escalated, not absorbed silently.

## 9. Stop criteria

1. P2 NO-GO on both pilot datasets → stop C5. Report the null and return to Stage 04/05 (the C4 backup needs its own novelty check).
2. H1 is not supported on the main set → no "diagnostic" claim. Possibly write a negative or analysis note, as decided by Kimi at Stage 12.
3. The cumulative GPU-h projection exceeds 96 → stop new submissions and escalate.
4. Any implementation discrepancy against published Diffusion-QL behaviour (P0 fail after 2 debug rounds) → escalate before science runs.

## 9b. Design notes from the exploratory synthetic study (E-002; pending Kimi decision)

Details are in `refine-logs/SYNTHETIC_RESULTS.md`. The study failed its own gate S1: it induced no exploitation, so it offers no evidence for or against DPAD. It did surface three issues that must be settled **before the lock**:

1. **Sign ambiguity of A_k.** A policy at the critic's maximum shows strongly negative A_k at grad_at = x0. Decide the primary g_k: `x0`, `x0_beta` (behaviour Tweedie estimate, implemented) or both in φ. Sign-specific claims should be dropped or re-specified accordingly.
2. **Failure induction.** Add at least one failure-inducing arm to the η grid so that gate P1 has a realistic chance: 10× η, a 10 % data subsample, or `max_q_backup`. Update the budget if one is added.
3. **Baseline saturation.** Report base AUROC alongside ΔAUROC. Treat a dataset or label with base AUROC > 0.95 as uninformative for H1 rather than as a failure.

## 10. Threats and mitigations

- **Behaviour-model quality confounds d_k.** Report the BC model's held-out denoising loss. As a sensitivity analysis, recompute φ with a second BC seed and report the rank correlation of the profiles.
- **Tweedie `â0_k` is crude at high noise.** Ablate `g_k` computed at `a_k` directly versus at `â0_k`.
- **η grid creates trivial separability.** H1 is also tested *within* each η arm.
- **Label leakage.** Folds are grouped by episode; F is chosen on calibration seeds only.
- **Critic-shared label confound.** B5 and signed Q̂ are included in the baseline. As a further check, φ is recomputed with the gradients of an *independent* FQE critic (`code/scripts/fqe.py`, separate seed; `diagnose.py --grad-critic`), while the label keeps the agent's own critic. This is a 1-dataset sensitivity analysis, about 1 GPU-h from the reserve.
- **Pairing invalid across arms.** Arms share the noise-to-action map except at the modified levels, so the coupling is meaningful here. ρ is reported anyway.
