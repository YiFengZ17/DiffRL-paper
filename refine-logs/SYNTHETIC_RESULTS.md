# Synthetic mechanism study — results

- **Class**: EXPLORATORY-SYNTHETIC, pre-lock, CPU only (evidence ID E-002). Not pilot evidence. Nothing here is extrapolated to MuJoCo.
- **Protocol**: `experiments/synthetic/PROTOCOL.md`, committed in `697fe62` *before* any run.
- **Code**: `experiments/synthetic/bandit.py`, `plots.py`.
- **Raw files**: `results/synthetic/summary.json`, `heldout_raw.npz`, `*_log.json`, `train_stdout.txt`, `analyze_stdout.txt`.
- **Producer**: Claude Code session, 2026-12-05. 12 agents and 3 BC models, 15k updates each, about 15 min per agent per CPU core.
- All numbers below are copied from `summary.json`. Brackets are 95 % group-bootstrap CIs.

## Verdict against the pre-registered checks

| Check | Result | Pass? |
|---|---|---|
| S1: the toy induces exploitation (mean e at η=10 minus η=0.3, held-out) | -0.0027 [-0.0049, -0.0007] | **FAIL**: higher η slightly *lowers* over-estimation |
| S2: H1 analogue, ΔAUROC (top-20 % e) | +0.044 [+0.026, +0.062]; AUROC base 0.734 → full 0.778 | numerically ≥ 0.03 with CI > 0, but **not interpretable** (S1 failed) |
| S2b: regret label | +0.004 [+0.002, +0.007]; base AUROC 0.982 (saturated) | below threshold |
| S3: localisation (calibration seed) | top-2 sum 0.0016 vs null q95 0.0017; percentile 0.93 | **FAIL** (< 0.95) |
| S4: targeted intervention lowers e | flagged levels [4, 5]; targeted λ=0: Δe +0.0002 [-0.0000, +0.0006] | **FAIL** (CI includes 0) |

**Protocol rule**: S1 failed, so the toy did not create the failure mode. S2–S4 cannot be read as evidence for or against DPAD. They are reported only for completeness.

## What happened

### Mean outcomes per run (held-out seeds)

| Run | mean e | mean regret | mean true reward |
|---|---:|---:|---:|
| eta0.3_s1 | +0.0220 | 0.1525 | 1.6657 |
| eta1_s1 | +0.0243 | 0.0662 | 1.7520 |
| eta3_s1 | +0.0235 | 0.0241 | 1.7941 |
| eta10_s1 | +0.0240 | 0.0052 | 1.8130 |
| eta0.3_s2 | +0.0027 | 0.1515 | 1.6668 |
| eta1_s2 | -0.0011 | 0.0668 | 1.7515 |
| eta3_s2 | -0.0041 | 0.0235 | 1.7947 |
| eta10_s2 | -0.0048 | 0.0056 | 1.8127 |

Raising η makes the policy **better**: regret falls monotonically by about 30× from η=0.3 to η=10, and over-estimation stays near zero. Two design features explain this:
1. The bandit has γ = 0, so the critic is a plain regression with no bootstrapping. With seeded batches it is even *identical* across η, because its target does not depend on the actor. The extrapolation-error feedback loop that drives over-estimation in offline RL is therefore absent.
2. The dataset covers the high-reward modes densely, so the regression critic is accurate there. Its gradient matches the true gradient (see A_k vs the oracle column below).

### DPAD profiles (held-out mean; levels k = 1…5, k = 5 noisiest)

| Run | A_k (critic) | oracle cos(d_k, ∇r) | log R_k |
|---|---|---|---|
| eta0.3 | +0.64 +0.54 +0.77 +0.66 -0.40 | +0.57 +0.57 +0.74 +0.65 -0.41 | -1.11 -1.35 -1.28 -1.53 -2.03 |
| eta1 | +0.24 -0.47 -0.54 -0.80 -0.83 | +0.17 -0.51 -0.57 -0.82 -0.85 | -1.15 -0.65 -0.68 -1.06 -1.71 |
| eta3 | +0.08 -0.90 -0.91 -0.88 -0.80 | +0.04 -0.91 -0.92 -0.90 -0.85 | -1.33 -0.27 -0.46 -0.99 -1.63 |
| eta10 | -0.03 -0.96 -0.90 -0.50 -0.77 | -0.06 -0.98 -0.91 -0.50 -0.84 | -1.45 -0.07 -0.43 -1.17 -1.62 |

Figures: `results/synthetic/synthetic_profiles.png`, `synthetic_intervention.png`, `synthetic_importance.png`. PDF copies are in `paper/figures/`.

### Intervention arms (held-out, paired against "none")

| Arm | Levels | Δe | Δ true reward | var ratio / ρ (pairing) |
|---|---|---|---|---|
| targeted_l0.5 | [4, 5] | +0.0001 [-0.0002, +0.0003] | -0.0033 [-0.0045, -0.0021] | 0.06 / 0.94 |
| random_l0.5 | [2, 3] | +0.0007 [+0.0001, +0.0012] | -0.0490 [-0.0535, -0.0445] | 0.28 / 0.72 |
| all_l0.5 | [1, 2, 3, 4, 5] | +0.0029 [+0.0018, +0.0039] | -0.2568 [-0.2636, -0.2499] | 0.61 / 0.41 |
| targeted_l0.0 | [4, 5] | +0.0002 [-0.0000, +0.0006] | -0.0055 [-0.0072, -0.0037] | 0.10 / 0.90 |
| random_l0.0 | [2, 3] | +0.0018 [+0.0008, +0.0027] | -0.1287 [-0.1350, -0.1221] | 0.53 / 0.48 |
| all_l0.0 | [1, 2, 3, 4, 5] | -0.0068 [-0.0085, -0.0050] | -0.4555 [-0.4632, -0.4480] | 0.90 / 0.11 |

## Lessons for the DRAFT plan (proposals for Kimi; not adopted unilaterally)

1. **A_k has a sign ambiguity.** At η ≥ 1, A_k is strongly negative at levels 2–5 (about −0.9) *while the policy is better*. The oracle alignment shows the same pattern, so this is not critic error. When the policy already sits at the critic's maximum, its departure from the behaviour model points *against* the local ascent direction evaluated at its own clean-action estimate. Negative A_k therefore does not imply failure. Two remedies:
   - (a) evaluate g_k at the behaviour model's Tweedie estimate (`grad_at="x0_beta"`, now implemented and tested);
   - (b) interpret A_k only jointly with R_k and |g_k|.
   
   The sign-agnostic H1 test is unaffected in principle. Any sign-specific claim must be re-specified before the lock.
2. **The failure must be produced, not assumed (pilot gate P1).** Scaling the Q-weight did not induce exploitation in a non-bootstrapped setting. In MuJoCo, bootstrapping is present, but P1 remains the most likely gate to fail. Options for the lock:
   - add a 10× η arm;
   - add a reduced-data arm (for example a 10 % subsample of medium-replay);
   - treat `max_q_backup = True` as a failure-inducing arm.
3. **Paired noise is highly effective when arms share the noise-to-action map.** Intervention contrasts had ρ ≈ 0.9 and a paired/independent variance ratio of about 0.1. This supports using C10 as the evaluation protocol (exploratory, synthetic).
4. **Scale-type baselines can saturate.** For the regret label, base AUROC was 0.98, leaving no room for any increment. The plan should report base AUROC and treat ΔAUROC as uninformative when base AUROC is above 0.95.
5. A second synthetic study would be informative before the pilot: a bootstrapped multi-step task, or a bandit whose data stop short of a reward cliff so that the critic extrapolates upward. It must be pre-registered anew. It is **not** a re-analysis of this one.
