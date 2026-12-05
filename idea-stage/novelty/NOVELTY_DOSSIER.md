# Stage 05 Novelty Dossier — C5, C7, C10

- **Date**: 2026-12-05
- **Producer**: Claude Code session (Anthropic model family). This is **not** the assigned Stage 05 model (`kimi-k3.1-pro`). The deviation is recorded in `findings.md`.
- **Status**: producer pre-assessment only. **This dossier contains no novelty verdict.** A verdict (PROCEED / CAUTION / ABANDON) requires a fresh Kimi 3.1 Pro reviewer session, given only this dossier, the search ledgers and the prompt in `kimi_novelty_review_prompt.md`.
- **Evidence**: `idea-stage/novelty/search_3_websearch.json` (this session; search-summary level). Earlier ledgers (`.aris/traces/novelty-check/search_1.json`, `search_2_failures.json`) exist only on the origin machine.

## NOVELTY VERDICT LIMITS

1. All new evidence is at search-summary level. No neighbour has been read at method or experiment depth in this session.
2. arXiv API, Semantic Scholar and OpenAlex were unavailable (proxy 403 here; rate limits/quota on the origin machine). Coverage of late-2026 preprints is incomplete.
3. Zero hits are not proof of novelty. An ABANDON verdict must name a paper that contains the result, and must re-verify that paper directly.
4. The C7 problem below is an **internal mechanism flaw**. No prior paper is involved. It is labelled REFORMULATE, not ABANDON.

---

## C10 — Paired-Noise Evaluation Variance Audit (PNEVA)

**Core claim (as triaged).** Pairing environment seeds and diffusion initial-noise streams across two policies reduces the variance of the between-method contrast and leaves per-policy means unchanged.

**Closest work found.**

| Paper | What it already covers |
|---|---|
| 2512.24145 *When Does Pairing Seeds Reduce Variance?* | Shows that paired seeds form a CRN estimator. The gain is set by the cross-policy outcome covariance: pairing strictly reduces variance when correlation is positive and recovers independent evaluation when correlation is near zero. |
| 2605.04732 *Using CRN for Simulation-based Planning with Rollouts* (RLJ 2026) | The naive common-seeding scheme can **increase** variance. |
| 2605.09999 Muninn; 2610.02527 CriticHack; robotics15080147 survey | Paired diffusion randomness, shared evaluation seeds and seeded reverse-noise ablations are already used as evaluation devices. |
| 2603.15757 Golden Ticket | A single fixed initial noise vector materially changes the success of a diffusion or flow policy, so denoising noise is a first-order variance source. |

**Assessment.** The generic claim is already established in prior work (2512.24145 and 2605.04732). The remaining delta is narrow:
- (a) a three-level variance decomposition (training seed / environment / denoising noise) specific to diffusion-policy RL;
- (b) the observation that pairing the denoising noise across two policies only helps when their noise-to-action maps are coupled. The triage reviewer raised the same concern about cross-sampler pairing.

This is useful methodology but unlikely to be a standalone top-journal contribution.

**Producer recommendation.** Treat this as CAUTION. Adopt C10 as the **project-wide evaluation protocol**: paired episodes, logged covariance, and a fall-back to independent evaluation when the measured correlation is ≤ 0, as 2605.04732 warns. Do not make it the paper's main contribution.

## C7 — Common-Random-Number Denoising PPO (CRN-DPPO)

**Mechanism audit (internal flaw).** In DPPO (2409.00588), the rollout samples and **stores** the whole denoising chain `(a_K, …, a_0)` under π_old. The per-step PPO ratio `π_θ(a_{k-1}|a_k,s) / π_old(a_{k-1}|a_k,s)` is evaluated on those stored latents. No fresh noise is drawn for either policy at update time, so "reuse the same denoising noise for old and current policies" means one of two things:
- it is a **no-op** (the chain is already shared);
- or it silently swaps the likelihood-ratio estimator for a pathwise, reparameterised one, as in NCDPO (2505.10482). That is a different estimator, not a CRN variance-reduction device.

The hypothesis "pairing reduces variance without changing the estimand" is therefore ill-posed as written.

**Possible reformulation (C7′).** Run K sibling rollouts per state with a shared environment randomness schedule and coupled initial noise (antithetic or quasi-Monte-Carlo), and use them for group-relative advantages in diffusion control.
- Neighbours: 2609.24144 *Luck Is Not Skill* (one environment schedule shared within a group); the NeurIPS 2026 CRN–GRPO case study; SDPO (2411.11727, shared initial noise); TreeGRPO and BranchGRPO (shared noise prefixes); FLAG (2605.30749, CRN in flow MaxEnt RL).
- Further caveat: MuJoCo locomotion is deterministic after reset, so there is little environment randomness to pair. Sibling rollouts would also need simulator state resets, which changes the algorithm class.

**Producer recommendation.** Mark the original C7 as REFORMULATE (mechanism flaw). Rate C7′ CAUTION / low priority because the 2026 LLM-RL neighbours are close and the control-domain upside is small.

## C5 — Denoising-Path Alignment Diagnostic (DPAD)

**Core claim.** In a diffusion actor-critic, the per-noise-level alignment between (i) the policy's departure from a frozen behaviour model and (ii) the critic's ascent direction predicts value-guidance failure: critic exploitation (over-estimation) on visited states, and later return collapse.

**Closest work found.**

| Paper | Relation |
|---|---|
| 2605.08202 DOSER (ICLR 2026) | Uses per-step denoising reconstruction error as an OOD indicator and separates beneficial from detrimental OOD actions. It is the closest per-step diffusion-native signal. C5 must beat it on **incremental** predictive value. |
| 2609.06882 NSPG/NSAC | Defines a Q-function on noisy latents and finds that strong guidance pushes actions off support. It is a method, not a diagnostic. |
| Q-ensemble gradient-uncertainty guidance (OpenReview 26915a1a…); DAC (2405.20555); 2610.19783 Advantage Guidance; 2509.13936 Noise-Level Guidance | Noise-level-dependent or uncertainty-weighted guidance exists. This raises risk for **C1**, not for the diagnostic itself. |
| AWM (2509.25050) | Score-matching analysis of RL objectives. It does not localise failures per noise level. |

**Assessment.** No paper found uses per-noise-level critic/behaviour alignment as a failure predictor. The triage concerns were that correlation is not causation and that a standalone diagnostic may be weak. Both can be addressed inside the design:
1. **Incremental validity.** Show that the diagnostic predicts failure beyond DOSER-style denoising error, Q-ensemble std, |Q|, and behaviour-model likelihood.
2. **Causal test-time intervention.** Without retraining, rescale the guidance component of the drift only at the noise levels the diagnostic flags. If failure is mediated there, over-estimation should fall and return should not drop. Random-level and all-level rescaling serve as controls.
3. **Leading indicator.** Test whether the alignment profile at training checkpoint *i* predicts a return drop at checkpoints *i+1…i+m*.

**Producer recommendation.** Rate C5 CAUTION → PROCEED, conditional on keeping (1)–(3) in the locked plan. Make C5 the **primary candidate** and fold C1's calibrated gating in as the intervention arm ("diagnose-then-gate"). C10 supplies the evaluation protocol.

---

## Proposed working direction (pending independent verdict)

> **Where along the denoising chain does value guidance fail?** A per-noise-level alignment diagnostic for diffusion actor-critic methods, validated by incremental prediction and a causal test-time intervention, evaluated with a paired-noise protocol.

A full draft plan is in `refine-logs/EXPERIMENT_PLAN.md` (marked DRAFT, not locked).
