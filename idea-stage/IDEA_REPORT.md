# Idea Discovery Report

**Direction**: Generative reinforcement learning, with emphasis on diffusion policies  
**Run IDs**: `generative-diffusion-rl-20261203` / `generative-diffusion-rl-idea-20261203`  
**Date**: 2026-12-03  
**Pipeline**: research-lit → idea-creator → novelty-check → research-review → research-refine-pipeline  
**Current status** (updated 2026-12-05): independent triage complete. Stage 05 novelty dossier ready for a fresh-Kimi verdict: C5 proposed as primary, C10 as protocol only, C7 to be reformulated. No active method is locked and no experiment has been run.

> **Evidence boundary.** The 19 entries below were directly observed in successful arXiv API/abstract-page responses. Method summaries use only visible abstract, first-page, or figure-caption previews. `verify_papers.py` could not be executed because bash calls were denied, so this report does **not** claim a formal helper PASS. Except where a paper preview explicitly states a venue, publication status remains unestablished. No literature-reported number is an experimental result of this project.

## Literature Landscape

### Retrieval and verification record

- Original query: `diffusion reinforcement learning` (`.aris/traces/literature/arxiv_query_1.txt`). The original stdout/stderr files were empty and have been preserved.
- Two bounded `arxiv_fetch.py` retries were denied before process launch. A WebFetch fallback then reached the same arXiv API with HTTP 200. The API expanded the unquoted query to `all:diffusion OR all:reinforcement OR all:learning`, yielding 633,866 broad matches; consequently these hits were retained as retry evidence, not treated as a useful diffusion-RL ranking (`.aris/traces/literature/arxiv_results_1_webfetch.json`).
- Focused query: `all:"diffusion policy" AND all:"reinforcement learning"`, 171 results reported by arXiv. Both relevance order and submission-date order were sampled through 2026-12-03. A second query used `all:"diffusion model" AND all:"offline reinforcement learning"`; title/ID queries covered foundational work and the flow-matching survey.
- Local PDFs: none in `papers/`, `literature/`, or a configured paper library.
- Contributing sources: arXiv API, arXiv abstract pages, and AlphaXiv full-markdown previews. WebSearch failed with network errors; Semantic Scholar returned HTTP 429; all failures are recorded in `.aris/traces/literature/source_failures.json`.
- Candidate ledger: `.aris/verify-papers/candidate_papers.json`. Direct-source verification ledger: `.aris/verify-papers/verified_papers.json` (top-level WARN because the canonical helper was not run).

### Focused candidate-search supplement

Ten candidate hypotheses were subsequently annotated with 28 focused arXiv queries (`.aris/traces/idea-creator/targeted_search_1.json`). Nine additional records were directly verified at ID/title and abstract-preview level and are part of the candidate prior-work evidence:

| ID | Paper | Candidate relevance |
|---|---|---|
| 2410.14868 | **Diff-DAgger: Uncertainty Estimation with Diffusion Policy for Robotic Manipulation** | C2; diffusion-policy uncertainty and the multimodality/disagreement confound. |
| 2410.08315 | **Avoiding Mode Collapse in Diffusion Models Fine-Tuned with Reinforcement Learning** | C4; adjacent foundation-model RL, not direct control-policy evidence. |
| 2509.25050 | **Advantage Weighted Matching: Aligning RL with Pretraining in Diffusion Models** | C1/C4/C5/C7; advantage-weighted score/flow matching and noisy-target variance. |
| 2610.29075 | **Value-Rectified Distillation for Flow-based Offline Reinforcement Learning** | C4/C9; OOD mode averaging in distilled flow behavior policies. |
| 2310.06343 | **Boosting Continuous Control with Consistency Policy** | C9; direct consistency-policy prior work. |
| 2510.11499 | **Offline Reinforcement Learning with Generative Trajectory Policies** | C6/C9; unified diffusion/flow/consistency trajectory view. |
| 2510.10767 | **Understanding Sampler Stochasticity in Training Diffusion Models for RLHF** | C7/C10; stochastic-training/deterministic-inference mismatch. |
| 2108.13264 | **Deep Reinforcement Learning at the Edge of the Statistical Precipice** | C10 and all later experiments; statistical evaluation requirements. |
| 2603.17685 | **Flow Matching Policy Optimization with Mirror Descent and Entropy Constraints** | C4/C6; direct online flow-versus-diffusion comparison pressure. |

These supplements do not upgrade the evidence depth: no full method/experiment-section read or formal `verify_papers.py` PASS is claimed. A section-reading attempt through arXiv HTML anchors returned only the same opening preview, and a bounded foreground Python REPL request was denied before launch.

### Core papers and direct competitors

| Paper | Venue/status in collected evidence | Method/problem signal from collected preview | Key result admitted here | Relevance and verification |
|---|---|---|---|---|
| Janner et al. (2022), **Planning with Diffusion for Flexible Behavior Synthesis**, arXiv:2205.09991 | arXiv; venue not established | Diffuser iteratively denoises trajectories, unifying sampling and planning. | Not extracted; no numerical claim made. | Foundation for diffusion planning. ✅ direct arXiv + paper preview. |
| Wang, Hunt & Zhou (2022), **Diffusion Policies as an Expressive Policy Class for Offline Reinforcement Learning**, arXiv:2208.06193 | Preview states ICLR 2023 | Introduces diffusion models as an expressive offline-RL policy class to address limited policy classes under OOD approximation error. | Not extracted; no numerical claim made. | Diffusion-QL foundation and primary baseline family. ✅ direct arXiv + paper preview. |
| Ajay et al. (2022), **Is Conditional Generative Modeling all you need for Decision-Making?**, arXiv:2211.15657 | Preview states ICLR 2023 | Decision Diffuser casts decision-making as conditional generative modeling. | Not extracted; no numerical claim made. | Alternative to actor-critic formulations. ✅ direct arXiv + paper preview. |
| Chi et al. (2023), **Diffusion Policy: Visuomotor Policy Learning via Action Diffusion**, arXiv:2303.04137 | arXiv; venue not established | Conditional action denoising for visuomotor policies. | The abstract reports 15 tasks from four manipulation benchmarks; no project-independent reproduction or comparative number claimed here. | Robot-policy foundation; relevant to later online fine-tuning work. ✅ direct arXiv + paper preview. |
| Kang et al. (2023), **Efficient Diffusion Policies for Offline Reinforcement Learning**, arXiv:2305.20081 | arXiv; venue not established | Targets long-chain training cost and incompatibility with maximum-likelihood RL methods. Exact mechanism still needs full-text reading. | Not extracted. | Efficiency competitor; prevents claiming generic acceleration as novel. ✅ direct arXiv + abstract preview. |
| Zhang et al. (2024), **Entropy-regularized Diffusion Policy with Q-Ensembles for Offline Reinforcement Learning**, arXiv:2402.04080 | arXiv; venue not established | Uses entropy regularization and Q-ensembles to address OOD Q overestimation; mean-reverting SDE policy. | Not extracted. | Direct competitor for uncertainty-aware or entropy-based ideas. ✅ direct arXiv + abstract preview. |
| Chen, Wang & Zhou (2024), **Diffusion Policies Creating a Trust Region for Offline Reinforcement Learning**, arXiv:2405.19690 | arXiv; venue not established | DTQL uses a dual-policy design with a diffusion behavior/trust-region component while addressing iterative sampling cost. | Not extracted. | Direct competitor for behavior-support and trust-region mechanisms. ✅ direct arXiv + abstract preview. |
| Ren et al. (2024), **Diffusion Policy Policy Optimization**, arXiv:2409.00588 | arXiv; venue not established | DPPO provides a policy-gradient framework and practices for diffusion-policy fine-tuning in continuous control and robotics. | Not extracted. | Central online fine-tuning baseline; CHORD explicitly builds on its denoising-chain MDP view. ✅ direct arXiv + abstract preview. |
| Ma et al. (2025), **Efficient Online Reinforcement Learning for Diffusion Policy**, arXiv:2502.00361 | arXiv; venue not established | Reweighted Score Matching reweights denoising score matching to avoid target-policy samples and backpropagation through the full diffusion process. | Not extracted. | Direct competitor for efficient online diffusion RL. ✅ direct arXiv + abstract preview. |
| Dong, Cheng & Zhang (2025), **Maximum Entropy Reinforcement Learning with Diffusion Policy**, arXiv:2502.11612 | arXiv; venue not established | MaxEntDP replaces unimodal Gaussian policies with multimodal diffusion policies in maximum-entropy RL. | Not extracted. | Occupies generic entropy/exploration motivation; a new idea needs a sharper failure mode. ✅ direct arXiv + abstract preview. |
| Sun et al. (2025), **Score-Based Diffusion Policy Compatible with Reinforcement Learning via Optimal Transport**, arXiv:2502.12631 | arXiv; venue not established | OTPR uses Q as transport cost and treats the policy as an optimal-transport map for online fine-tuning under distribution shift. | Not extracted. | Direct competitor for transport-based policy improvement. ✅ direct arXiv + abstract preview. |
| Wagenmaker et al. (2025), **Steering Your Diffusion Policy with Latent Space Reinforcement Learning**, arXiv:2506.15799 | arXiv; venue not established | Applies latent-space RL to demonstration-trained diffusion policies to reduce reliance on new demonstrations. | Not extracted. | Direct competitor for latent/noise-space fine-tuning. ✅ direct arXiv + abstract preview. |
| Yu et al. (2025), **D3P: Dynamic Denoising Diffusion Policy via Reinforcement Learning**, arXiv:2508.06804 | arXiv; venue not established | A lightweight adaptor chooses noise-level strides, allocating more denoising steps to critical actions. | Figure preview reports a speed-up, but this report does not use the number as a validated comparative claim. | Direct competitor for adaptive denoising computation. ✅ direct arXiv + first-page preview. |
| Xiao et al. (2026), **CausalGDP: Causality-Guided Diffusion Policies for Reinforcement Learning**, arXiv:2602.09207 | arXiv; venue not established | Explicitly targets causal relationships among states, actions and rewards rather than only statistical associations. | Not extracted. | Blocks an undifferentiated “causal diffusion RL” claim. ✅ direct arXiv + abstract preview. |
| Dong et al. (2026), **Diffusion Policy with Behavioral Advantage Correction for Offline Reinforcement Learning**, arXiv:2608.02332 | arXiv; venue not established | BAC-PE uses behavior-policy Q to correct learned-policy evaluation, targeting both over-pessimism and overestimation. | Not extracted. | Direct competitor for behavior-advantage/value-correction ideas. ✅ direct arXiv + abstract preview. |
| Nahim, Khan & Ju (2026), **A Survey of Flow Matching in Reinforcement Learning**, arXiv:2610.16275 | Preview states TMLR 06/2026 | Surveys deterministic probability transport for multimodal RL policies and contrasts it with stochastic diffusion denoising. | Survey; no numerical claim extracted. | Required neighboring generative-RL family and source of additional baselines/open problems. ✅ direct arXiv + abstract preview. |
| Liang et al. (2026), **Efficient Diffusion Policy Fine Tuning with Latent Noise Representation Bridging**, arXiv:2611.07275 | arXiv; venue not established | Targets “noise aliasing” in initial-noise fine-tuning through a Latent Noise Linear MDP construction. | Not extracted. | Very recent direct competitor for noise-space value/fine-tuning ideas. ✅ direct arXiv + abstract preview. |
| An & Zhou (2026), **DPDP: Diffusion Policy-Steered Diffusion Planner for Offline Reinforcement Learning**, arXiv:2611.10993 | arXiv; venue not established | Combines a value-aware diffusion policy with a long-horizon diffusion planner at planner execution. | Not extracted. | Direct competitor for policy–planner combinations. ✅ direct arXiv + abstract preview. |
| Liu et al. (2026), **CHORD: Rollout-Free Off-Policy Replay of the Denoising Chain for Sample-Efficient Diffusion-Policy Reinforcement Learning**, arXiv:2612.02746 | arXiv; venue not established | Collected abstract/figure previews indicate cached denoising-chain replay, behavior log-probabilities, critic rebaselining and empirical-KL-gated update passes. | Full-text results not yet read; no performance number admitted. | Very recent direct competitor for off-policy denoising-chain replay and KL-gated updates. ✅ direct arXiv + abstract/figure preview. |

### Synthesis: established themes

1. **Policy expressiveness is no longer the gap by itself.** Diffusion-QL, Decision Diffuser, Diffusion Policy and the flow-matching survey establish expressive generative policies/planners as a broad family. A contribution that merely replaces a Gaussian policy with diffusion or flow matching would not be novel.
2. **Offline distribution shift is heavily studied through value and behavior constraints.** Q-ensembles/entropy regularization, DTQL trust regions and BAC-PE already address OOD evaluation, pessimism and behavior support from different angles. A new method must specify a failure not covered by these mechanisms and compare against them under matched protocols.
3. **Online fine-tuning efficiency is a crowded and fast-moving direction.** DPPO, RSM, OTPR, latent-space RL, latent-noise bridging and CHORD cover policy gradients, score-matching reformulation, transport, latent optimization and denoising-chain replay. Generic claims such as “avoid backpropagation through denoising” or “reuse denoising chains off-policy” are already occupied.
4. **Denoising is an object of adaptive computation, not a fixed black box.** D3P allocates step counts by action criticality, while CHORD gates replay passes by empirical KL. Any adaptive-step or KL-control proposal needs direct differentiation from both.
5. **Planning and policy learning are converging.** Diffuser and Decision Diffuser established trajectory generation; DPDP explicitly couples a policy and planner. A policy–planner stacking contribution without a new mechanism would be insufficient.

### Hypotheses about gaps — not novelty findings

The following are search directives for Phase 2/3, **not claims that no prior work exists**:

- **Calibrating value guidance along the denoising path.** Existing work addresses OOD Q-values and adaptive step counts, but the collected previews do not yet establish whether per-noise-level reliability of value guidance is explicitly estimated and controlled. Search must include score-norm, denoising disagreement, uncertainty calibration, and noise-conditional critic guidance.
- **Failure-aware data/support diagnostics without assuming a single OOD scalar.** Q-ensembles, trust regions and behavior advantage correction suggest that “more pessimism” is not universally correct. A testable idea could distinguish overestimation from excessive conservatism across data qualities, but BAC-PE is a close competitor and requires full reading first.
- **Cross-family, budget-matched generative RL evaluation.** Flow matching and diffusion differ in sampling dynamics; a method or evaluation contribution must equate training iterations, denoising/function-evaluation budget, environment interactions and tuning compute. This is a protocol requirement, not yet a sufficient standalone paper contribution.
- **Denoising-chain replay validity under nonstationary critics.** CHORD makes this direction very recent and direct. Any replay-based candidate must first show what failure remains after behavior log-probability correction, rebaselining and KL gating.

### Literature-stage limitations and required follow-up

- The canonical deterministic `verify_papers.py` check has not run; direct arXiv verification is available, but the formal helper gate remains open.
- Most method summaries are abstract-level. Before novelty adjudication, the closest 5–8 competitors must be read at method/experiment-section depth, especially CHORD, D3P, BAC-PE, DTQL, Q-ensembles, RSM and latent-noise bridging.
- Venue and citation-count coverage is incomplete because Semantic Scholar was rate-limited. No “SOTA”, “first”, or peer-review claim should be made from this table alone.
- No pilot has been run and no experiment ID exists. Ranking ideas by empirical signal remains a future step and must use the authorized queue only.

## Ranked Ideas

**Status: INDEPENDENTLY TRIAGED — novelty assessment is now limited to C5, C7 and C10.** A fresh stateless Kimi 3.1 Pro reviewer session returned a complete ranking on 2026-12-04. Producer and reviewer are both `kimi-k3.1-pro`; the project explicitly accepts this same-family review when performed in a separate session with only the review packet. Raw identity-bearing reply: `.aris/traces/idea-creator/triage_11_response.md`; method metadata: `triage_11.meta.json`. This is substantive independent triage, not novelty or pilot approval.

**Reviewer ranking**: C10 → C7 → C5 → C2 → C4 → C1 → C6 → C8 → C3 → C9.  
**Selected for focused novelty checks**: C5, C7, C10.  
**High-upside backup**: C4 (not in the selected three and not silently promoted).

| Candidate | Rank | Reviewer’s strongest concern | Information value |
|---|---:|---|---|
| C10 | 1 | Requires existing models and may be methodology-only; cross-sampler pairing can be meaningless. | High |
| C7 | 2 | Generic CRN is not automatically novel in RL; shared noise may alter exploration. | High |
| C5 | 3 | Correlation is not causation and a standalone diagnostic may be weak. | High |
| C2 | 4 | Disagreement may measure multimodality rather than OOD. | Medium |
| C4 | 5 | AWM and related work may subsume relative-advantage weighting. | Medium |
| C1 | 6 | Residual confounding and AWM proximity; calibration may not improve return. | Medium |
| C6 | 7 | Existing flow comparisons and architecture-matching bias. | Medium |
| C8 | 8 | Reviewer judges BAC-PE coverage potentially fatal. | Low |
| C3 | 9 | CHORD already contains several core replay components. | Low |
| C9 | 10 | Consistency-distillation overlap and two-stage budget risk; reviewer judges prior coverage potentially fatal. | Low |

The reviewer’s cheapest discriminating tests are: C10 paired versus independent evaluation contrasts using two existing policies; C7 fixed-state paired gradient mean/variance comparison followed by an H=4 short run; C5 per-step cosine measurements on in-support and shifted slices of an existing baseline. All remain plans.

The original candidate annotations follow; candidate IDs are stable and the section order is not the reviewer ranking.

### C1 — Noise-Calibrated Value Guidance (NCVG)
- **Method**: Hold out a behavior-data calibration fold; bin critic residuals by denoising noise level; convert binwise reliability into bounded guidance weights; train an otherwise unchanged diffusion Q-policy.
- **Falsifiable hypothesis**: Value gradients have noise-level-dependent reliability, and calibrated weights improve both calibration and return without a critic ensemble.
- **MVE**: One D4RL state-based medium-replay task, one seed, four bins, fixed small update budget. Planned positive requires >10% calibration-error and >5% return improvement; negative/null regions are predeclared in the JSON. All numbers here are **planned thresholds**, not results.
- **Closest work / risk**: Q-ensembles (2402.04080), D3P (2508.06804), AWM (2509.25050). Four narrow queries returned zero, which is not a novelty finding. **Risk: MEDIUM; effort: 1–2 weeks; pilot target ≤2 GPU h after preflight.**
- **Why either answer matters**: It tests a shared value-guidance assumption cheaply; a null result identifies where noise calibration is unnecessary.

### C2 — Denoising-Disagreement Support Gate (DDSG)
- **Method**: Run two chains from different initial noises per state; measure per-noise-bin action disagreement; shrink value guidance on high-disagreement states without changing the critic.
- **Falsifiable hypothesis**: Disagreement carries an OOD signal complementary to critic ensembles, but multimodal disagreement may instead be legitimate diversity.
- **MVE**: Shifted-action AUROC plus a one-seed D4RL control pilot. Positive requires AUROC >0.7 and no >5% return loss; detection without a control effect is null, not success.
- **Closest work / risk**: Diff-DAgger (2410.14868) is a close uncertainty method in robot-gated DAgger; Q-ensembles and DTQL address support differently. **Risk: HIGH; effort: 1–2 weeks; ≤2 GPU h target.**
- **Why either answer matters**: It directly tests whether diffusion-native disagreement measures support or multimodality.

### C3 — Per-Step Replay Ratio Weighting (PSRR)
- **Method**: Cache denoising chains; calculate old/current log-probability ratios at every denoising step; normalize and clip those per-step weights for PPO replay rather than relying only on chain-level KL gating.
- **Falsifiable hypothesis**: Chain-level KL leaves per-step drift, while ratio weighting reduces replay-gradient variance under a nonstationary critic.
- **MVE**: One small online task, H=4, ≤50k interactions, one seed. Positive requires ≥30% lower paired gradient variance and better return AUC; <10% reduction or instability is negative.
- **Closest work / risk**: CHORD (2612.02746) is a direct novelty threat with behavior log-probabilities, rebaselining and empirical-KL gating. **Risk: HIGH; effort: 2–4 weeks; ≤2 GPU h only if baseline preflight fits.**
- **Why either answer matters**: It isolates whether replay correction is already sufficient or still fails at identifiable denoising steps.

### C4 — Mode-Preserving Relative Advantage Guidance (MPRAG)
- **Method**: Sample K=4 denoised actions per state; convert Q-values to within-state centered ranks/softmax relative advantages; use only relative weights in score matching.
- **Falsifiable hypothesis**: Removing absolute critic scale across states reduces OOD mode averaging while retaining useful behavior modes.
- **MVE**: One multimodal offline task, one seed, matched updates. Positive requires >5% normalized-return improvement without reduced behavior-mode coverage; mode-coverage loss is negative.
- **Closest work / risk**: AWM (2509.25050), Value-Rectified Distillation (2610.29075), diffusion-RL mode-collapse work (2410.08315), and Flow Matching Policy Optimization (2603.17685). **Risk: MEDIUM; effort: 2–3 weeks; ≤2 GPU h target.**
- **Why either answer matters**: It tests whether critic normalization alone, rather than a new architecture, controls harmful mode collapse.

### C5 — Denoising-Path Alignment Diagnostic (DPAD)
- **Method**: Instrument a trained diffusion Q-policy and log cosine alignment among denoising update, behavior-score direction and critic gradient at every step; evaluate whether the profile predicts held-out failures without modifying the policy.
- **Falsifiable hypothesis**: Intermediate-noise misalignment is a leading indicator of value-guidance failure.
- **MVE**: One trained baseline, in-support and shifted-action slices, inference-only analysis. Positive requires alignment–failure rank correlation >0.5 on both slices; near-zero/opposite correlation is negative.
- **Closest work / risk**: AWM’s score-matching analysis and D3P’s step adaptation. **Risk: MEDIUM; effort: days to one week; ≤1 GPU h with baseline reuse, ≤2 GPU h including baseline training.**
- **Why either answer matters**: It can validate or falsify the premise behind C1 before committing to a larger method study.

### C6 — NFE-Matched Diffusion–Flow Comparison (NMFD)
- **Method**: Train diffusion and flow policies with matched networks, data, optimizer updates and NFE; compare NFE=1/2/4 and stochastic/deterministic sampling with paired evaluation noise.
- **Falsifiable hypothesis**: Some claimed flow-versus-diffusion advantages disappear or reverse under matched compute and evaluation randomness.
- **MVE**: One state-based offline task, one seed per family, reduced updates. A reproducible NFE-by-family interaction and a clear equivalence result are both informative; domination at every NFE rejects the interaction hypothesis.
- **Closest work / risk**: Flow-matching RL survey (2610.16275), Generative Trajectory Policies (2510.11499), Flow Matching Policy Optimization (2603.17685); 29 flow-offline hits show a crowded family. **Risk: MEDIUM; effort: 1–2 weeks; ≤2 GPU h target.**
- **Why either answer matters**: It establishes whether family comparisons survive a fair protocol and supplies reliable project baselines.

### C7 — Common-Random-Number Denoising PPO (CRN-DPPO)
- **Method**: Reuse the same initial noises and denoising seeds for old and current policies when estimating PPO ratios/gradients; compare against independent draws with identical environment/update budgets.
- **Falsifiable hypothesis**: Pairing cancels shared denoising randomness and reduces policy-gradient variance without changing the estimand.
- **MVE**: One small online task, H=4, ≤50k interactions, one seed. Positive requires ≥30% lower paired gradient variance with no material bias/return degradation; <10% reduction or bias is negative.
- **Closest work / risk**: DPPO, CHORD, AWM’s noisy-target variance analysis and sampler-stochasticity RLHF analysis (2510.10767). Exact CRN/gradient-variance queries returned zero, not proof of novelty. **Risk: MEDIUM; effort: 1–2 weeks; ≤2 GPU h target.**
- **Why either answer matters**: The mechanism is a simple reusable primitive, and a null result bounds the role of denoising randomness in optimization variance.

### C8 — Support-Conditional Pessimism Sign (SCPS)
- **Method**: Estimate behavior-Q minus learned-policy-Q on a held-out fold; use its sign to select one dataset-level value-correction direction instead of always increasing pessimism.
- **Falsifiable hypothesis**: Mixed-quality data include regimes where standard pessimism is excessive, and sign calibration outperforms a fixed direction.
- **MVE**: Two data-quality slices, one seed, fixed calibration split. Positive requires agreement with held-out oracle sign and return gains on both; unstable sign or no gain is negative/null as predeclared.
- **Closest work / risk**: BAC-PE (2608.02332) is a direct overlap threat; Q-ensembles and DTQL are alternatives. **Risk: HIGH; effort: 1–2 weeks; ≤2 GPU h target.**
- **Why either answer matters**: It tests whether pessimism itself needs calibration or whether a uniform correction is adequate.

### C9 — Consistency-Distilled RL Fine-Tuning (CDRL)
- **Method**: Distill a diffusion teacher into a one-step consistency student; fine-tune with the same value-weighted objective; compare NFE=1 student with NFE=4 teacher for return, mode coverage and latency.
- **Falsifiable hypothesis**: One-step distillation can preserve enough multimodal behavior for value improvement while removing most sampling cost.
- **MVE**: One D4RL task, one seed, small teacher/student budgets. Positive permits ≤5% return loss, preserved mode coverage and meaningful latency gain; **skip if preflight exceeds 2 GPU h**.
- **Closest work / risk**: Consistency Policy (2310.06343), Generative Trajectory Policies (2510.11499), Value-Rectified Distillation (2610.29075); queries returned 29 consistency-policy RL and 4 consistency-model offline-RL hits. **Risk: HIGH; effort: 2–3 weeks.**
- **Why either answer matters**: A negative result clarifies whether one-step students lose the multimodality required for offline value improvement.

### C10 — Paired-Noise Evaluation Variance Audit (PNEVA)
- **Method**: Evaluate two policies with identical environment seeds and diffusion initial-noise sequences; compare paired and independent protocols; decompose environment, training-seed and denoising variance and measure ranking stability.
- **Falsifiable hypothesis**: Pairing reduces between-method contrast variance without changing per-policy means.
- **MVE**: Reuse two trained variants, 100 paired and 100 independent episodes, no new training. Positive requires ≥30% lower contrast variance and unchanged means; <10% reduction or mean changes beyond equivalence is negative.
- **Closest work / risk**: Statistical-precipice RL evaluation (2108.13264) and sampler-stochasticity analysis (2510.10767); broad diffusion evaluation queries have not established the exact protocol. **Risk: LOW; effort: days; ≤1 GPU h after models exist.**
- **Why either answer matters**: It can prevent false rankings throughout this project, while a null result justifies independent evaluation.

### Mechanical feasibility and dedup record

- **10 generated → 10 retained for external triage → 0 piloted → 0 recommended.** No objective candidate requires >1 week of GPU time for its proposed pilot or an unavailable private dataset.
- C1/C2 use different signals; C5 is diagnostic rather than C1’s method; C7 concerns training-time pairing whereas C10 concerns evaluation-time pairing; C4/C9 share a multimodality motivation but not the same hypothesis or mechanism.
- All MVEs remain conditional on implementation-specific timing preflight, authorized GPU registration and the mandated `aris-automation submit` interface. There is no experiment ID and no GPU-hour consumption.

## Novelty Verification

**Status: search advanced on 2026-12-05; no independent verdict yet.** Earlier partial ledger: `.aris/traces/novelty-check/search_1.json` (origin machine only). New ledger, tracked in git: `idea-stage/novelty/search_3_websearch.json` (10 WebSearch queries, search-summary level). Producer pre-assessment and verdict limits: `idea-stage/novelty/NOVELTY_DOSSIER.md`. Prompt for the fresh reviewer: `idea-stage/novelty/kimi_novelty_review_prompt.md`.

The 2026-12-05 work was produced by a Claude Code session, not the assigned `kimi-k3.1-pro`. The deviation is recorded in `findings.md`. Nothing below is a verdict.

| Candidate | Closest new evidence | Producer pre-assessment (not a verdict) |
|---|---|---|
| C10 | 2512.24145 (paired seeds = CRN; gain set by covariance); 2605.04732 (naive CRN can raise variance); Muninn, CriticHack and Golden Ticket already pair or fix diffusion noise | CAUTION. The generic claim is known. Use as the **project evaluation protocol** rather than as the contribution. |
| C7 | DPPO evaluates ratios on the **stored** denoising chain, so old/current CRN is a no-op or an estimator change. Neighbours of the reformulation: 2609.24144, the NeurIPS 2026 CRN–GRPO case study, SDPO, TreeGRPO/BranchGRPO, FLAG | **REFORMULATE** (internal mechanism flaw, not prior work). C7′ is CAUTION / low priority. |
| C5 | DOSER 2605.08202 (per-step denoising error as an OOD signal) is closest; NSPG 2609.06882; Q-ensemble gradient-uncertainty guidance; DAC. No per-noise-level alignment failure predictor found | CAUTION → PROCEED if it shows incremental validity over DOSER-style error, a causal test-time intervention and leading-indicator evidence. Proposed **primary**, with C1-style gating as the intervention arm. |

Earlier observations (2026-12-04) still stand. C7's OSCC neighbour (2609.33543) concerns imperfect-information coupling. Zero-hit queries are not novelty evidence.

## External Critical Review

_Pending Phase 4. No independent acceptance receipt exists._

## Refined Proposal

_Pending Phase 4.5._

## Next Steps

1. Run the fresh Kimi 3.1 Pro novelty review using `idea-stage/novelty/kimi_novelty_review_prompt.md`. Save the raw reply and the reviewer identity.
2. If C5 is selected, have Kimi review and then lock the DRAFT plan in `refine-logs/EXPERIMENT_PLAN.md`, together with the research contract `idea-stage/docs/research_contract.md`. This is the Stage 06 to 07 handoff.
3. Pre-approval implementation scaffolding is in `code/` (CPU unit tests only; no training run). Do not submit GPU jobs before the plan is locked.
4. On the origin machine, re-verify the key neighbours at method depth: DOSER, NSPG, 2512.24145, 2605.04732, 2609.24144. Also identify C5's second failure-prediction hit from `search_1.json`.
