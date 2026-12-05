# Append-only Findings Log

## 2026-12-03 — Initialization

- Created isolated project and initialized run `generative-diffusion-rl-20261203`.
- Hardware witness: 4 idle RTX 2080 Ti GPUs, 11GB VRAM each; 277GB free disk; Python 3.13.13.
- No system `pdflatex` found on PATH; paper build toolchain will be installed or replaced with a recorded working alternative.
- Initial sandbox shell failed because Linux user namespaces were unavailable; reran environment inspection with sandbox disabled. No project data were affected.

## 2026-12-03 — Literature recovery checkpoint

- Confirmed that the prior `research-lit` state was interrupted: the saved query was `diffusion reinforcement learning`, and both original result/error files were empty.
- Two bounded helper retries were denied before launch; WebFetch subsequently reached the arXiv API. The unquoted query expands to a broad OR search (633,866 reported matches), so focused quoted Boolean queries replaced it for synthesis while the original retry evidence was retained.
- Built a 19-paper direct-source ledger spanning foundational diffusion policies/planners and 2025–2026 competitors (DPPO, RSM, D3P, CausalGDP, BAC-PE, latent-noise bridging, DPDP, CHORD, and a flow-matching RL survey). Evidence: `.aris/verify-papers/verified_papers.json`.
- Wrote the canonical literature landscape to `idea-stage/IDEA_REPORT.md`. No method is selected and no empirical result exists.
- WebSearch failed, Semantic Scholar was rate-limited, and the formal `verify_papers.py` helper was not run because shell execution was denied. A literature-audit LlmReview request timed out on the configured Ark API; it yields no review or acceptance evidence.
- No experiments were submitted or run; processed experiment IDs remain empty. Next: close abstract-level reading gaps, generate candidates, and perform focused novelty checks before any pilot.

## 2026-12-03 — Unranked candidate-pool checkpoint

- Added 28 focused arXiv queries and nine additional directly observed papers, including Diff-DAgger, AWM, Value-Rectified Distillation, Consistency Policy, Generative Trajectory Policies, sampler-stochasticity analysis, statistical-precipice evaluation, and Flow Matching Policy Optimization. Evidence: `.aris/traces/idea-creator/targeted_search_1.json`.
- Generated ten annotated candidates (C1–C10) with explicit mechanisms, falsifiable hypotheses, prior-work risks, so-what notes and planned positive/negative/null MVE criteria. Mechanical dedup/objective gates retained all ten for external triage; IDs are not rankings and no pilot is approved. Evidence: `.aris/traces/idea-creator/candidate_pool_1.json` and `idea-stage/IDEA_REPORT.md#ranked-ideas`.
- The authorized Ark brainstorm failed with HTTP 429 AccountQuotaExceeded (reported reset 2026-12-03 18:43:41 +0800). No external triage, novelty, research-review or acceptance receipt exists; DeepSeek fallback remains disabled.
- Full method/experiment-section reading is still incomplete: HTML anchors exposed only opening previews and a bounded Python REPL retrieval was denied before launch. Formal helper/run-state PASS is still absent.
- Queue and processed experiment IDs remain empty; GPU-hours remain zero. Next: external triage of the full pool, then focused novelty checks only for reviewer-selected candidates.

## 2026-12-03 — External-review blockage

- Resumed from the candidate-pool checkpoint and attempted the required cross-model triage twice using the original authorized Ark interface. The full and compressed requests both timed out; neither returned a reviewer identity or review content.
- Saved both prompts and error metadata under `.aris/traces/idea-creator/triage_{1,2}_*`. These failures cannot be used as triage, novelty, research-review or acceptance evidence.
- All ten candidates remain unranked, no active idea was selected, and no novelty/pilot stage was entered. No alternative model/backend or paid DeepSeek fallback was enabled.
- Recovery condition: restore the original Ark review service, rerun the saved triage prompt, and record a complete identity-bearing response before selecting candidates. Queue and processed experiment IDs remain empty; GPU-hours remain zero.

## 2026-12-03 — Reviewer credential/configuration blocker

- A new retry of the saved compressed triage input failed with `GLM_API_KEY not set` for the configured `glm-5.3` reviewer. This is a configuration/credential blocker rather than a successful review or a recovered temporary timeout.
- The retry input is preserved at `.aris/traces/idea-creator/triage_2_prompt.md`, with error metadata in `triage_3.meta.json`. No credential was read or disclosed and no global configuration was changed.
- A user/administrator must restore the original authorized reviewer configuration outside the project. Candidates remain unranked, no active idea exists, no DeepSeek fallback was enabled, and queue/GPU usage remain empty/zero.

## 2026-12-04 — Fresh-Kimi triage retry pending

- Under the updated project rule allowing a fresh Kimi 3.1 Pro reviewer session, a stateless LlmReview call with only the review packet timed out at the configured Ark endpoint. A separate Agent route was denied before launch and produced no review.
- Retry input: `.aris/traces/idea-creator/triage_4_prompt.md`; current failure metadata: `triage_5.meta.json`. No reviewer identity/content or candidate selection exists.
- The scheduler should retry in a fresh Kimi reviewer session. Candidates remain unranked, no GPU job was submitted, and processed experiment IDs remain empty.

## 2026-12-04 — Independent triage completed; novelty search opened

- A fresh stateless Kimi 3.1 Pro reviewer session returned a substantive all-candidate triage. Actual producer and reviewer models are both `kimi-k3.1-pro`; the project explicitly accepts this same-family separate-session method. Raw reply: `.aris/traces/idea-creator/triage_11_response.md`.
- Ranking: C10, C7, C5, C2, C4, C1, C6, C8, C3, C9. C5/C7/C10 were selected for novelty assessment; C4 is high-upside backup only. This is not novelty/pilot acceptance.
- Partial novelty searches are recorded in `.aris/traces/novelty-check/search_1.json`. C7’s closest new general CRN hit is OSCC (2609.33543), whose abstract concerns coupled counterfactual rollouts in imperfect-information learning, not the exact diffusion-PPO denoising-noise pairing.
- WebSearch remained unavailable and several arXiv aliases were rate-limited after parallel requests. No novelty verdict exists; pending queries must be retried sequentially. Queue and processed experiment IDs remain empty; GPU-hours remain zero.

## 2026-12-05 — Stage 05 search advanced; C7 mechanism flaw; DRAFT plan and code scaffold

- **Producer deviation.** This session's work was produced by a Claude Code session (Anthropic model family). The assigned models are `kimi-k3.1-pro` (Stages 05–06) and DeepSeek V4.1 Flash (Stage 07). None of the outputs below is a review, verdict or acceptance receipt. All of them must pass through the assigned owners.
- **Search environment.** arXiv API, Semantic Scholar and download.pytorch.org returned proxy 403 in this container. WebSearch worked, so 10 queries were logged in `idea-stage/novelty/search_3_websearch.json`. The evidence is at search-summary level, below abstract level.
- **C10.** Paired-seed / CRN evaluation is already established: 2512.24145 shows the gain is governed by cross-policy covariance; 2605.04732 (RLJ 2026) shows naive CRN can increase variance. Fixed or paired diffusion noise also appears in Muninn, CriticHack and Golden Ticket. Producer view: use C10 as the evaluation protocol, not as the contribution.
- **C7.** DPPO evaluates the old/current ratio on the stored denoising chain, so "shared noise for old and current" is either a no-op or a change of estimator. This is an internal flaw (REFORMULATE). Reformulation neighbours: 2609.24144, the NeurIPS 2026 CRN–GRPO study, SDPO, TreeGRPO/BranchGRPO.
- **C5.** The closest neighbour is DOSER (2605.08202, per-step denoising error as an OOD signal). No per-noise-level alignment failure predictor was found. Zero hits are not evidence of novelty.
- **Design finding from the code smoke test (not an empirical result).** With *untrained random* networks on a toy environment, the diagnose → analyze pipeline produced a positive ΔAUROC. The likely cause is that the profile φ and the label `e = Q̂ − G` share the critic. Added baselines B5 (`‖∇_a Q̂‖`) and signed Q̂, plus a planned independent-critic sensitivity analysis. The toy numbers are not recorded as results.
- **Artifacts.** `idea-stage/novelty/{NOVELTY_DOSSIER.md,kimi_novelty_review_prompt.md}`, `refine-logs/EXPERIMENT_PLAN.md` (DRAFT), `code/` (27 CPU tests pass in a scratch venv with CPU torch). Queue `[]`, experiment IDs none, GPU-hours 0.
- **Maintenance.** `progress.md` was reorganised (current state first, chronological log, duplicate retry entries merged, attempt 7–9 order corrected). `.gitignore` now tracks `.aris/traces/` and `.aris/verify-papers/` so the evidence those documents cite can be pushed from the origin machine.

## 2026-12-05 (second session) — Diffusion-QL verified against official code; tools; paper skeleton

- **Producer**: Claude Code session (same deviation as above; not a review or acceptance).
- **Official Diffusion-QL check** (raw.githubusercontent.com reachable; `Zhendong-Wang/Diffusion-Policies-for-Offline-RL@master`, files `main.py` and `agents/ql_diffusion.py`, read 2026-12-05):
  - Per-dataset `eta` (1.0) and `gn` match our configs: hopper-m 9, hopper-mr 4, walker-m 1, walker-mr 4, halfcheetah-m 9, halfcheetah-mr 2.
  - The critic learning rate is hard-coded to 3e-4. The EMA stays frozen at initialisation until step 1000 (`step_ema` returns early). The EMA check runs on the pre-increment counter. Our code now matches all three.
  - **LR decay is effectively off** in the official code. The cosine scheduler steps once per `train()` call (50k iterations) with `T_max = num_epochs = 2000`, i.e. only 40 scheduler steps over 2M iterations, so the learning rate falls by less than 0.1 %. Our configs set `lr_decay_steps = 0`.
  - **Official evaluation uses the online actor** (`self.actor.sample`, not the EMA) with softmax-over-Q resampling of 50 candidates. We implemented this as `act(policy="online", num_candidates=50, select="softmax")`, with Gumbel noise taken from the unused final noise slot so that pairing stays exact. Our primary protocol remains a single EMA sample, which is a declared deviation.
  - Reported Diffusion-QL scores use online model selection (best evaluation epoch), so they are optimistic. P0 keeps a sanity floor rather than parity.
- **Still unverified** (arXiv blocked in this container, including through the web-fetch tool): the DAC soft-Q-guidance target and the DOSER error definition. Search summaries say DOSER (ICLR 2026, Qingjun Wang et al.) uses a *single-step* denoising reconstruction error with two diffusion models (behaviour and state). B1 now has both an all-level and a single-step variant.
- **New code**: an FQE independent critic plus `diagnose.py --grad-critic`; H4 aggregation; a job-graph generator; a local multi-GPU queue. The test count is now 34+.
- **Budget projection from the job graph** (estimate, 3.5 ms/step assumed): pilot 3.7 GPU-h, main 65.9 GPU-h (excluding H5 and the reserve). Main on 3 GPUs: 22 h with 1 process per GPU, about 11 h with 2 per GPU (lower bound). A measured rate above about 4.5 ms/step would breach the 96 GPU-h cap, and requires escalation.
- **Drafts**: `idea-stage/docs/research_contract.md` (claim ledger) and `paper/main.tex` (6-page skeleton, no results, compiles with TeX Live 2023 installed via apt). Bib entries marked VERIFY need primary-source checks.

## 2026-12-05 — Exploratory synthetic study E-002: failed its own exploitation gate; A_k sign ambiguity found

- **Class**: EXPLORATORY-SYNTHETIC, pre-lock, CPU. The protocol was committed before the runs (`697fe62`). Producer: Claude Code session. Raw: `results/synthetic/summary.json`. Write-up: `refine-logs/SYNTHETIC_RESULTS.md`.
- **S1 FAIL.** On held-out seeds, mean over-estimation at η = 10 minus η = 0.3 was −0.0027 [−0.0049, −0.0007]. Higher η *improved* the policy: regret fell from about 0.15 to about 0.005. The γ = 0 bandit has no bootstrapping, so its critic was accurate and identical across η. Per protocol, S2 (ΔAUROC +0.044 [+0.026, +0.062]), S3 (percentile 0.93) and S4 (targeted Δe CI includes 0) are not interpretable.
- **Design finding.** A_k at grad_at = x0 is strongly negative (about −0.9 at levels 2–5) for *better* policies, and the oracle alignment with the true reward gradient shows the same. A_k's sign therefore does not indicate failure. Implemented the `grad_at="x0_beta"` variant and flagged the choice for Kimi before the lock (plan §9b).
- **Pairing.** Intervention contrasts had ρ ≈ 0.9 and a paired/independent variance ratio of about 0.10. This is exploratory support for the C10 protocol when arms share the noise-to-action map.
- **Proposed before the lock** (Kimi decides): a failure-inducing arm (10× η, a data subsample or max_q_backup); reporting base AUROC; possibly a second, pre-registered synthetic study with bootstrapping.
