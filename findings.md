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
