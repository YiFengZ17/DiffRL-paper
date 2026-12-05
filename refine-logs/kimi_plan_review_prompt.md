# Fresh-session reviewer prompt — Stage 06 plan lock (C5 / DPAD)

> Use only after the Stage 05 novelty verdict selects C5. Open a **new** Kimi 3.1 Pro conversation. Paste this prompt, then attach:
> - `refine-logs/EXPERIMENT_PLAN.md`
> - `idea-stage/docs/research_contract.md`
> - `refine-logs/SYNTHETIC_RESULTS.md`
> - `idea-stage/novelty/NOVELTY_DOSSIER.md`
> - the Stage 05 verdict
>
> Save the reply verbatim as `refine-logs/kimi_plan_review_response.md` and record the reviewer model and the separate-session method in `findings.md`. If Kimi approves, Kimi (not the executor) removes the DRAFT marker and records the lock in `findings.md`.

---

You are the Stage 06 owner and an independent methodological reviewer. Decide whether this experiment plan can be **locked** as written, locked with listed edits, or must be revised and re-reviewed.

Check specifically:

1. **Hypotheses and tests (H1–H5)**:
   - Are they falsifiable?
   - Are the thresholds (ΔAUROC ≥ 0.03, CI > 0, ≥ 4/6 datasets) sensible, neither trivially easy nor impossible?
   - Is Holm correction across H1–H4 adequate?
2. **Confounds**:
   - The features and the over-estimation label share the critic. Are baselines B3/B5 plus the FQE-gradient sensitivity analysis enough? Propose a stronger control if not.
   - Can the η grid create trivial separability?
   - Is there any leakage in fold or threshold choice?
3. **The causal claim (H3)**: do the targeted / random / all-level arms under paired noise license a causal statement about noise-level-specific failure? What would a sceptical reviewer still object to?
4. **Synthetic evidence** (`SYNTHETIC_RESULTS.md`, exploratory, pre-lock): does it change your prior on the pilot? Does it reveal a design flaw that should be fixed before the pilot (for example, a degenerate label, a baseline that saturates, or a flagged-level choice that is unstable)?
5. **Budget and stop criteria**:
   - Is the GPU plan credible on 3–4 RTX 2080 Ti given the job-graph projection (pilot ≈ 3.7 GPU-h; main ≈ 66 GPU-h, excluding H5 and the reserve, at an assumed 3.5 ms/step)?
   - Are the stop and escalation rules unambiguous enough for the Stage 09 executor to apply without judgement calls?
6. **Deviations from Diffusion-QL**: are the following acceptable for a diagnostic paper?
   - 500k vs 2M steps;
   - a single EMA sample vs the official online actor with softmax over 50 candidates.

Return:
- (a) `DECISION: LOCK | LOCK_WITH_EDITS | REVISE`;
- (b) a numbered list of required edits, each with its exact replacement text where possible;
- (c) the final values of the hypothesis, baselines, metrics, pilot thresholds, GPU budget and stop criteria, as the handoff record required by the project's 06→07 rule;
- (d) your confidence and its limits.

Keep the reply under 1,200 words.
