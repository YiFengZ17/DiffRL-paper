# Fresh-session reviewer prompt — Stage 05 novelty verdict (C5, C7, C10)

> How to use: open a **new** Kimi 3.1 Pro (`kimi-k3.1-pro`) conversation with no inherited context. Paste this prompt, then attach or paste `NOVELTY_DOSSIER.md` and `search_3_websearch.json`, plus `search_1.json` if it is available on the origin machine. Save the raw reply verbatim as `idea-stage/novelty/kimi_novelty_review_response.md` and record the reviewer model, date and the separate-session method in `findings.md`.

---

You are an independent senior reviewer for a reinforcement-learning venue. You have no stake in these ideas. Judge novelty only from the evidence attached and from papers you can name precisely. Do not reward ideas for being cheap.

For each of **C10, C7 (and its reformulation C7′), and C5**, return:

1. **Verdict**: PROCEED, CAUTION, ABANDON, or REFORMULATE.
   - ABANDON requires naming a specific paper (arXiv ID or venue) that already contains the core result, and quoting what it shows.
   - REFORMULATE means the idea has an internal flaw independent of prior work.
2. **Closest prior work** you know of, including any not listed in the dossier, with the exact delta.
3. **Strongest objection** a top-venue reviewer would raise.
4. **Whether the producer's mechanism audit of C7 is correct.** In DPPO the stored denoising chain is reused for the old/current ratio; is CRN between old and current a no-op or an estimator change?
5. **For C5 only**: are the three proposed safeguards sufficient to make the contribution non-trivial? The safeguards are incremental validity over DOSER-style denoising error and ensemble std; a causal test-time intervention at flagged noise levels; and leading-indicator analysis over checkpoints. What else is required?
6. **Confidence** (low / medium / high) and the evidence limits that cap it.

Finish with a single line: `SELECTED_PRIMARY: <id or NONE>; PROTOCOL_ONLY: <ids>; PARKED: <ids>`.

Keep the reply under 900 words.
