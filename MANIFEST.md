# Research Output Manifest

> Auto-maintained by ARIS skills. Tracks all generated artifacts across the research lifecycle.

| Timestamp | Skill | File | Stage | Description |
|-----------|-------|------|-------|-------------|
| 2026-12-03 09:03 | /research-pipeline | RESEARCH_BRIEF.md | idea-discovery | Scope, constraints, evidence and delivery requirements |
| 2026-12-03 09:03 | /research-pipeline | CLAUDE.md | idea-discovery | Live project dashboard |
| 2026-12-03 09:03 | /research-pipeline | findings.md | idea-discovery | Append-only cross-stage findings |
| 2026-12-03 09:03 | /research-pipeline | .aris/runs/generative-diffusion-rl-20261203.json | idea-discovery | Resumable pipeline state |
| 2026-12-03 09:24 | /research-lit | idea-stage/IDEA_REPORT.md | research-lit | Canonical report with 19-paper literature landscape and explicit evidence limits |
| 2026-12-03 09:24 | /research-lit | .aris/verify-papers/verified_papers.json | research-lit | Direct arXiv verification ledger; formal helper not run |
| 2026-12-03 09:24 | /research-lit | .aris/traces/literature/source_failures.json | research-lit | Search, permission, rate-limit and review failures |
| 2026-12-03 09:24 | /research-pipeline | progress.md | idea-discovery | Recovery state, processed experiment IDs and next executable checkpoint |
| 2026-12-03 10:55 | /idea-creator | .aris/traces/idea-creator/candidate_pool_1.json | idea-creator | Ten annotated unranked candidates with MVE decision criteria and budget notes |
| 2026-12-03 10:55 | /idea-creator | .aris/traces/idea-creator/targeted_search_1.json | idea-creator | 28 focused queries and nine additional direct-source paper records |
| 2026-12-03 10:55 | /idea-creator | idea-stage/IDEA_REPORT.md#ranked-ideas | idea-creator | Canonical unranked candidate pool; external triage and novelty acceptance pending |
| 2026-12-03 11:05 | /idea-creator | .aris/traces/idea-creator/triage_1_prompt.md and triage_2_prompt.md | idea-creator | Saved full and compressed cross-model triage prompts; both calls timed out without review evidence |
| 2026-12-04 12:05 | /idea-creator | .aris/traces/idea-creator/triage_11_response.md | idea-creator | Successful fresh-Kimi independent triage with full ranking and selected novelty slate |
| 2026-12-04 12:05 | /novelty-check | .aris/traces/novelty-check/search_1.json | novelty-check | Partial C5/C7/C10 query ledger with pending rate-limited aliases; no verdict |
| 2026-12-05 | claude-code session | idea-stage/novelty/search_3_websearch.json | novelty-check | 10 WebSearch queries for C5/C7/C10 (search-summary level); arXiv/S2 blocked here |
| 2026-12-05 | claude-code session | idea-stage/novelty/NOVELTY_DOSSIER.md | novelty-check | Closest work, deltas, verdict limits, producer pre-assessment (no verdict) |
| 2026-12-05 | claude-code session | idea-stage/novelty/kimi_novelty_review_prompt.md | novelty-check | Prompt for the fresh Kimi 3.1 Pro novelty review |
| 2026-12-05 | claude-code session | refine-logs/EXPERIMENT_PLAN.md | experiment-plan | DRAFT C5 plan: H1–H5, B1–B5, pilot gates P0–P3, budget, stop criteria |
| 2026-12-05 | claude-code session | code/ | implementation | Pre-approval DPAD scaffold + 27 CPU tests; no training run |
| 2026-12-05 | claude-code session | progress.md, CLAUDE.md, .gitignore | maintenance | Recovery log reorganised; dashboard updated; .aris traces made trackable |
| 2026-12-05 | claude-code session | code/dpad/agent.py, code/configs/*.json | implementation | Aligned with official Diffusion-QL (EMA order, critic lr, eval policy); configs verified |
| 2026-12-05 | claude-code session | code/dpad/fqe.py, code/scripts/{fqe,h4_leading,make_jobs,run_queue}.py | implementation | FQE critic, H4 analysis, job graph, local multi-GPU queue |
| 2026-12-05 | claude-code session | refine-logs/jobs_{pilot,main}.jsonl | experiment-plan | Dependency job graphs with GPU-h estimates |
| 2026-12-05 | claude-code session | experiments/synthetic/{PROTOCOL.md,bandit.py,plots.py} | exploratory | Pre-registered CPU synthetic mechanism study |
| 2026-12-05 | claude-code session | results/synthetic/ | exploratory | Raw synthetic results, summary.json, figures |
| 2026-12-05 | claude-code session | refine-logs/{EVIDENCE_INDEX.md,SYNTHETIC_RESULTS.md,kimi_plan_review_prompt.md} | experiment-plan | Evidence index, synthetic write-up, Stage-06 lock prompt |
| 2026-12-05 | claude-code session | idea-stage/docs/research_contract.md | experiment-plan | DRAFT claim ledger |
| 2026-12-05 | claude-code session | paper/{main.tex,refs.bib,main.pdf} | writing | 6-page skeleton, no results; compiles |
