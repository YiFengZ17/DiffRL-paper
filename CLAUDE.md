# Diffusion RL Paper — Project Dashboard

- **Run ID**: `generative-diffusion-rl-20261203`
- **Started**: 2026-12-03
- **Direction**: Generative RL, with emphasis on Diffusion RL
- **Mode**: fully autonomous; all decisions and evidence logged
- **Quality target**: top-journal-level rigor; acceptance is never guaranteed
- **Compute**: local 4×RTX 2080 Ti (11GB each)
- **Current stage**: 05 novelty assessment. The dossier is ready and awaits a fresh-Kimi verdict. A DRAFT 06 plan, a DRAFT research contract, pre-approval 07 code (verified against official Diffusion-QL), a job graph and a 13 paper skeleton exist. One exploratory CPU synthetic study has been run; no GPU training.
- **Active idea**: not locked. Producer proposal: C5 (DPAD) as primary, C10 as evaluation protocol only, C7 to be reformulated.
- **Target venue**: to be selected explicitly after the method and evidence are known

## Canonical artifacts

- Research brief: `RESEARCH_BRIEF.md`
- Idea report: `idea-stage/IDEA_REPORT.md` (literature landscape + independently triaged candidates; novelty/review/refinement pending)
- Novelty dossier: `idea-stage/novelty/` (search ledger, dossier, fresh-Kimi review prompt; verdict pending)
- Research contract: `idea-stage/docs/research_contract.md` (DRAFT, claim ledger)
- Experiment plan: `refine-logs/EXPERIMENT_PLAN.md` (DRAFT, not locked)
- Code: `code/` (pre-approval, 35 CPU tests; see `code/README.md`); job graphs `refine-logs/jobs_{pilot,main}.jsonl`
- Evidence index: `refine-logs/EVIDENCE_INDEX.md`; exploratory synthetic study: `experiments/synthetic/`, `refine-logs/SYNTHETIC_RESULTS.md`
- Results: `refine-logs/EXPERIMENT_RESULTS.md` (pending)
- Review: `review-stage/AUTO_REVIEW.md` (pending)
- Paper: `paper/main.tex` and `paper/main.pdf` (skeleton only, no results)
- Manifest: `MANIFEST.md`
- Append-only discoveries: `findings.md`

## Paper workflow and model assignments

Assign models by stage. The workflow has no fixed token-share target.

| Stages | Responsible model | Deliverables |
|---|---|---|
| 01-06 | Kimi 3.1 Pro (`kimi-k3.1-pro`) | 01 research question, 02 literature ledger, 03 candidate list, 04 candidate triage, 05 novelty assessment, 06 locked experiment plan and pilot acceptance criteria |
| 07-11 | DeepSeek V4.1 Flash 1017 | 07 implementation and checks, 08 pilot, 09 apply the approved pilot criteria, 10 main experiments, 11 results tables, figures, and evidence index |
| 12-13 | Kimi 3.1 Pro (`kimi-k3.1-pro`) | 12 interpret results and define supported claims, 13 write the draft |
| 14 | Kimi 3.1 Pro (`kimi-k3.1-pro`) | Manuscript review; record whether the reviewer and author model families differ |
| 15-16 | Kimi 3.1 Pro (`kimi-k3.1-pro`) | 15 revise and plan any needed follow-up, 16 verify the final manuscript and reproducibility materials |

Use Kimi 3.1 Pro for reviewer calls throughout the workflow, including candidate triage, novelty review, and manuscript review. Record the actual producer model, reviewer model, and verdict. For this project, the user accepts a fresh Kimi 3.1 Pro conversation as the independent reviewer for candidate triage, novelty review, manuscript review, and Type-B gates. Give that conversation only the relevant materials and review rubric, with no inherited executor conversation. Record both actual models and the separate-session method. The review is same-family when Kimi authored the work; the project accepts this explicitly.

At the 06-to-07 handoff, Kimi records the hypothesis, baselines, metrics, pilot thresholds, GPU budget, and stop criteria. At 09, Flash applies those criteria and may proceed with approved experiments when they give a clear decision. Escalate to Kimi before proceeding if the evidence is ambiguous or if the hypothesis, baselines, metrics, or GPU budget need to change. Route experimental work requested during revision back through stages 07-11.

At the 11-to-12 handoff, Flash provides run IDs, configurations, raw result paths, tables, figures, and anomalies. Kimi determines which claims the evidence supports.

## Evidence policy

Only numbers traceable to raw result files may appear as empirical claims. Planned, pilot, and confirmed results must be labeled distinctly. Type-B acceptance requires a substantive independent review from a separate session under the project rule above. Compilation or test completion alone does not establish scientific quality.
