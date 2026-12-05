# Evidence Index

Each row is one empirical artefact. Classes, per the evidence policy, must not be mixed in text or tables:

- **EXPLORATORY-SYNTHETIC**: pre-lock, CPU, synthetic environment. Never used as evidence for MuJoCo claims.
- **IMPL-CHECK**: tests and dry runs. They prove that code runs, not that the science is right.
- **PILOT**: Stage 08, after the plan lock.
- **CONFIRMED**: Stage 10 main experiments.

| ID | Class | What | Config / protocol | Raw files | Produced by (date) | Notes |
|---|---|---|---|---|---|---|
| E-001 | IMPL-CHECK | 35 CPU unit, tool and pipeline tests | `code/tests/` | pytest output (not stored) | Claude Code session (2026-12-05) | Toy-environment numbers inside the tests are not results |
| E-002 | EXPLORATORY-SYNTHETIC | DPAD mechanism study on an offline bandit with known reward | `experiments/synthetic/PROTOCOL.md` (committed before the runs, commit `697fe62`), `experiments/synthetic/bandit.py` | `results/synthetic/summary.json`, `heldout_raw.npz`, `*_log.json`, `*.pt` | Claude Code session (2026-12-05), CPU | See `refine-logs/SYNTHETIC_RESULTS.md` |

No PILOT or CONFIRMED evidence exists yet. GPU-hours used: 0.
