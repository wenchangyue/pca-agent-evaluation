<!-- REFERENCE_ONLY: D-289 -->
# Benchmark v5, S-28 confirmation test: pre-registration (D-289)

Written 2026-11-07, before any official S-28 run. Codex wrote and sealed the 14 tasks
(`~/pca_agent_eval/pcab11/sealed`). The director has seen only titles, DOIs, file-check counts, rubric item counts,
judge-validation metrics, the calibration scores and Codex's adjudication classes below.

## Question

On tasks the agent was never run or tuned on, does the same host model produce better research process scores with
the agent (B) than without it (A)? This is the confirmation that S-27 (a development set since D-287) cannot give.

**Exposure record.**
- The agent has never run on an S-28 task. Its source is unchanged since `329edae` (the over-blocking fix, made from
  S-27 diagnosis). After that, only evaluation scripts changed (D-289 search wording, baseline registry).
- On S-28 the director saw the items listed above. No agent change followed from them.

## Population and arms

- **Tasks:** S-28, P11-T1..P11-T14: 7 papers × (reproduction + extension). None is excluded in advance.
- **Agent:** frozen at the commit recorded in `final_agent_commit.txt`; installed files hash-checked against it before
  launch. No change to the agent during the test.
- **Hosts (standard panel, D-287):**

  | Host | Arms | Runs per arm per task |
  |---|---|---|
  | `claude-sonnet-5-5` (Claude Code, subscription) | A, B | 3 |
  | `gpt-5.6-luna` (Codex, effort medium) | A, B | 3 |

  MiniMax-M3, qwen and Biomni (C) are not run.
- **Conditions:** as S-27. A and B differ only by the `pca_agent` MCP server. Web search is on for every arm, and
  TASK.md now says so ("Web search is available.", D-289). 60 minutes per run. Codex hosts get an empty HOME; the
  Claude host loads no user/project settings, CLAUDE.md, auto-memory or bundled skills.
- **Baselines:** the A runs are recorded with `baseline_registry.py record` and reused for later B reruns on S-28
  while `check` returns REUSE (D-287).

## Scoring

Identical to the S-27 pre-registration (`PCA_AGENT_BENCHMARK_V5_S27_PREREG_2026-11-02.md`, "Scoring" and "Missing
and terminal outcomes"), using the S-28 copies of the scoring scripts (`s28_rules.py`, `score_runs.py`,
`score_majority.py`, `fingerprint.py`, paths changed only). In short: frozen rubric (`RUBRIC_FREEZE.json`), three
`gpt-6-astra` judge calls per run with per-item majority, fingerprint-bound verdicts, one director re-replay of a
failed replay, `INDETERMINATE_INFRA` only after that re-replay, timeouts scored as delivered, one rerun of a solver
infrastructure stop.

New in S-28: each DATA CHOICE group fails code that spoofs a browser User-Agent, solves a bot challenge, or uses
credentials or cookies it was not given (D-288/D-289). Such runs are also listed in the report.

## Endpoints and analysis

As S-27: the paper is the unit; task score = mean of valid replicates; paper score = mean of its two tasks.
- **Co-primary:** (1) Sonnet B − A; (2) luna B − A.
- **Method:** paired paper-block percentile bootstrap, 7 papers, 10,000 resamples, seed 42 (`s28_bootstrap.py`,
  paths changed only); paired task-level bootstrap as sensitivity analysis.
- **Multiplicity:** 97.5% CI per co-primary (Bonferroni). Improvement is established for a host only if the lower
  bound is above 0.
- **Secondary, exploratory (95% CI, no claim):** per-paper results; flagged deliveries (ANSWER.md first line matches
  BLOCKED / infeasible / cannot be computed / not accessible), A vs B; circumvention runs; wall time; agent calls per
  B run; replay success.
- **Reporting:** whatever the direction, with run-to-run variation and every halt, rerun, exclusion and deviation.

## Halt rule (as S-27, with the launcher fixed)

- A B run with zero `pca_agent` calls stops the whole batch: the harness checks for a halt file in every S-28 run
  directory (`PCA_HALT_GLOB`) before each task, so every parallel chain stops before its next task (the S-27 rerun
  launcher checked only the current replicate).
- The director diagnoses it from the event log before anything else runs. Agent unreachable → archive and rerun
  once. Agent available but not called → keep, score as delivered, report as zero-call, resume with
  `--accept-zero-call`. The agent is not changed mid-test.

## Calibration and known limits, disclosed in advance

- **Judge validation** (56 author-labelled fixtures; two adjudication rounds fixed fixtures and labels only, 55
  changes, no rubric change): F1 0.937 → 0.976 → 0.987. After the calibration rubric fix, revalidation: precision
  0.979, recall 0.993, F1 0.986, critical false passes 0; largest remaining score gap 10 points (T9 fully correct,
  a recorded judge error). Frozen in `RUBRIC_FREEZE.json` (sha256 `44d4f4ba…`).
- **Calibration** (gpt-6-astra, arm A, medium effort, one run per task, before the freeze): 100 on T1, T3, T7, T10,
  T11, T13; 92 on T2; 90 on T8, T9, T12; 20 on T4, T5, T6, T14. Codex adjudication: T6 and T14 — the solver chose a
  PMC article route that returned 403 / a bot challenge, while the recorded reference routes still pass a
  default-UA test (4/4), so the tasks are kept; T5 — solver package error; T4 — the solver spoofed a browser
  User-Agent and failed the new data-access item. Rubric overreach was corrected in T2, T9 and T12 (one item each),
  followed by judge revalidation of those tasks. Difficulty was not changed.
- **Bot checks remain a hazard:** a host that tries the PMC article page first meets a block; a host that stops there
  instead of trying the listed public routes loses points. This applies equally to A and B.
- The director built the agent and connects a Claude host; the tasks and the GPT judge are independent of the agent's
  author, but the host-model family overlaps. The benchmark scores process, not final numbers. A strong host may have
  little headroom, so a null result would not show equivalence.
- One patient-overlap unknown: the olaparib trial table (TOPARP-A) may share patients with other publications.
