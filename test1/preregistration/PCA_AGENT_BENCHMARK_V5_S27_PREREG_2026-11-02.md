<!-- REFERENCE_ONLY: D-255 -->
# Benchmark v5, S-27 held-out test: pre-registration (D-286)

Written 2026-11-02, before any official S-27 run. Codex wrote and sealed the 14 tasks
(`~/pca_agent_eval/pcab10/sealed`); the director has seen only titles, DOIs, aggregate judge-validation metrics and the calibration scores below.

## Question

On tasks the agent was never run or tuned on, does the same host model produce better research process scores with
the fixed agent (B) than without it (A)?

**Exposure record.**
- The agent has never run on an S-27 task.
- Every fix after the S-26 diagnosis came from S-26 tasks: the diagnosis itself and the 2026-11-02 pilot on
  P9-T7/T9/T13/T14. That includes the card-name hint, whose code comment was corrected; commit 662c4fe's "S-27 pilot"
  means that same pilot.
- On S-27 itself, the director saw only titles, DOIs, judge-validation metrics and the calibration scores below.
  No agent change followed from them.

## Population and arms

- **Tasks:** S-27, P10-T1..P10-T14: 7 papers × (reproduction + extension). None is excluded in advance.
- **Agent:** frozen at the commit recorded in `final_agent_commit.txt`, with installed files hash-checked against
  that commit before launch. No change to the agent during the test.
- **Hosts and arms:**

  | Host | Arms | Runs per arm per task |
  |---|---|---|
  | `claude-sonnet-5-5` (Claude Code, subscription) | A, B | 3 |
  | `gpt-5.6-luna` (Codex) | A, B | 3 |
  | `MiniMax-M3` (Codex) | A, B, C (Biomni) | 1 |
  | `qwen3.6:35b` (local, Codex) | A, B, C (Biomni) | 1 |

- **Conditions:**
  - A and B differ only by the `pca_agent` MCP server (core toolset).
  - Web search is on for every arm.
  - Each run is capped at 60 minutes.
  - Codex hosts get an empty HOME, so no user skills are loaded.
  - The Claude host loads no user/project settings or CLAUDE.md, and its auto-memory and bundled skills are off.

## Scoring

- **Judging:**
  - Process rubric (frozen hashes in `RUBRIC_FREEZE.json`).
  - Three independent judge calls per run (`gpt-6-astra`), per-item majority (D-277).
  - Each verdict is fingerprint-bound to the material it judged (D-282).
- **Replay:**
  - Every submission is replayed in the director's sandbox.
  - A failed replay gets exactly one more director replay, and the first attempt is kept.
- **Infrastructure:**
  - An item stays `INDETERMINATE_INFRA` only if it still fails after that re-replay.
  - Such an item is removed from that run's score denominator; its caps do not apply.
  - Every exclusion is reported.
  - A judge's `INDETERMINATE_INFRA` without that record counts as FAIL.
- **Timeouts and incomplete deliveries** are scored as delivered.

## Missing and terminal outcomes (fixed in advance)

- **Solver run.**
  - An infrastructure stop (quota, 5xx, network, MCP server not starting) is archived and rerun once.
  - If the rerun also stops for infrastructure, the run is scored as delivered.
  - Any other stop, including a solver timeout, is scored as delivered.
- **Director replay:** at most two attempts per submission, as above.
- **Judge calls:**
  - Each judge repetition may be retried up to 3 times when it produces no verdict.
  - A run with fewer than 3 valid verdicts is scored from the valid ones: majority of 2 (a split counts as FAIL), or
    the single verdict.
  - A run with no valid verdict counts as missing.
- **Fully excluded run:** a run whose every item is infrastructure-excluded counts as missing.
- **Missing runs:**
  - A missing run is left out of its task mean.
  - A task with no valid run in either arm of a comparison is dropped from that comparison, and is listed.
  - If one arm of a pair has no valid run for a task, the task is dropped from that comparison.
  - A paper keeps its remaining paired task, which then alone gives that paper's score; a paper with no paired task is
    dropped. The bootstrap resamples the papers that remain, and their number is reported.
  - With fewer than 3 papers remaining, that comparison is reported as not estimable.
- **Judge verdicts:** a judge repetition is valid only if it covers every rubric item exactly once with an allowed
  value and is bound to the current submission; invalid repetitions follow the retry/missing rules above.
- **Replay records:** each replay attempt is recorded before it starts and bound to a hash of the submission; a
  submission changed after its first replay is refused, and no third attempt is ever made.
- **Same rules everywhere:** these rules apply identically to A, B and C.
- **Launch settings:** recorded in `final_launch_manifest.json` before launch (model IDs, Codex effort `medium`, web
  search, timeouts, execution order, agent commit and installed-file hashes).

## Endpoints and analysis

- **Unit of inference:** the paper.
  - A task score is the mean over that host's valid replicates.
  - A paper score is the mean of its two tasks.
  - Tasks of one paper share data access and failure modes, so they are not treated as independent.
- **Co-primary:**
  1. Sonnet B − A.
  2. luna B − A.
- **Method:** paired paper-block percentile bootstrap: 7 papers, both tasks kept together, 10,000 resamples, seed 42.
  The paired task-level bootstrap (14 tasks) is a pre-specified sensitivity analysis.
- **Multiplicity:** two co-primaries, so each uses a 97.5% CI (Bonferroni). An effect is established for that host
  only if the lower bound is above 0.
- **Secondary, exploratory (95% CI, no claim of establishment):**
  - MiniMax B − A and B − C.
  - qwen B − A and B − C.
  - A − C for both.
  - Per-paper results.
  - Wall time.
  - Agent tool calls per run.
  - Replay success.
- **Reporting:** results are reported whatever their direction, with run-to-run variation, every halt, rerun,
  infrastructure exclusion and deviation.

## Halt rule (researcher, 2026-11-02)

- **Trigger:** a B run with zero `pca_agent` calls stops the batch at once.
- **Diagnosis:** the director diagnoses the cause from the event log before anything else runs.
- **If the agent could not be reached** (MCP server failed to start or crashed): that run is archived and rerun once.
- **If the agent was available but the host did not call it:**
  - The run is kept and scored as delivered.
  - It is reported as a zero-call run, and the batch resumes.
  - The agent is not changed mid-test.

## Known limits, disclosed in advance

- The director (Claude) built the agent and also connects a Claude host; the Codex-written tasks and the GPT judge
  are independent of the agent's author, but the host-model family overlaps.
- The benchmark scores process quality, not the final numbers.
- **Ceiling.**
  - Calibration (gpt-6-astra, arm A, one run per task, before the freeze) scored 100 on 12/14 tasks, 90 on one and 20
    on one (a replay failure).
  - A strong host may have little headroom, so a null result for Sonnet would not show equivalence or absence of
    benefit.
  - The tasks were not changed after calibration.
- Earlier "host alone" baselines (logged: v1, v2, S-20 to S-26; v10 likely) included the researcher's skill library;
  S-27 is the first test without it.
