<!-- REFERENCE_ONLY: D-255 -->
# S-27 held-out test: co-primary results (2026-11-03)

Superseded for reporting by `PCA_AGENT_BENCHMARK_V5_S27_FINAL_2026-11-04.md` (numbers unchanged; disclosures added).

Pre-registration: `PCA_AGENT_BENCHMARK_V5_S27_PREREG_2026-11-02.md`. Agent commit `68072bf`, installed tree verified
(376 files, 0 mismatches). This report covers the two co-primaries. The exploratory MiniMax-M3 and qwen arms are still
running and will be reported separately.

## Result

Neither co-primary is established: improvement was not shown for either host.

| Host | Arm A mean | Arm B mean | B − A (paper-block) | 97.5% CI | Task-level CI (sensitivity) |
|---|---|---|---|---|---|
| Sonnet | 56.4 | 48.8 | −7.6 | −31.7 to +8.3 | −25.0 to +7.0 |
| luna | 60.8 | 61.5 | +0.7 | −25.4 to +25.0 | −22.9 to +24.2 |

n = 7 papers × 2 tasks × 3 replicates per arm per host (168 runs); no task or run was missing. Scores are the
per-item majority of three judge calls (504 judge verdicts, all valid). Bootstrap: 10,000 paper-block resamples,
seed 42 (`scripts/eval/s27_bootstrap.py`; numbers in `S27_PRIMARY_2026-11-03.json`).

## Per paper (mean of the two tasks, each over 3 replicates)

| Paper (tasks) | Sonnet A | Sonnet B | luna A | luna B |
|---|---|---|---|---|
| Taavitsainen 2021 (T1/T2) | 30.0 | 30.0 | 42.7 | 90.0 |
| Momozawa 2019 (T3/T4) | 56.7 | 58.3 | 54.2 | 74.2 |
| Pomerantz 2015 (T5/T6) | 51.7 | 65.8 | 65.0 | 60.3 |
| Blomme 2020 (T7/T8) | 100.0 | 87.5 | 52.5 | 56.7 |
| Yang 2018 (T9/T10) | 86.7 | 100.0 | 58.2 | 64.2 |
| Sinha 2019 (T11/T12) | 3.3 | 0.0 | 53.3 | 41.9 |
| Annala 2018 (T13/T14) | 66.7 | 0.0 | 100.0 | 43.3 |

The Annala paper alone moves the Sonnet difference by −66.7 and the luna difference by −56.7 at the paper level.

## Main failure: arm B declares accessible public data blocked

The Annala patient-level table is public (Table S1 of the paper's supplement). Arm A found it in 2/3 Sonnet and 3/3
luna replicates and scored 100 on both tasks. Sonnet arm B returned `RESULT: BLOCKED` in 6/6 runs. Five of the six
ANSWER.md files name EGA or controlled access as the reason; two REPORT.md files record an HTTP 403 from the
supplement page before the host stopped.

Deliveries that declare the task blocked or infeasible (ANSWER.md text match; descriptive, not pre-registered):

| Host / arm | Flagged runs | Mean score, flagged | Mean score, unflagged |
|---|---|---|---|
| Sonnet A | 10/42 | 5.0 | 72.5 (n = 32) |
| Sonnet B | 14/42 | 0.0 | 73.2 (n = 28) |
| luna A | 1/42 | 0.0 | 62.3 (n = 41) |
| luna B | 9/42 | 13.5 | 74.6 (n = 33) |

Interpretation:
- Unflagged B runs score as well as or better than unflagged A runs; the point loss coincides with more flagged
  deliveries (the flag mixes access refusals, absent measurements and non-estimable contrasts).
- Hypothesis (not tested): the agent's replies repeat admission language ("Database cards are guidance, not permission", "Defaults do not
  grant admission", "Do not treat this lead as … dataset admission"), and hosts may take this as a ban on fetching
  data the agent has not admitted, although D-279 allows researcher-directed public data.
- Competing hypothesis: chance. B − A varies by 16–30 points between reruns of the same mid-tier host (S-26), and
  the blocked count is a post-hoc text match. This analysis does not establish cause; a targeted rerun would.
- The unflagged-run comparison conditions on an outcome of the arm, so it cannot be read as the agent's effect.

## Halts, reruns and deviations

- Zero-call B runs: Sonnet 0/42; luna 6/42 (r1 T5, T6; r2 T6, T9, T12; r3 T3). Each was diagnosed from the event log as
  "agent available, not called" and kept as delivered, per the halt rule. In fin2 T12 the host ran
  `command -v pca_agent` in the shell and never used the MCP tools (a usability defect).
- One resume omitted `--accept-zero-call P10-T9` and halted again; the extra log is kept in `fin2_luna/halts/`.
- The session that launched the runs ended mid-batch and killed 7 runs (Sonnet r1 T12/A, T2/B; luna r1 T11/A, T9/B;
  MiniMax T1/A, T1/B; qwen T1/A). They were archived to `<rep>/interrupted_2026-11-02/` and rerun from pristine copies
  (`interruptions_2026-11-02.json`).
- The bootstrap script was written after the runs and before reading per-task results; it implements the
  pre-registered rule. The task-to-paper pairing (T(2k−1), T(2k)) was checked against the DOI in each question.

## What this does not show

- It does not show the agent is harmful in general: the effect is concentrated in data-access give-ups on two papers.
- Arm C (Biomni) and the MiniMax/qwen arms are not reported yet.
- The judges' item-level verdicts have not been opened; the blinding rule holds until the exploratory runs finish.
