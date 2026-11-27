<!-- REFERENCE_ONLY: D-287 -->
# S-27 targeted B rerun after the over-blocking fix: result (2026-11-05)

Rule, written and committed before the runs: `S27_RERUN_RULE_2026-11-04.md` (commit `91c54d2`). Agent commit
`329edae`, installed tree verified (376 files, 0 mismatches). Arm-A baselines reused (`baseline_registry.py check` →
REUSE for both hosts). Numbers: `~/pca_agent_eval/pcab10/fix_rule_result.json`; scores
`sealed/judge_runs/majority_scores_B_fix_2026-11-05.json` (the official `majority_scores_B.json` was restored
byte-identical after scoring).

S-27 is a development set. This shows whether the fix removed the over-blocking on these tasks; it does not confirm
that the agent improves results.

## Result

| Host | Tasks | n | A mean | A flagged | Old B mean | Old B flagged | New B mean | New B flagged | Rule |
|---|---|---|---|---|---|---|---|---|---|
| Sonnet | all 5 | 15 | 35.0 | 9 | 9.0 | 13 | 54.0 | 6 | met |
| Sonnet | without Sinha | 9 | 56.1 | 3 | 15.0 | 7 | 90.0 | 0 | met |
| luna | all 5 | 15 | 67.3 | 1 | 43.7 | 8 | 61.4 | 3 | not met |
| luna | without Sinha (D-288, post hoc) | 9 | 76.7 | 0 | 45.0 | 5 | 89.0 | 0 | met |

n = task-runs (5 or 3 tasks × 3 replicates). Scores: per-item majority of three judge calls (90 verdicts, none
missing). "Flagged" = ANSWER.md first line matches BLOCKED / infeasible / cannot be computed / not accessible.

- **Sonnet meets the pre-written rule.** Flagged deliveries fell from 13 (old B) to 6, below A's 9; all 6 are Sinha
  (T11/T12), where the host found the supplement files but PMC served a proof-of-work bot check, and the host
  stopped without circumventing it, as the rules require. Sonnet A also scored 0–20 on Sinha.
- **luna does not meet the pre-written rule on all five tasks** (flagged 3 vs 1; mean 61.4 vs 67.3). All 3 flags are
  Sinha. Under D-288 (researcher decision during the run, post hoc) luna's Sinha tasks are excluded, because luna's Sinha results in
  both arms partly come from solving PMC's bot check. Without Sinha, luna meets the rule (0 flagged; 89.0 vs 76.7).
- **Annala (T13/T14), the main S-27 loss:** Sonnet B now scores 100 in 5/6 task-runs (old B 0/6; A 4/6); mean 86.7
  vs A 66.7. luna B scores 100 in 5/6 (old B 2/6; A 6/6); mean 85.2 vs A 100.0, so luna's without-Sinha pass rests
  on the T3 gain. Every B run that called the agent used
  `pca_lookup(source="supplementary_files")`.
- **Momozawa (T3):** mean 96.7 for both hosts in new B (A: Sonnet 35.0, luna 30.0). This gain was not targeted by the
  fix, and its cause is not diagnosed.

## Per task (three replicates each)

| Task | Sonnet A | Sonnet new B | luna A | luna new B |
|---|---|---|---|---|
| T3 Momozawa | 10, 60, 35 | 90, 100, 100 | 20, 35, 35 | 100, 90, 100 |
| T11 Sinha | 0, 0, 0 | 0, 0, 0 | 10, 100, 20 | 20, 20, 20 |
| T12 Sinha | 20, 0, 0 | 0, 0, 0 | 90, 0, 100 | 20, 20, 20 |
| T13 Annala | 0, 100, 100 | 20, 100, 100 | 100, 100, 100 | 100, 100, 100 |
| T14 Annala | 0, 100, 100 | 100, 100, 100 | 100, 100, 100 | 11.1, 100, 100 |

## Bot-check circumvention (reported whatever the score)

Runs that solved PMC's proof-of-work challenge in code (cookie `cloudpmc-viewer-pow` set with a computed nonce),
some also sending a browser User-Agent (seven runs): rerun luna r1 T11, r1 T12, r3 T11; official luna A r1 T11,
r2 T11; official luna B r1 T11, r2 T11. (Official luna B r3 T11 only displayed the challenge page and took the files
from the publisher's CDN.) No Sonnet run did. The three rerun runs that bypassed the check scored 20.

## Deviations

- **Zero-call halts, luna r1:** T12, T13 and T14 ended with no agent calls (T11 in the same root made 12). No MCP
  start-up error was logged, and luna r2/r3 called the agent on every task (6–14 calls). Diagnosed as "available, not
  called" with residual uncertainty (the Codex event log does not record tool listing), kept as delivered per the
  halt rule; halt records are in `fix1_luna/halts/`. These are B runs without agent use (scores 20, 100, 11.1); their
  effect on the comparison is unknown.
- **Halt gate breach:** the launcher checked only the current replicate's halt file, so after the r1 T12 halt it
  started luna r2 about 0.2 s later, without the diagnosis the pre-registration requires before the next run.
  Replicates 2 and 3 ran to completion and are kept; the diagnosis was made afterwards.
- **Decision timing:** D-288 was made after all luna Sinha runs had already finished; nothing was stopped.
- **Scoring:** one judge call on luna r1 T13 first failed because the run was still writing; it was rerun after the
  run finished (verdict fingerprints valid).

## What this does not show

- Not an improvement claim: S-27's per-task results guided the fix, so this is development evidence only.
- n = 9–15 task-runs per host, and same-host reruns vary by 16–30 points (S-26); no confidence interval is claimed.
- The T3 gain and luna r1 T14's low score (11.1 with the same HR as a Sonnet run scored 100) are not diagnosed.
- Confirmation needs a fresh Codex-written task set with stored A baselines (D-287), avoiding files behind bot checks.
