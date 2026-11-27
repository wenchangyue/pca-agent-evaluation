<!-- REFERENCE_ONLY: D-255 -->
# S-27 held-out test: final report (2026-11-04)

Pre-registration: `PCA_AGENT_BENCHMARK_V5_S27_PREREG_2026-11-02.md`. Agent commit `68072bf`, installed tree verified
(376 files, 0 mismatches). Co-primary detail: `PCA_AGENT_BENCHMARK_V5_S27_PRIMARY_2026-11-03.md` (numbers unchanged
after all hosts were added). Numbers: `S27_FINAL_2026-11-04.json`; analysis script `scripts/eval/s27_bootstrap.py`.

## Result

Improvement was not established for any host: neither co-primary meets the pre-registered criterion, and the
exploratory CIs include 0 or are near the floor.

| Host | Role | A (host alone) | B (host + agent) | C (Biomni) | B − A | CI |
|---|---|---|---|---|---|---|
| Sonnet | co-primary | 56.4 | 48.8 | — | −7.6 | 97.5%: −31.7 to +8.3 |
| luna | co-primary | 60.8 | 61.5 | — | +0.7 | 97.5%: −25.4 to +25.0 |
| MiniMax-M3 | exploratory | 73.5 | 65.9 | 44.6 | −7.6 | 95%: −37.7 to +22.3 |
| qwen3.6:35b | exploratory | 3.2 | 6.1 | 0.0 | +2.9 | 95%: −0.7 to +7.9 |

n = 7 papers × 2 tasks; Sonnet and luna 3 replicates per arm, MiniMax and qwen 1 replicate per arm; 252 runs, all
scored (three judge calls per run, per-item majority; no missing run). CI: paired paper-block percentile bootstrap,
10,000 resamples, seed 42; the task-level sensitivity bootstrap agrees in direction for every comparison.

Exploratory comparisons with Biomni (95% CI, paper-block; no claim of establishment):

| Host | B − C | A − C |
|---|---|---|
| MiniMax-M3 | +21.2 (−20.3 to +52.5) | +28.9 (+10.0 to +47.0) |
| qwen3.6:35b | +6.1 (+0.7 to +12.9) | +3.2 (+0.0 to +8.2) |

- With the same model, Biomni scored below the plain host for MiniMax. With one replicate, this is descriptive.
- qwen scores are near the floor in every arm (0–22 per paper), so its differences carry little information.

## Secondary measures

| Host / arm | Median wall time (min) | Timeouts | Replay matched submission | Flagged deliveries | Agent calls per B run, median (range) | Zero-call B runs |
|---|---|---|---|---|---|---|
| Sonnet A | 2.0 | 0/42 | 30/42 | 10 | — | — |
| Sonnet B | 1.8 | 0/42 | 26/42 | 14 | 4 (2–6) | 0 |
| luna A | 2.9 | 0/42 | 37/42 | 1 | — | — |
| luna B | 3.6 | 0/42 | 37/42 | 9 | 6 (0–14) | 6 |
| MiniMax A | 36.4 | 3/14 | 13/14 | 0 | — | — |
| MiniMax B | 29.6 | 4/14 | 10/14 | 0 | 10.5 (0–23) | 1 (infrastructure) |
| MiniMax C | 19.0 | 0/14 | 9/14 | 0 | — | — |
| qwen A | 51.9 | 6/14 | 2/14 | 0 | — | — |
| qwen B | 53.2 | 6/14 | 2/14 | 1 | 14.5 (2–69) | 0 |
| qwen C | 60.0 | 9/14 | 0/14 | 4 | — | — |

"Flagged deliveries" is a post-hoc text match on ANSWER.md (BLOCKED / infeasible / cannot be computed). It mixes
access refusals, absent measurements and non-estimable contrasts; runs without a flag are called "unflagged".

## What went wrong in arm B

- **Sonnet and luna flag more tasks as blocked or infeasible.** Flagged deliveries rose from 10 to 14 (Sonnet) and
  from 1 to 9 (luna). On the Annala paper, arm A found the public supplement table and scored 100 in 10/12 task-runs
  (Sonnet 4/6, luna 6/6); Sonnet arm B returned BLOCKED in 6/6 task-runs, and 5 of those 6 ANSWER files name EGA or
  controlled access. Unflagged B runs scored no lower than unflagged A runs (Sonnet 73.2 vs 72.5; luna 74.6 vs 62.3),
  but that comparison conditions on an outcome of the arm and is not the agent's effect.
- **Hypothesis (not tested):** the agent's replies repeat admission language ("guidance, not permission", "Defaults
  do not grant admission"), and hosts may read it as a ban on fetching data the agent has not admitted.
- **MiniMax had no flagged deliveries** (0/14 in both arms). Its losses were concentrated in two papers
  (Taavitsainen −76.5, Pomerantz −37.5), partly offset by one gain (Blomme +60.0). Run-to-run variation may
  contribute; its contribution is unknown with one replicate, and the losses have not been diagnosed.
- **Competing hypothesis:** run-to-run variation. Mid-tier hosts differed by 16–30 points
  between reruns of the same task set (S-26). Cause needs a targeted rerun.

## Halts, reruns and deviations

All handled by the pre-registered rules; none changed the agent.

1. **Zero-call halts.** luna 6/42 B runs (r1 T5, T6; r2 T6, T9, T12; r3 T3): diagnosed as "agent available, not
   called", kept as delivered. In r2 T12 the host ran `command -v pca_agent` in the shell instead of using the MCP
   tools. MiniMax T14/B made zero calls because the service failed twice (below), so the agent was never reached.
   For r2 T12 the halt record notes that tool availability was inferred, with residual uncertainty; keeping it as
   delivered follows that documented decision. One resume omitted `--accept-zero-call P10-T9` and halted again; that
   log is kept in `fin2_luna/halts/`.
2. **Session end.** The session that launched the runs ended and killed 7 runs (Sonnet r1 T12/A, T2/B; luna r1
   T11/A, T9/B; MiniMax T1/A, T1/B; qwen T1/A). Archived to `<rep>/interrupted_2026-11-02/` and rerun from pristine
   copies; runs were then launched detached.
3. **MiniMax quota.** The researcher's Token Plan reached its usage limit (error 2056), first surfacing as "high
   demand" errors. Ten A/B runs that stopped for it or were paused were archived and rerun once
   (`fin_mm3/infra_first_attempt/`); T14/B stopped a second time and is scored as delivered. All 14 Biomni C runs
   then failed in ~9 s on the same limit; they were archived (`finC_mm3_infra_first_attempt/`) and rerun once after
   the quota returned, all completing normally.
4. **MiniMax T14/A** ended its own turn after 39 s with no service error; scored as delivered.
5. **qwen / Ollama sign-in error.** Ollama intermittently refused requests ("This model requires an Ollama account").
   Four A runs stopped on it with `turn.failed` within 20 s (T3, T7, T11, T14) and were rerun once
   (`fin_qwen/infra_first_attempt/`). T12/A was first also rerun, but its first attempt had ended with
   `turn.completed` and exit 0 after 2.8 s, which the rules score as delivered (Codex review). The first attempt was
   restored and scored (0, the same as the withdrawn rerun); the rerun is kept as withdrawn and unscored. Six other runs
   hit the error, reconnected and continued; they are scored as delivered. The cause is not known.
6. **Judge.** Seven MiniMax A verdicts in one judge repetition came back without a verdict; one retry filled all
   seven. No other judge call needed a retry.
7. **Solver failures scored as delivered.** Timeouts as tabled; qwen Biomni T1 hit LangGraph's recursion limit.
8. **Web-search instruction conflict (all 252 runs).** The pre-registration and launch settings enabled web search,
   but every TASK.md / QUESTION.txt written by the harness says "Web search is disabled". Some hosts issued search calls anyway
   (search event records in scored A/B runs: MiniMax 11, qwen 13; Sonnet and luna 0 in all three replicates). The
   wording was the same in every arm, but hosts may have responded to it differently by arm; the comparisons apply
   to the tested condition ("told search is disabled, search available"), and effects with search intended and
   enabled remain uncertain.
9. **Infrastructure item exclusions.** Items E1 and E2 (weight 5 each) were excluded as `INDETERMINATE_INFRA` in six
   runs after two failed director replays with matching submission hashes (temporary-file permission errors):
   luna r2 T2/A, T12/A, T11/B, T12/B; Sonnet r2 T7/B; qwen T14/B. Their denominators are 90, not 100.
10. **Analysis code.** The bootstrap script was written after the runs, before per-task results were read, and
   implements the pre-registered rule; arm-C comparisons were added later in the same script. Task pairing
   (T(2k−1), T(2k)) was checked against each question's DOI.

## What this does not show

- Not that the agent is harmful in general, nor that it is equivalent. Sonnet's point loss and luna's lack of gain coincide
  with more flagged deliveries; whether one causes the other is untested.
- Not equivalence: the CIs are wide (about ±25 points), and the strong hosts may have little headroom.
- MiniMax and qwen have one replicate each and are exploratory; MiniMax's results also depend on reruns after a quota
  stop.

## Next

- S-27 item verdicts may now be opened for diagnosis. S-27 then becomes a development set (D-287).
- Fix the over-blocking, rerun only the affected B tasks against the stored A/C baselines, and confirm on a fresh
  Codex-written task set.
