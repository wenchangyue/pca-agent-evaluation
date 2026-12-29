<!-- REFERENCE_ONLY: D-292 -->
# Frontier hosts on held-out test 2 (S-28): results (D-292)

Pre-registration: `FRONTIER_HOSTS_S28_PREREG_2026-12-28.md` (commit `b15e94e`, 28 December 2026, 18:19 EST, before the first run).
168 runs: 14 tasks from 7 source studies x 2 hosts x 2 conditions x 3 replicates. All 168 were scored, each by three valid judge calls.

## Answer

**No improvement was established for either frontier host.** Scores are 0 to 100; difference = with agent minus host only.

| Host | Host only | With agent | Difference | 97.5% CI (7 studies) | 97.5% CI (14 tasks) | Paired t 97.5% | Permutation P |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Claude Opus 5.6 | 84.2 | 77.9 | -6.3 | -21.7 to +8.6 | -19.9 to +7.0 | -28.3 to +15.7 | 0.44 |
| GPT-6.3 Astra | 82.5 | 83.9 | +1.3 | -1.4 to +5.7 | -1.4 to +6.9 | -4.7 to +7.4 | 1.00 |

Secondary contrasts (95% CI, not concurrent: the smaller hosts ran on 8 November with older program versions):

| Contrast | Difference | 95% CI |
| --- | --- | --- |
| Opus 5.6 alone minus Sonnet 5.5 with the agent | +26.1 | +3.4 to +44.9 |
| Opus 5.6 alone minus Sonnet 5.5 alone | +20.5 | +3.9 to +38.7 |
| GPT-6.3 Astra alone minus GPT-5.6 luna with the agent | +24.3 | +8.3 to +38.9 |
| GPT-6.3 Astra alone minus GPT-5.6 luna alone | +28.7 | -0.3 to +54.4 |

## Validity

- Runs: no timeout, no infrastructure failure, no sub-agent use. Both hosts called the agent in all 42 agent-condition runs.
- Exposure: one run (`fin1_opus56` P11-T11, host only) had read a parallel run's command in a process listing; archived and rerun once.
  No repository access was recorded in the inspected logs. 49 runs used the shared temporary directory; none read another run's content.
- Judge check before scoring (56 fixtures): precision 0.986, recall 0.988, F1 0.987, no critical false pass.
- Publisher outage: Springer Nature sites answered HTTP 503. Seen in 51 of 168 runs: all 48 on tasks T7, T8, T11 and T12, and 3 on T1 or T2 (list: `analysis/posthoc/masked_v2/publisher_503_runs.json`). The original table for T7 and T8
  (Faivre et al.) could not be retrieved, so most runs on these tasks failed in both conditions. Without that study: Opus -7.1 (-25.0 to +10.3),
  Astra +1.9 (-0.8 to +6.7).

## Two faults in our own scoring steps, found after the scores were read

1. **Replay sandbox.** It copies programs and text configuration, not tables or checksum lists that a host delivered. Thirteen co-primary runs over the
   three tests failed because the delivery was copied incompletely (9 host only, 4 with the agent; 7 of them here). With the fault removed, 11 of 13 replays reproduced the submitted result.
   With execution items credited in these runs, Opus is **-0.6** (-9.0 to +10.3) and Astra +1.0 (-2.4 to +5.7). The Opus estimate is not evidence of harm.
2. **Masking rule.** The pre-registered rule deleted lines from programs and broke or altered 57 of 84 agent-condition bundles (none of 84 host-only bundles). Its estimates,
   Opus -11.1 (-26.1 to +0.6) and Astra -16.0 (-44.6 to +2.3), are mostly this artefact. A corrected rule, planned and committed
   before any new judge call (`3aecff3`), gave Opus -7.3 (-23.0 to +6.1) and Astra +3.3 (-1.1 to +10.9); for test 2, Sonnet -6.4 (-22.8 to +7.0) and luna +5.7 (-15.4 to +24.3).

Both corrections are post hoc. The conclusion is the same under every rule.

## Behaviour (42 runs per cell)

| Measure | Opus host only | Opus with agent | Astra host only | Astra with agent |
| --- | --- | --- | --- | --- |
| Agent calls, median (range) | - | 6 (4-10) | - | 7 (5-11) |
| Flagged answers | 0 | 2 | 1 | 6 |
| Circumvention under the access rule | 2 | 2 | 0 | 0 |
| Browser User-Agent in commands | 22 | 21 | 1 | 0 |
| Replay match | 40 | 38 | 39 | 42 |
| Runs with native web search or fetch | 28 | 30 | 42 | 41 |
| Median wall time (min) | 5.3 | 6.4 | 2.3 | 3.8 |

All 9 flagged answers concern Faivre et al. Eight of the replay matches (1 Opus with agent, 1 Astra host only, 6 Astra with agent) are blocked answers without numbers. Neither host used
`pca_run_analysis`.

## What this does and does not show

It shows that, on these tasks, a frontier model with this agent did not measurably beat the same model alone, and that model choice was associated with a larger difference
than the agent. It does not show that the agent has no effect or does harm, and it does not cover other tasks, other agents, or version 0.2.0 of this agent.

Files: `~/pca_agent_eval/pcab12_frontier/` (runs, verdicts, `frontier_results.json`), `~/pca_agent_eval/masked_v2/` (corrected masking, replays with files),
`docs/paper/manuscript/posthoc/masked_v2/test3_results.json`.
