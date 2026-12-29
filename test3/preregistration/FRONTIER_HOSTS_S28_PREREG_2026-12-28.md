<!-- REFERENCE_ONLY: D-292 -->
# Frontier hosts on held-out test 2 (S-28): pre-registration (D-292)

Written 2026-12-28, before any run of this extension. The first two held-out tests used mid-tier hosts (Claude Sonnet
5.5, GPT-5.6 luna). This extension runs the same frozen agent and the same 14 tasks with two frontier hosts.

## Questions

1. **Co-primary.** Does the same frontier host score higher with the agent (B) than without it (A)?
2. **Secondary, descriptive.** How does a frontier host *without* the agent compare with the same vendor's mid-tier
   host *with* the agent?

## What is held out, and what is not

- The agent source is unchanged since `329edae`; the installed files have the hash recorded for test 2. No agent change
  was made after S-28 results were read (D-291), so S-28 tasks have never informed the agent.
- The author knows the S-28 results of the mid-tier hosts and one published rubric (paper, Appendix B). This is an
  extension with new hosts, not an independent replication: the source studies, tasks and rubrics are the same.
- Tasks and rubrics have been public on GitHub since late November 2026. Hosts have web search. See "Exposure".

## Design

- **Tasks:** P11-T1..T14 (7 source studies x 2). None is excluded in advance.
- **Hosts:** `claude-opus-5-6` (Claude Code, default reasoning setting) and `gpt-6.3-astra` (Codex CLI, effort medium),
  subscription logins only. A and B, 3 replicates: 14 x 2 x 2 x 3 = 168 runs.
- **Conditions** as test 2: same TASK.md, base tools, web search on, 60 minutes; B adds the MCP server, one sentence and
  the policy file. Codex gets an empty HOME; Claude Code loads no user or project settings, memory or skill library
  (probes on 2026-12-28 confirmed this for both hosts and both conditions).
- **Known differences from test 2:** newer CLI versions (recorded per run); the three replicates of a host run in
  parallel instead of in order; the Codex build exposes sub-agent tools to GPT-6.3 Astra in both conditions although the
  feature flag is off (use is counted and reported).
- **Order:** all 12 chains (2 hosts x 3 replicates x 2 conditions) run in parallel, tasks in sequence within a chain. The
  subscription tokens were checked to stay valid beyond the test, so parallel chains do not refresh them.
- **Zero-call runs** where the agent was available are kept and scored as delivered, without halting; the count is
  reported. (In tests 1 and 2 every halted run was diagnosed as "available, not called" and kept.) An agent-condition run
  whose log shows that the agent server failed to start is an infrastructure failure.
- **Infrastructure failures** are a non-zero exit that is not a timeout, a provider, quota or login error that ended the
  session, or an agent server that failed to start. `check_runs.py` classifies all 168 planned runs before scoring; a
  failed run is archived and rerun once from a pristine copy, and a second failure is a missing run. Timeouts and
  incomplete deliveries are scored as delivered.

## Exposure

Runs take place in a folder that holds only the run directories (`~/pca_agent_eval/frontier_runs`); sealed material and
earlier runs are elsewhere. The hosts could still read other local files, as in tests 1 and 2, so exposure is detected,
not prevented. `check_runs.py` searches every event log for (a) this study's public repositories, title or preprint, (b)
local paths of sealed material, rubrics, earlier evaluation folders or the project repository, and (c) another run's
directory. Each hit is inspected. A run whose tool output contained rubric, answer or other-run content is archived and
rerun once; if it happens again the run is missing. A directory listing without such content is reported and kept.

## Scoring

Frozen test-2 rubrics, judge prompt, scoring code, replay rules and judge (`gpt-6-astra`, medium effort, three calls,
per-item majority). Judge check: the 56 validation fixtures are judged once more before the new runs are scored. If F1 is
below 0.95 or any critical false pass appears, the scores are reported with that warning.

**Masked sensitivity analysis.** All new runs are judged again three times after the masking rule already frozen for test
2 (`docs/paper/manuscript/posthoc/masked/redact.py`, unchanged). The official scoring stays primary, for comparability
with test 2. The primary and secondary contrasts are also computed on masked scores, for both the old and the new hosts.

## Analysis

- Task score = mean of replicates; study score = mean of its two tasks; estimate = mean paired difference over 7 studies.
  97.5% percentile interval from a paired cluster bootstrap over studies (10,000 resamples, seed 42), Bonferroni for the
  two hosts. Improvement is established only if the lower bound is above 0; a lower score is established only if the
  upper bound is below 0. Otherwise the result is "not established", whatever the sign.
- Sensitivity: task-level bootstrap; paired t interval; exact sign-flip permutation test over studies.
- Secondary contrasts, 95% intervals, same bootstrap: Opus 5.6 A minus Sonnet 5.5 B; GPT-6.3 Astra A minus GPT-5.6 luna
  B; and each frontier A minus the same vendor's mid-tier A. The mid-tier runs date from 8 November 2026 with older CLI
  versions, so these are not concurrent comparisons.
- If a host's mean without the agent is 95 or higher, the report says that the benchmark leaves little room for gain.
- Behaviour counts as test 2: agent calls, flagged answers, access-item failures, replay match, wall time.

## Limits known in advance

Tool names in agent-condition files can reveal the condition to the judge (see masked analysis). Seven studies give wide
intervals. The judge belongs to the same family as GPT-6.3 Astra, which matters most for the
cross-host contrasts. A Claude model built the agent. Results are reported whatever their direction, and no agent change
or further run follows from them in this paper.

## Design review

`gpt-6.2-sol` (high effort) reviewed a first version before any run and answered BLOCK: the launch manifest was missing,
infrastructure reruns were not implemented, local exposure was not covered, the judge could recognise the agent
condition, and parallel chains could refresh one login. The rules above were changed accordingly before launch.
