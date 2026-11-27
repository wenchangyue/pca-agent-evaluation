# Masked re-judging of test 2 (post hoc, co-author item 3) — plan fixed before the full run

Written 2026-11-26, before any masked score was computed. One pilot judge call (fin1_sonnet P11-T1, host-only)
was made to confirm the judge still runs; its score was not inspected.

**Question.** Did the judge score agent-condition runs differently because their files revealed the condition?

**Why.** The official bundle removed agent notes, tool-run folders and model/arm names, but the hosts' own reports
and code still named the agent's tools and policy file. In 69 of 84 agent-condition bundles a masking rule fired
(7 of 84 host-only, path names only). After masking, generic marker words remained in 14 agent-condition and 15
host-only bundles (vendored code, paper text, HTTP headers).

**Masking (redact.py, sha256 3a9dec14...).** Phrase-level: removes the clause containing the policy file name, the
agent's tool names, "admitted"/"agent catalog"/"agent-verified" labels, `ASSOCIATION_ONLY` and approval notes;
replaces evaluation paths; renames approval keys in JSON (JSON stays valid). Tables untouched. Applied to every bundle
in both conditions. Agent-condition reports lost a median 4.8% of characters (max 16.7%); host-only 0%.

**Sample.** All 168 scheduled co-primary runs of test 2 (2 hosts x 14 tasks x 3 replicates x 2 conditions).

**Judging.** Same as official: process_bench.judge (GPT-6 Astra, medium effort, isolated Codex home, no web search),
same judge prompt, rubric and question files; three independent calls per run (m1, m2, m3).

**Scoring.** Same as pcab11/score_majority.py: invalid verdicts dropped, INDETERMINATE_INFRA kept only with two
recorded failed replays, per-item majority, no majority = FAIL; same rubric (frozen, as-is access rule).

**Outputs.** (1) For each host, B - A by the pre-registered primary method (7 study blocks, 10,000 paired bootstrap
resamples, seed 42, 97.5% CI) on masked scores, next to the same computation on official scores (check: must give
-5.6 and +4.4). (2) Mean masked-minus-official change per condition and host; masking bias in B - A = change(B) - change(A).
Re-judging adds judge noise to both conditions equally.

**Interpretation fixed now.** Report the masked estimates and intervals whatever they show. If the masked interval for
a host excludes zero, or the masked estimate differs from the official one by more than 10 points, the paper says the
official result may have been influenced by unmasked condition cues; otherwise it says masking did not change the
conclusion. No further masking rules or re-runs after seeing masked scores.
