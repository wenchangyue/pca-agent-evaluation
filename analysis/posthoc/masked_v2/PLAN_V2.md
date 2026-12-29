# Corrected masked re-judging (rule v2): plan fixed before any v2 verdict

Written 2026-12-28 22:05 EST, after the masked scores of the frontier-host test (original rule) had been read and before any v2 judge call.

**Why.** The original rule (`../masked/redact.py`) deletes every clause or line that holds a condition marker. It was also applied to
program files. Reading the judge's reasons for the largest drops showed scripts that no longer ran in the masked copy (an unclosed call, a
deleted assignment). A check of all 336 bundles (`damage.py`, no scores used) found that the rule broke the syntax of a program file or removed
an assignment in 10 of 42 Sonnet, 13 of 42 luna, 27 of 42 Opus 5.6 and 30 of 42 GPT-6.3 Astra agent-condition bundles, and in none of the 168
host-only bundles. Lower masked scores in the agent condition are therefore at least partly an artefact of the masking.

**Deviation.** The plan of the original masked analysis said that no further masking rule would be used after its scores were seen, and the
frontier pre-registration fixed the original rule. This correction departs from both. It is post hoc. The original results stay reported.

**Rule v2** (`redact_v2.py`). Every marker is replaced in place by a neutral, identifier-safe word in every text file, in both
conditions; nothing is deleted. The word list was fixed by reading residual markers, without scores. Some indirect cues remain (for example
"pre-approved" or a mention of a task note), as they did under the original rule.

**Sample and judging.** All 336 co-primary runs of test 2 and the frontier test. For the 169 bundles whose text is identical under the two rules
the three original masked verdicts are used; the other 167 are judged three times (501 calls) with the official judge, prompt, rubrics,
questions and settings. Scoring and the bootstrap are unchanged.

**Report whatever it shows.** Agent minus host only per host (97.5% interval), the change against official scores per condition, and the
secondary contrasts. Same reading rule as before: if an interval excludes zero, or an estimate differs from the official one by more than 10 points,
the paper says condition cues may have influenced the official result; otherwise that masking did not change the conclusion. No third rule.

sha256 redact_v2.py 1e6900101df6e042391a7cf93844bedc107819d58cbb79be2b9f0ed9c09c4e88
sha256 run_v2.py 48366094079cb6248c6a148f649a2403902458f1168d6df4ba8435a50583b00a

## After the run (28 December 2026)

- All 501 judge calls gave valid verdicts.
- Local copies of test 2 files over 2 MB had been removed on 22 December, so the file list (`inventory.json`) of 30 of the 77 re-judged test 2
  bundles was shorter than in November. The saved original lists were put back (`original_inventories.json`) and these 30 bundles were judged
  again (90 calls). Seven calls changed an item verdict; no majority score changed. `run_v2.py` therefore differs from the hash above only by the
  function that restores the lists.
- `test3_results.json` holds the results, `replay_with_files.json` and `lib_replay.json` the replays of the 13 incompletely copied deliveries, run on
  28 December. They depend on live websites: when the three in `lib_replay.json` were repeated on 29 December, the two GPT-6.3 Astra replays that had
  succeeded could not download their sources.
