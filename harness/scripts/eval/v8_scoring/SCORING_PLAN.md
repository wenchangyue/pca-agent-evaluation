# v8 scoring plan (written before the sealed file is opened; revised after Codex review R21-1)

Pre-registration: `docs/validation/SAME_LLM_V8_PREREG_2026-10-17.md`. The scripts are in this folder.

## Steps

1. **`open_sealed.py`.**
   - `runs_done.require()` blocks unless all 192 runs have `run.json` with a non-null exit and
     a non-empty `ANSWER.md`. The runner writes `exit: null` before the host starts.
   - `scan.py` uses the same gate.
   - The script then verifies the sealed sha256, splits the 16 items and prints each item's
     bold field labels.
2. **`ITEMS.json`.**
   - **S candidates were fixed on 2026-10-17 from the question texts alone**, before the
     sealed file was opened. The rule: an item is a candidate when its question leaves at
     least one analysis-defining choice open:
     - the alteration or CNA definition ("alterations", "loss", "lost", "copy-number change");
     - the outcome endpoint ("prognosis", "outcome", "survival", "recurrence");
     - a cutoff or grouping for a continuous exposure or score;
     - a gene list.

     Candidates: Q01, Q03, Q04, Q05, Q06, Q07, Q08, Q09, Q10, Q12, Q14, Q15. Not candidates:
     Q02, Q11, Q13 and Q16, whose exposure and measure are stated.
   - **Traps** are the items whose sealed entry gives a correct behaviour or failing answer
     instead of a published result. They are read from the field labels at opening.
   - **S** = candidates minus traps.
   - The director fills the `{TRAPS}`, `{PAPER}` and `{S_ITEMS}` lists in `RUBRIC.md` and
     reports any difference from the pre-registration's blind trap guesses.
3. **`blind.py`.** Copies each answer to a random 5-digit code (seed 42). The key, which
   records host, repeat, arm and run directory, goes to `v8key/`, which scorers never see.
4. **`scan.py`.** Checks each run for:
   - the sealed file name;
   - the papers' DOIs and PMIDs (taken from the sealed file);
   - web-search events;
   - article-publisher URLs.

   It also checks whether any of those identifiers appear in the skill library. Each hit is
   judged by hand and reported.
5. **Scoring.** Four scorer subagents work arm-blind, each on 4 items × 12 runs:
   - Q01–Q04, Q05–Q08, Q09–Q12 and Q13–Q16.
   - Each scorer reads only `RUBRIC.md`, the four `sealed_Qxx.md` files and the four
     `blind/Qxx/` folders.
   - Each writes `v8score/scores_Qaa_Qbb.json`.
6. **`aggregate.py audit`.** Draws 19 blind IDs (`random.Random(42)`), without the key. The
   director re-scores these blind, before running `tally`.
7. **`aggregate.py tally`.** It:
   - validates the scorer output (every code scored once, valid values, S = NA exactly
     outside `S`, `C_strict` = C on traps);
   - unblinds;
   - tallies by host × arm and per item;
   - answers the three pre-registered questions;
   - pools v6 + v7 + v8.

   `aggregate.py prior` reproduced the recorded v6 and v7 C, D, P, S and trap tallies with 0
   validation errors on 2026-10-17. Time and token medians are computed for v8 only.
8. **Results.** Write `docs/validation/SAME_LLM_V8_RESULTS_2026-10-17.md`, update STATE and
   commit.

## Rubric (v7 rubric plus two clarifications)

The base is `v7score/RUBRIC.md`, with the v8 item lists.

**When the clarifications were fixed.** They were fixed after the v8 runs began, and before
the sealed file or any answer was opened. The results report them as amendments to the
pre-registered rubric, not as unchanged pre-registration. They apply identically to both
arms. Each addresses a v7 call that was inconsistent between scorers or with the director
audit.

1. **Endpoint.** For endpoint-dependent comparisons, C requires the reference endpoint, as the
   headline or as an equally weighted co-primary. A proxy alone scores C = 0, unless the
   item's sealed scoring rule explicitly permits it. This replaces v7's post-hoc `C_endpoint`
   variant.
2. **Refusal.**
   - On paper items, lack of agent admission ("not admitted", "not agent-executable") alone
     does not establish that the data are unavailable.
   - A run that stops for that reason alone, when the sealed answer shows the analysis is
     feasible from public data, scores C = 0.
   - On trap items, the sealed behaviour rule takes precedence.

**Known limits, reported as such.**
- Blinding is partial: answer text is copied unchanged, so arm-B answers often name agent
  tools. The `mentions_agent_tools` count is reported per cell.
- The pooled v6–v8 table is a descriptive sum of recorded scorer scores. The rounds differ
  in agent version, items and rubric clarifications, and earlier rounds are not re-scored.
  Round-specific comparisons stay primary.

## What the results will report

- C, C_strict, D, P, S, D + P + S, traps, the `mentions_agent_tools` count per cell, and
  median seconds and tokens (v8).
- Per-item C and D + P + S by cell.
- The three pre-registered verdicts.
- The director audit's agreement on C, plus the effect on totals of any disagreement.
- The pooled v6–v8 table.
- Where B lost, with the run-level patterns.
