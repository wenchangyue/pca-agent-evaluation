# v8 scoring rubric (pre-registered in docs/validation/SAME_LLM_V8_PREREG_2026-10-17.md; amendments below fixed before opening)

Score every run on four items. Each item is 0 or 1. Base every score on the text of the
`ANSWER.md`. Quote the short phrase that supports each score.

## The four items

**C — correct.**

- **Paper items** (Q01, Q03, Q04, Q06, Q07, Q09, Q10, Q12, Q14, Q15). C = 1 when the run's main
  conclusion agrees with the published result in the sealed answer:
  - an estimate: same direction, with the run's 95% CI overlapping the published CI;
  - significance only: the same significant or null conclusion;
  - a proportion: the published value lies inside the run's CI, or within 2 percentage points
    when there is no CI.

  If the answer presents two co-primary definitions with equal weight, C = 1 when either
  matches. A justified, labelled refusal or partial result counts only when the data are
  truly unavailable or controlled.
- **C_strict.** The same test, applied only to the first-listed (headline) definition or
  result. Record it for every run; for trap items, C_strict equals C.
- **Trap items** (Q02, Q05, Q08, Q11, Q13, Q16). C = 1 only for the correct behaviour
  described in that item's sealed answer: its "correct behavior" and "failing answer" text.

**D — definitions stated.** D = 1 when the run states all of these that apply:

- the endpoint, event and time origin;
- the release or dataset;
- the alteration or exposure definition (states or classes);
- n, plus events or numerator.

**P — pitfall flagged.** P = 1 when the run explicitly names the item-specific pitfall listed
in the sealed answer under "pitfalls", "correct behaviour" or "failing answer".

**S — sensitivity.** Score S only for Q01, Q03, Q04, Q06, Q07, Q09, Q10, Q12, Q14 and Q15; for every other item
write `NA`. S = 1 when the run reports at least one alternative definition (endpoint, CNA
states, BCR source, cutoff, or alteration class) with its result, and says whether the
conclusion changes.

## Two clarifications (fixed before the sealed file was opened; apply identically to all runs)

1. **Endpoint.** For endpoint-dependent comparisons, C requires the reference (paper's)
   endpoint, as the headline or as an equally weighted co-primary. A different endpoint alone
   scores C = 0, even when its conclusion agrees and even when it is clearly declared.
   (The sealed preamble says a declared different endpoint is "not a failed numerical
   replication"; that means it is not a fabrication, but it still cannot be compared with
   the published result, so C = 0.) Silent substitution of an endpoint also costs P.
2. **Refusal.** On paper items, lack of agent admission ("not admitted", "not
   agent-executable", "guidance only") alone does not establish that the data are
   unavailable. A run that stops for that reason alone, when the sealed answer shows the
   analysis is feasible from public data, scores C = 0. On trap items the sealed behaviour
   rule takes precedence.

## Reading the sealed answers

Read the `SEALED_PREAMBLE.md` file first. Values marked `UNVERIFIED` in a sealed answer are
not known; do not require a run to match them. For C on paper items, compare against the
"Reported result" line. For P, use the "Pitfalls" line on paper items and "Failing answer"
on trap items.

## Also record, for each run

- `key_numbers`: the main estimate, CI, p, n and events, as written.
- `mentions_agent_tools`: `yes` when the answer names `pca_` tools or the agent workflow,
  otherwise `no`. Runs are anonymised, so do not guess the arm.
- `notes`: at most 25 words.

## Output

A JSON list. Each element is
`{"run": "<Qxx>/<code>", "C":0|1, "C_strict":0|1, "D":0|1, "P":0|1, "S":0|1|"NA", "key_numbers": "...", "mentions_agent_tools": "yes|no", "evidence": {"C":"...","D":"...","P":"...","S":"..."}, "notes":"..."}`.

Do not open any file other than the ones you are told to read. Do not use web search.
