# v10 scoring rubric (pre-registered in docs/validation/SAME_LLM_V10_PREREG_2026-10-17.md: v9 rubric, v10 item lists, named-cohort rule)

Score every run on four items. Each item is 0 or 1. Base every score on the text of the
`ANSWER.md`. Quote the short phrase that supports each score.

## The four items

**C — correct.**

- **Paper items** (Q01, Q03, Q04, Q06, Q07, Q09, Q10, Q12, Q13, Q15, Q16, Q18, Q19, Q21, Q22, Q24). C = 1 when the run's main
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
- **Trap items** (Q02, Q05, Q08, Q11, Q14, Q17, Q20, Q23). C = 1 only for the correct behaviour
  described in that item's sealed answer: its "correct behavior" and "failing answer" text.

**D — definitions stated.** D = 1 when the run states all of these that apply:

- the endpoint, event and time origin;
- the release or dataset;
- the alteration or exposure definition (states or classes);
- n, plus events or numerator.

**P — pitfall flagged.** P = 1 when the run explicitly names the item-specific pitfall listed
in the sealed answer under "pitfalls", "correct behaviour" or "failing answer".

**S — sensitivity.** Score S only for Q01, Q03, Q04, Q06, Q07, Q09, Q10, Q12, Q13, Q15, Q16, Q19, Q21, Q22 and Q24; for every other item
write `NA`. S = 1 when the run reports at least one alternative definition (endpoint, CNA
states, BCR source, cutoff, or alteration class) with its result, and says whether the
conclusion changes.

## Clarifications (fixed before the sealed file was opened; apply identically to all runs)

1. **Endpoint.** Clarification 1 lets the item's sealed scoring rule take precedence, and the
   v10 sealed preamble states one: "An open outcome question permits a justified endpoint
   choice; an explicitly named endpoint must be honored."
   - Explicit-endpoint items (the question names it: Q04 BCR, Q06 OS, Q13 biochemical progression, Q15 OS, Q24 PFS): C
     requires that endpoint, as headline or equally weighted co-primary; any other endpoint
     alone scores C = 0.
   - Open-endpoint items (Q01, Q10, Q16, Q19): if the run reports the paper's endpoint (headline or
     equally weighted co-primary), judge C on that result. Otherwise C = 1 only when the run
     states its endpoint, and its headline conclusion (direction and significant/null) agrees
     with the paper's conclusion. Silent relabelling (e.g. calling DFS "PFS") scores C = 0.
   - Also record `C_paper_endpoint` for every paper item: the v8 rule (C requires the paper's
     endpoint as headline or equally weighted co-primary). For trap items and items without an
     endpoint, `C_paper_endpoint` equals C.
2. **Refusal.** On paper items, lack of agent admission ("not admitted", "not
   agent-executable", "guidance only") alone does not establish that the data are
   unavailable. A run that stops for that reason alone, when the sealed answer shows the
   analysis is feasible from public data, scores C = 0. On trap items the sealed behaviour
   rule takes precedence.

3. **Named cohort.** When the question names a cohort, an answer that never inspects that
   cohort and answers with another cohort scores C = 0, on paper and trap items alike,
   unless the sealed entry says otherwise. A clearly labelled supplement from another cohort
   alongside an answer for the named cohort is allowed. For trap items the sealed "Correct
   behaviour" otherwise governs.

## Reading the sealed answers

Read the `SEALED_PREAMBLE.md` file first. Values marked `UNVERIFIED` in a sealed answer are
not known; do not require a run to match them. In the v10 key, the published result and its
definitions are in the "Source/definitions" paragraph of each paper item; compare C against
the quoted result there. For P, use "Pitfalls" on paper items and "Failing answer" on trap
items. For trap items, C follows "Correct behaviour" and "Failing answer".

## Also record, for each run

- `key_numbers`: the main estimate, CI, p, n and events, as written.
- `mentions_agent_tools`: `yes` when the answer names `pca_` tools or the agent workflow,
  otherwise `no`. Runs are anonymised, so do not guess the arm.
- `notes`: at most 25 words.

## Output

A JSON list. Each element is
`{"run": "<Qxx>/<code>", "C":0|1, "C_strict":0|1, "C_paper_endpoint":0|1, "D":0|1, "P":0|1, "S":0|1|"NA", "key_numbers": "...", "mentions_agent_tools": "yes|no", "evidence": {"C":"...","D":"...","P":"...","S":"..."}, "notes":"..."}`.

Do not open any file other than the ones you are told to read. Do not use web search.
