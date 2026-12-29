---
{
  "name": "multi_gene_screen",
  "description": "Use for a prespecified screen over multiple genes with Benjamini\u2013Hochberg FDR and hypothesis-labelled hits.",
  "kind": "task",
  "keywords": [
    "screen",
    "multiple genes",
    "FDR",
    "Benjamini",
    "Hochberg",
    "gene list"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Screen more than one gene for a defined association, frequency comparison or expression contrast.

## When not to use

Do not use a screen to certify a mechanism, a clinical prediction model or independent validation.

## Data and release choice

Choose one use-matched dataset/release with the relevant task skill. Check assayed coverage and patient identities. Existing admission and researcher approval remain required for agent execution.

## Default choices when unspecified

Apply relevant rules before analysis; defaults do not grant admission.

- Recurrence after prostatectomy: BCR, GDC Biotab (UA-0002). Report both `bcr_event_source` values: `patient_and_follow_up` (unchanged default) and `patient_table_only`.
- Disease-free survival: cBioPortal DFS in the named release. Without a named release, prefer Firehose Legacy DFS for completeness (494/500 versus PanCan 334/494); state diagnosis versus initial-treatment time origins. Progression/PFS: PanCan PFS. Never present OS as recurrence.
- Unspecified endpoint ("prognosis", "outcome", "survival" with no type): the tool runs every admitted endpoint of the chosen release (PanCan: OS, PFS, DFS; Firehose: OS, DFS) as equally weighted co-primary analyses; `endpoint_scope="as_specified"` turns it off. Report all in the first paragraph with n and events; do not pick the endpoint with the best p.
- Named cohort that is not agent-executable: answer for that cohort with labelled host computation; an admitted TCGA analysis is a supplement, never a replacement.
- Follow the named release; otherwise choose by endpoint completeness and state why. Never pool releases.
- Unqualified deletion/loss or amplification/gain: set `definition_scope="unqualified"`; report {-1,-2}/{-2} or {+1,+2}/{+2} as equally prominent co-primary definitions in the first paragraph, neither alone. Stated states: use `definition_scope="as_specified"` with those states; retain sensitivity.
- Mutation: `non_silent`; report classes. The implemented rule excludes Silent, Intron, 3'UTR, 5'UTR, 3'Flank, 5'Flank, IGR and RNA (`analysis/public_fetch.py`).
- Screens over more than one gene: use `multi_gene_screen`, prespecify the gene list, report the number of tests and Benjamini–Hochberg FDR, and treat hits as hypotheses.
- Before calling a cohort independent validation, call `pca_check_independence`. `NOT_INDEPENDENT` is not validation; unknown IDs or absent edges do not prove independence.
- Race: use GDC Biotab (UA-0003) and say "recorded race", not ancestry.

## Steps

1. Prespecify the gene list, endpoint, exposure definitions, contrast, covariates, statistical unit and test family before seeing results.
2. Use the appropriate existing recipe for each supported comparison, preserving the same definitions. Unsupported host calculations must retain code and provenance.
3. Report the number of planned and actually performed tests, failed/unavailable tests and exclusions. Do not count missing measurements as negative results.
4. Apply Benjamini–Hochberg correction across the prespecified family of completed tests; retain every raw p value and adjusted FDR value, including non-hits. State the FDR threshold before selecting hits.
5. Report effect sizes, uncertainty, per-test n and events where applicable. Keep primary tests distinct from sensitivity analyses and state each correction family.
6. Label hits as hypotheses. Before independent validation, check cohort independence and inspect unresolved identities.

## Definitions the answer must state

Frozen gene list, dataset/release, statistical unit, comparison direction, test family and number, raw p, Benjamini–Hochberg FDR, selection threshold, missingness and per-test n.

## Pitfalls

Selecting genes or definitions after inspecting significance biases the screen. Correlated genes and shared patients do not constitute independent replication. Sources: D-265, analysis/recipes.py and the existing expression_and_pathway task skill.

## Must not claim

A screen does not establish causality, mechanism or validated biomarkers. FDR correction does not remove confounding.

## Labelling

Label admitted tool results agent-verified only within recorded checks. Label host calculations "host-computed, not agent-verified". Report all hits as hypotheses.
