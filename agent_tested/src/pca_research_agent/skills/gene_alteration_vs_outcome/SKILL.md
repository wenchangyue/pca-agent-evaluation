---
{
  "name": "gene_alteration_vs_outcome",
  "description": "Use when relating a gene mutation, deletion or alteration to a defined survival outcome.",
  "kind": "task",
  "keywords": [
    "gene",
    "PTEN",
    "deletion",
    "disease-free",
    "survival",
    "outcome",
    "DFS",
    "provisional"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Compare patient-level survival between prespecified alteration groups.

## When not to use

Do not use for a mechanism, germline biallelic status inferred from somatic calls, or individual treatment decisions.

## Data and release choice

Use `release_and_endpoint_choice` first. PanCan Atlas is `prad_tcga_pan_can_atlas_2018` (UA-0001); Firehose Legacy/provisional is `prad_tcga` (UA-0004). BCR uses GDC Biotab under UA-0002, not a renamed DFS field.

## Default choices when unspecified

Apply relevant rules before analysis; defaults do not grant admission.

- Recurrence after prostatectomy: BCR, GDC Biotab (UA-0002). Report both `bcr_event_source` values: `patient_and_follow_up` (unchanged default) and `patient_table_only`.
- Disease-free survival: cBioPortal DFS in the named release. Without a named release, prefer Firehose Legacy DFS for completeness (494/500 versus PanCan 334/494); state diagnosis versus initial-treatment time origins. Progression/PFS: PanCan PFS. Never present OS as recurrence.
- Unspecified endpoint ("prognosis", "outcome", "survival" with no type): the tool runs every admitted endpoint of the chosen release (PanCan: OS, PFS, DFS; Firehose: OS, DFS) as equally weighted co-primary analyses; `endpoint_scope="as_specified"` turns it off. Report all in the first paragraph with n and events; do not pick the endpoint with the best p.
- Named cohort that is not agent-executable: answer for that cohort with labelled host computation; an admitted TCGA analysis is a supplement, never a replacement.
- Follow the named release; otherwise choose by endpoint completeness and state why. Never pool releases.
- Unqualified deletion/loss or amplification/gain: set `definition_scope="unqualified"`; report {-1,-2}/{-2} or {+1,+2}/{+2} as equally prominent co-primary definitions in the first paragraph, neither alone. Stated states: use `definition_scope="as_specified"` with those states; retain sensitivity.
- Unspecified alteration: set `definition_scope="unqualified"`; the tool reports mutation-only and mutation (non-silent) OR CNA {−2,+2} as co-primary. Report both. If a definition yields zero carriers, report it and widen as a labelled sensitivity; never stop there. `gene_frequency` is exempt from automatic widening: zero is a valid frequency.
- Mutation: `non_silent`; report classes. The implemented rule excludes Silent, Intron, 3'UTR, 5'UTR, 3'Flank, 5'Flank, IGR and RNA (`analysis/public_fetch.py`).
- Screens over more than one gene: use `multi_gene_screen`, prespecify the gene list, report the number of tests and Benjamini–Hochberg FDR, and treat hits as hypotheses.
- Before calling a cohort independent validation, call `pca_check_independence`. `NOT_INDEPENDENT` is not validation; unknown IDs or absent edges do not prove independence.
- Race: use GDC Biotab (UA-0003) and say "recorded race", not ancestry.

## Steps

1. Call `pca_find_data(endpoint="DFS", gene="PTEN", method="survival_cox")`; inspect release, coverage and admission.
2. Set `method="survival_cox"`. Start from the selected entry's complete survival example (time, event, endpoint, time_unit, time_origin, covariates, competing_events). For a prespecified deletion comparison, replace exposure fields with:
```json
{"exposure":"PTEN_CNA","exposure_source":{"kind":"cna","gene":"PTEN"},"exposure_groups":{"kind":"map","reference":"not_deleted","groups":{"deleted":["-2","-1"],"not_deleted":["0","1","2"]}}}
```
3. After explicit researcher approval, call `pca_run_analysis(question=question, dataset_id=dataset_id, method=method, parameters=parameters, researcher_approval=approval)`. Use the discovered dataset ID, a question naming it, and the actual researcher approval; never fabricate approval.
4. Inspect exclusions, group/event counts, HR direction, confidence interval and proportional-hazards diagnostics in the report.


## Definitions the answer must state

Dataset/release, patient unit, alteration states, reference group, event/censoring definition, time origin/unit, covariates, n and events per group, missingness and exclusions.

## Pitfalls

Missing data is not wild type or negative. Shallow and deep deletion are distinct states. The v0.3.0 overlap edges document the same patients in several TCGA-PRAD representations; one cannot independently validate another. Sources: analysis/recipes.py and SAME_LLM_V3_RESULTS_2026-10-15.md.


## Must not claim

An association is not a mechanism; a hazard ratio does not establish causation or individual prognosis.

## Labelling

Label completed, admitted tool outputs as agent-verified only within their recorded inputs and checks; automated checks are not expert scientific review. Label calculations performed outside that path "host-computed, not agent-verified".
