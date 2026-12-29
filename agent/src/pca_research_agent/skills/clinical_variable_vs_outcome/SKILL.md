---
{
  "name": "clinical_variable_vs_outcome",
  "description": "Use when relating a baseline clinical variable to a defined survival endpoint.",
  "kind": "task",
  "keywords": [
    "clinical",
    "age",
    "margin",
    "BCR",
    "survival",
    "exposure_groups"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Estimate patient-level baseline Cox associations with an explicitly defined outcome.

## When not to use

Do not use for time-varying exposure, competing-risk analysis or a prediction model.

## Data and release choice

Call `pca_find_data(endpoint="BCR", field="SURGICAL_MARGIN", method="survival_cox")`. BCR comes from GDC Biotab under UA-0002. Use its time origin: initial pathologic diagnosis.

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

1. Inspect the returned endpoint derivation and clinical example.
2. Set `method="survival_cox"` and:
```json
{"time":"BCR_MONTHS","event":"BCR_STATUS","exposure":"SURGICAL_MARGIN","covariates":[],"endpoint":"BCR","time_unit":"months","time_origin":"initial pathologic diagnosis","competing_events":false,"exposure_source":"clinical","exposure_groups":{"kind":"map","reference":"R0","groups":{"R0":["R0"],"R1":["R1"]}},"bcr_event_source":"patient_and_follow_up"}
```
3. After explicit researcher approval, call `pca_run_analysis(question=question, dataset_id=dataset_id, method=method, parameters=parameters, researcher_approval=approval)`. Use the discovered dataset ID, a question naming it, and the actual researcher approval; never fabricate approval.
4. Check exclusions, events, reference group, HR confidence interval and proportional-hazards diagnostics.


## Definitions the answer must state

BCR rule: earliest dated YES across patient/follow-up records; otherwise censor at last contact from a BCR-NO record. Exclude conflicting status, undated events, unknown status, missing or nonpositive times; never impute. State `bcr_event_source`: default `patient_and_follow_up`, and sensitivity `patient_table_only`, which excludes follow-up records. Report group n/events and all exclusions.

## Pitfalls

DFS, PFS and BCR are not interchangeable. Clinical missingness changes the analyzed cohort. Sources: UA-0002, analysis/gdc_biotab.py and analysis/recipes.py.


## Must not claim

An association is not a mechanism; unadjusted HRs are not independent prognostic effects.

## Labelling

Label completed, admitted tool outputs as agent-verified only within their recorded inputs and checks; automated checks are not expert scientific review. Label calculations performed outside that path "host-computed, not agent-verified".
