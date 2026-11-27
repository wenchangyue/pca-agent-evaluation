---
{
  "name": "group_difference",
  "description": "Use when comparing alteration frequencies between recorded clinical groups such as recorded race.",
  "kind": "task",
  "keywords": [
    "group",
    "difference",
    "recorded",
    "race",
    "gene_by_group",
    "mutation"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Compare a prespecified alteration between categories recorded in the source table.

## When not to use

Do not reinterpret recorded race as genetic ancestry or race effects as biological causation.

## Data and release choice

Use `pca_find_data(field="race", method="genomic_association")`. The GDC Biotab race route is UA-0003 with its authorized UA-0001 linkage; do not join Firehose Legacy.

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

1. Inspect the returned dataset ID, group values, completeness and admitted uses.
2. Set `method="genomic_association"` and:
```json
{"mode":"gene_by_group","gene":"SPOP","kind":"mutation","group_column":"race","variant_classes":"non_silent","groups":["BLACK OR AFRICAN AMERICAN","WHITE"]}
```
3. After explicit researcher approval, call `pca_run_analysis(question=question, dataset_id=dataset_id, method=method, parameters=parameters, researcher_approval=approval)`. Use the discovered dataset ID, a question naming it, and the actual researcher approval; never fabricate approval.
4. Report per-group assayed n, altered counts, exclusions and the returned comparison direction; disclose unadjusted comparisons.

## Definitions the answer must state

Recorded field and categories, source release, patient unit, alteration definition, reference/comparison groups and per-group missingness.

## Pitfalls

PanCan RACE 156/494; GDC Biotab race 486/500 (`pca_find_data` completeness, 2026-10-15). Prefer Biotab race (UA-0003). These verified field counts are not necessarily linked, assayed analysis denominators. Missing data is not negative.

## Must not claim

An association is not a mechanism. Do not claim genetic ancestry, inherent group biology or population representativeness.

## Labelling

Label completed, admitted tool outputs as agent-verified only within their recorded inputs and checks; automated checks are not expert scientific review. Label calculations performed outside that path "host-computed, not agent-verified".
