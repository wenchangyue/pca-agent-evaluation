---
{
  "name": "co_occurrence",
  "description": "Use when comparing two prespecified assayed genomic features in the same patients.",
  "kind": "task",
  "keywords": [
    "co-occurrence",
    "cooccurrence",
    "gene_pair",
    "BRCA2",
    "RB1",
    "codeletion"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Tabulate the joint occurrence of two binary genomic features at patient level.

## When not to use

Do not use for unassayed fusions, inferred germline status or independence across releases.

## Data and release choice

Choose one admitted release and check both molecular profiles. UA-0004 permits single-cohort Firehose analysis, not cross-release linkage.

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

1. Call `pca_find_data(method="genomic_association")` and inspect the selected dataset's sources.
2. Set `method="genomic_association"` and:
```json
{"mode":"gene_pair","feature_a":"BRCA2_deleted","feature_b":"RB1_deleted","feature_a_source":{"kind":"cna","gene":"BRCA2","cna_states":["-2","-1"]},"feature_b_source":{"kind":"cna","gene":"RB1","cna_states":["-2","-1"]}}
```
3. After explicit researcher approval, call `pca_run_analysis(question=question, dataset_id=dataset_id, method=method, parameters=parameters, researcher_approval=approval)`. Use the discovered dataset ID, a question naming it, and the actual researcher approval; never fabricate approval.
4. Read the contingency table and report both-assayed denominator, joint count, comparison direction and returned association statistics.

## Definitions the answer must state

Both feature definitions, CNA states/variant classes, patient inclusion, missingness, four cell counts and statistical comparison.

## Pitfalls

Missing data is not negative; both features must be assayed. The v0.3.0 overlap edges document the same patients in several TCGA-PRAD representations; one cannot independently validate another. Source: analysis/recipes.py and public_fetch.py.

## Must not claim

Co-occurrence or mutual exclusivity is not a mechanism, functional cooperation or causation.

## Labelling

Label completed, admitted tool outputs as agent-verified only within their recorded inputs and checks; automated checks are not expert scientific review. Label calculations performed outside that path "host-computed, not agent-verified".
