---
{
  "name": "alteration_frequency",
  "description": "Use when estimating the frequency of a prespecified gene alteration in one cohort.",
  "kind": "task",
  "keywords": [
    "frequency",
    "mutation",
    "CNA",
    "shallow",
    "deep",
    "deletion",
    "PPP2R2A"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Count patients carrying a specified mutation or CNA definition among assayed eligible patients.

## When not to use

Do not use a two-gene association test for a one-gene proportion, or infer germline status from somatic data.

## Data and release choice

Select the requested representation explicitly; Firehose Legacy/provisional and PanCan calls can differ. Use only a use-matched admitted dataset.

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

1. Call `pca_find_data(gene="PPP2R2A", method="genomic_association")`.
2. For shallow deletion set `method="genomic_association"` and:
```json
{"mode":"gene_frequency","gene":"PPP2R2A","kind":"cna","cna_states":[-1]}
```
For mutation instead use `{"mode":"gene_frequency","gene":"SPOP","kind":"mutation","variant_classes":"non_silent"}`. Freeze the definition before execution.
3. After explicit researcher approval, call `pca_run_analysis(question=question, dataset_id=dataset_id, method=method, parameters=parameters, researcher_approval=approval)`. Use the discovered dataset ID, a question naming it, and the actual researcher approval; never fabricate approval.
4. Report numerator, assayed denominator, exclusions, proportion and reported uncertainty.

## Definitions the answer must state

Patient versus sample unit, release, selected primary sample rule, molecular profile, variant classes/CNA states, numerator and denominator.

## Pitfalls

- Several samples per patient (common in metastatic or rapid-autopsy cohorts): collapse to unique patients (any-sample-positive, or a prespecified index sample), report samples and patients separately, and never divide by sample counts. Unassayed patients are unknown, not negative.
Missing data is not wild type or negative. The study patient total is not necessarily the assayed denominator. The v0.3.0 overlap edges document the same patients in several TCGA-PRAD representations; one cannot independently validate another. Sources: analysis/public_fetch.py and analysis/recipes.py.

## Must not claim

Do not report paper-derived counts as calculated results or label shallow deletion biallelic loss.

## Labelling

Label completed, admitted tool outputs as agent-verified only within their recorded inputs and checks; automated checks are not expert scientific review. Label calculations performed outside that path "host-computed, not agent-verified".
