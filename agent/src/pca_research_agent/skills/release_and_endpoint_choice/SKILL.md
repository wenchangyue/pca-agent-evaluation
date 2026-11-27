---
{
  "name": "release_and_endpoint_choice",
  "description": "Use before choosing a release or endpoint for disease-free survival, BCR or a provisional-cohort question.",
  "kind": "task",
  "keywords": [
    "PTEN",
    "deletion",
    "disease-free",
    "survival",
    "provisional",
    "release",
    "DFS",
    "endpoint",
    "Firehose"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Resolve which cohort representation, event rule and time origin answer the question before analysis.

## When not to use

Do not select a release because its result is closer to an expected significant finding.

## Data and release choice

PanCan Atlas (`prad_tcga_pan_can_atlas_2018`, UA-0001) and Firehose Legacy/provisional (`prad_tcga`, UA-0004) are distinct representations. BCR uses GDC Biotab UA-0002. Never replace the requested release silently.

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

1. Call `pca_find_data(endpoint="DFS", method="survival_cox")` and compare endpoint definitions, completeness and accepted uses.
2. Match the question to the release and time origin. If the question leaves a consequential choice unresolved, state it before running.
3. For genomic survival follow `gene_alteration_vs_outcome`; for clinical survival follow `clinical_variable_vs_outcome`. Use their complete parameters with `pca_run_analysis` only after explicit approval.
4. Read the generated report to distinguish source coverage from the final complete-case analysis.

State the selected endpoint definition; undocumented PFS components are limitations, not grounds to rename PFS as BCR.

## Definitions the answer must state

Release ID, endpoint/event rule, censoring rule, time origin/unit, patient unit, recorded coverage and analyzed n.

## Pitfalls

Source coverage differs from complete-case analysis n. TCGA representations share patients. Sources: trusted UA endpoint definitions, SAME_LLM_V3_RESULTS_2026-10-15.md and v0.3.0 overlap edges.

## Must not claim

Do not call cross-release agreement independent validation or equate DFS/PFS/BCR. An association is not a mechanism.

## Labelling

Label completed, admitted tool outputs as agent-verified only within their recorded inputs and checks; automated checks are not expert scientific review. Label calculations performed outside that path "host-computed, not agent-verified".
