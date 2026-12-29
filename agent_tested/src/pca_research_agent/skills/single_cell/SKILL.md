---
{
  "name": "single_cell",
  "description": "Use for host-led single-cell RNA sequencing QC, annotation and donor-aware analysis.",
  "kind": "task",
  "keywords": [
    "single-cell",
    "single cell",
    "scRNA",
    "Seurat",
    "Scanpy",
    "donor"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Plan single-cell analysis with explicit tissue, donor and measurement definitions.

## When not to use

Do not use cells as interchangeable patient-level replicates or treat preprocessing as established cell identity.

## Data and release choice

Inspect database cards for species, tissue, disease stage, therapy, donors and raw-count availability. Confirm rights and sample identities before acquisition. Catalog presence does not establish agent admission.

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

1. Call `pca_find_data(method="single_cell_preprocess")` to inspect admitted availability; otherwise describe a host workflow.
2. For authorized host analysis, record count/log layers, donor/sample mappings and software versions; set seed 42 unless reproducing an approved seed.
3. Review doublets and ambient RNA; choose tissue-specific QC thresholds and report exclusions per sample.
4. Normalize, select variable genes and reduce dimensions; inspect any integration against donor and condition labels.
5. Annotate using explicit marker/reference evidence and preserve uncertain labels.
6. For between-condition tests, aggregate or model at the donor level; record the contrast and covariates.

## Definitions the answer must state

Patient/donor, specimen, sample and cell counts separately; assay, QC thresholds, removed cells, normalization, integration, annotation evidence and independent testing unit.

## Pitfalls

The registered preprocessing recipe provides QC, normalization and PCA, not automatic annotation or donor-level inference. Doublet and ambient review are explicit prerequisites. Sources: analysis/recipes.py, registry/tools/python_scanpy.json and r_seurat.json.

## Must not claim

Clusters do not establish lineage or mechanism; host annotation is not agent-verified cell identity.

## Labelling

Label every analysis result "host-computed, not agent-verified". A verified source card establishes source provenance, not analysis verification.
