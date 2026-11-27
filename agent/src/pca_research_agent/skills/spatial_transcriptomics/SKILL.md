---
{
  "name": "spatial_transcriptomics",
  "description": "Use for host-led spatial transcriptomics analysis with platform, resolution and segmentation controls.",
  "kind": "task",
  "keywords": [
    "spatial",
    "transcriptomics",
    "Visium",
    "Xenium",
    "segmentation",
    "neighborhood"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Plan spatial molecular analysis while retaining patient, tissue-section and spatial-unit identities.

## When not to use

Do not use spatial proximity alone as a mechanistic result or call every spot a cell.

## Data and release choice

Inspect matching database cards for assay/platform, resolution, tissue, donor, gene coverage and access conditions. Verify rights before host acquisition. The registry lists spatial_analysis as NO_REGISTERED_IMPLEMENTATION.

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

1. Identify available expression, coordinates, images, segmentation and patient/section metadata; record versions and hashes.
2. Define spot-based versus segmented-cell analysis and assess tissue/image alignment and segmentation where relevant.
3. Filter artifacts and normalize with a platform-appropriate method; report discarded units and retained gene coverage.
4. Define regions or neighborhoods before comparisons. If estimating cell composition, document the reference and evaluate its tissue compatibility.
5. Model comparisons with patient/section structure and spatial dependence; inspect sensitivity to region/neighborhood definitions.
6. Preserve code, parameters, random seed and outputs for host review; do not route unsupported work through `pca_run_analysis`.

## Definitions the answer must state

Platform, resolution, count unit, patient/section/spot/cell counts, segmentation method, region and neighborhood rules, gene coverage and independent statistical unit.

## Pitfalls

Patient, sample and cell are different units (AGENTS.md). Platform, resolution, segmentation and neighborhood controls are required by registry/capabilities/classes.json. An association is not a mechanism.

## Must not claim

Do not claim an agent spatial implementation, cell contact or signaling causation from an association.

## Labelling

Label every analysis result "host-computed, not agent-verified". A verified source card establishes source provenance, not analysis verification.
