---
{
  "name": "data_not_available",
  "description": "Use when the requested dataset, endpoint or molecular definition is unavailable or not admitted.",
  "kind": "task",
  "keywords": [
    "missing",
    "unavailable",
    "not admitted",
    "partial",
    "fusion",
    "germline",
    "caller"
  ],
  "status": "VERIFIED_SOURCE"
}
---

**Pre-refusal checklist**

1. Is the data public? Then compute host-side and label it "host-computed, not agent-verified". Controlled raw data (EGA, dbGaP) do not make the paper's per-patient tables unavailable: open the files listed by `pca_lookup(source="supplementary_files", query=<DOI>)` first.
2. Is part of the definition available? Then give a labelled partial result.
3. Refuse only when the needed values exist solely in controlled files, or the definition cannot be built. One HTTP 403/404/429 is not a block. Never circumvent access controls; report a public file that refuses automated download by URL, as not retrieved, and ask the researcher to add it to the task directory.
4. State exactly what is missing.

## When to use

Deliver a precise gap or a labelled partial answer when the full requested analysis cannot run.

## When not to use

Do not refuse an independent answerable branch solely because another branch is blocked.

## Data and release choice

Use `pca_find_data` to compare definitions and unavailable sources.

## Default choices when unspecified

- Recurrence after prostatectomy: BCR, GDC Biotab (UA-0002). Report both `bcr_event_source` values: `patient_and_follow_up` (unchanged default) and `patient_table_only`.
- Disease-free survival: cBioPortal DFS in the named release. Without a named release, prefer Firehose Legacy DFS for completeness (494/500 versus PanCan 334/494); state diagnosis versus initial-treatment time origins. Progression/PFS: PanCan PFS. Never present OS as recurrence.
- Follow the named release; otherwise choose by endpoint completeness and state why. Never pool releases.
- Unqualified deletion/loss or amplification/gain: set `definition_scope="unqualified"`; report {-1,-2}/{-2} or {+1,+2}/{+2} as equally prominent co-primary definitions in the first paragraph, neither alone. Stated states: use `definition_scope="as_specified"` with those states; retain sensitivity.
- Mutation: `non_silent`; report classes. The implemented rule excludes Silent, Intron, 3'UTR, 5'UTR, 3'Flank, 5'Flank, IGR and RNA (`analysis/public_fetch.py`).
- Screens over more than one gene: use `multi_gene_screen`, prespecify the gene list, report the number of tests and Benjamini–Hochberg FDR, and treat hits as hypotheses.
- Before calling a cohort independent validation, call `pca_check_independence`. `NOT_INDEPENDENT` is not validation; unknown IDs or absent edges do not prove independence.
- Race: use GDC Biotab (UA-0003) and say "recorded race", not ancestry.

## Steps

1. Identify the missing requirement: access, source, release, field, assay, definition or admission. Refuse on access grounds only per checklist item 3 (for example individual germline genotypes held only in dbGaP/EGA); supplement summary counts can suffice, such as carrier counts for an odds ratio.
2. Public data outside the admitted set: the host computes it with source and version (checklist item 1). Lack of agent admission alone is not a reason to refuse. If the question names a cohort, answer for it; an admitted TCGA analysis is only a labelled supplement.
3. Examples include another cBioPortal release such as Cell 2015 `prad_tcga_pub`; the PanCan public structural-variant profile `prad_tcga_pan_can_atlas_2018_structural_variants` for fusions; and public expression. Verify fields, units, definition and access terms before computing.
4. Prefer a labelled partial result to refusal: state the narrower question, changed denominator and omitted components. Admitted analyses need approval and `pca_run_analysis` with the task skill's parameters.
5. Do not ingest databases merely because a card lists them. Agent execution still requires admission and approval, which host computation does not confer.

## Definitions the answer must state

Original question, missing requirement, available portion, modified denominator/definition, exact uncompleted component and calculation provenance.

## Pitfalls

Missing data is not wild type or negative. Composite recurrence cannot silently replace BCR/DFS/PFS.

## Must not claim

Do not present a partial caller set as the complete requested consensus, infer germline biallelic status from somatic data, or relabel public data as researcher-local to bypass admission.

## Labelling

Label admitted tool outputs agent-verified only within their recorded checks, which are not expert review; label other calculations "host-computed, not agent-verified".
