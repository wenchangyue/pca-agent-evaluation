---
{
  "name": "portal_dbgap_ega",
  "description": "Use when selecting controlled-access dbGaP/EGA resources and checking their release and access boundaries.",
  "kind": "database",
  "keywords": [
    "dbGaP",
    "EGA",
    "controlled",
    "access",
    "germline"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Locate study descriptions when relevant data require controlled access.

## When not to use

Do not use this portal card as a dataset-use assessment or permission to download.

## Data and release choice

Record exact study/dataset version, data-use restrictions and access status. NOT_ADMITTED — guidance only. Public metadata discovery does not confer access to controlled files. Official entry: https://www.ncbi.nlm.nih.gov/gap/ and https://ega-archive.org/

## Steps

Inspect official metadata and the matching cohort card. Controlled raw files do not make the publication's supplementary per-patient tables unavailable; list them with `pca_lookup(source="supplementary_files", query=<DOI>)` before stopping. Identify the responsible access process and required researcher authorization. Stop at access or admission gates; do not acquire files using unrelated credentials or relabel them as local data.

## Definitions the answer must state

Repository, study/dataset and release, access restrictions, patient/sample unit, assay availability, source verification date and admission for the intended use.

## Pitfalls

Study-registration relations and patient-overlap evidence are not interchangeable (v0.3.0 resource_universe.tsv). Shared publication or accession links alone do not establish independent cohorts. Sources: v0.3.0 resource_universe.tsv, overlap_edges.tsv and trusted upstream assessments.

## Must not claim

Do not claim access approval, usable data or verified independence from public metadata alone.

## Labelling

The source guidance is VERIFIED_SOURCE; this is not blanket data admission. Label outputs from admitted agent execution within its checks as agent-verified; label external calculations "host-computed, not agent-verified".
