---
{
  "name": "portal_gdc",
  "description": "Use when selecting GDC resources and checking their release and access boundaries.",
  "kind": "database",
  "keywords": [
    "GDC",
    "Biotab",
    "BCR",
    "TCGA",
    "clinical"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Locate project-specific genomic files or clinical metadata and their access class.

## When not to use

Do not use this portal card as a dataset-use assessment or permission to download.

## Data and release choice

Preserve project, file identifiers, source release and access level. GDC Biotab BCR is admitted under UA-0002; recorded-race genomic comparisons under UA-0003 have specific linkage controls. Official entry: https://portal.gdc.cancer.gov/

## Steps

Use `pca_find_data(endpoint="BCR")` for the admitted route; inspect derivation and pinned file metadata. For broader requests verify access and use-specific admission before execution.

## Definitions the answer must state

Repository, study/dataset and release, access restrictions, patient/sample unit, assay availability, source verification date and admission for the intended use.

## Pitfalls

BCR from Biotab is not DFS/PFS. Files and patients are different units; linked TCGA representations are not independent validation. Sources: v0.3.0 resource_universe.tsv, overlap_edges.tsv and trusted upstream assessments.

## Must not claim

Do not claim all GDC files are open or admitted, or infer missing events as negative.

## Labelling

The source guidance is VERIFIED_SOURCE; this is not blanket data admission. Label outputs from admitted agent execution within its checks as agent-verified; label external calculations "host-computed, not agent-verified".
