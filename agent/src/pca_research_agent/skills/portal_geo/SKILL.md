---
{
  "name": "portal_geo",
  "description": "Use when selecting GEO resources and checking their release and access boundaries.",
  "kind": "database",
  "keywords": [
    "GEO",
    "GSE",
    "GSM",
    "expression",
    "single-cell"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Discover expression studies and inspect study/sample descriptions for a suitable question.

## When not to use

Do not use this portal card as a dataset-use assessment or permission to download.

## Data and release choice

Preserve series/sample identifiers, platform, processed versus raw files, organism, disease/treatment and access terms. NOT_ADMITTED — guidance only unless a use-matched trusted assessment is present. Official entry: https://www.ncbi.nlm.nih.gov/geo/

## Steps

Find a matching cohort card; inspect official study and sample metadata, confirm available files and patient/sample mapping, then plan the expression or single-cell host workflow.

## Definitions the answer must state

Repository, study/dataset and release, access restrictions, patient/sample unit, assay availability, source verification date and admission for the intended use.

## Pitfalls

A repository record is not necessarily an independent cohort. Eligibility and relationship evidence have distinct meanings in v0.3.0 resource_universe.tsv; unresolved eligibility is not a negative result. Sources: v0.3.0 resource_universe.tsv, overlap_edges.tsv and trusted upstream assessments.

## Must not claim

Do not claim accession presence proves patient independence, analysis readiness or admission.

## Labelling

The source guidance is VERIFIED_SOURCE; this is not blanket data admission. Label outputs from admitted agent execution within its checks as agent-verified; label external calculations "host-computed, not agent-verified".
