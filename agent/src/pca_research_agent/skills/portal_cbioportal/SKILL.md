---
{
  "name": "portal_cbioportal",
  "description": "Use when selecting cBioPortal resources and checking their release and access boundaries.",
  "kind": "database",
  "keywords": [
    "cBioPortal",
    "portal",
    "mutation",
    "CNA",
    "clinical"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Find study-specific processed genomic and clinical profiles.

## When not to use

Do not use this portal card as a dataset-use assessment or permission to download.

## Data and release choice

Freeze the study ID, molecular profiles and endpoint attributes. PanCan Atlas UA-0001 and Firehose Legacy UA-0004 cover only their declared uses; the portal as a whole is not admitted. Official entry: https://www.cbioportal.org/

## Steps

Use `pca_find_data` for admitted uses; inspect the matched cohort card, release and endpoint before following an executable task skill.

## Definitions the answer must state

Repository, study/dataset and release, access restrictions, patient/sample unit, assay availability, source verification date and admission for the intended use.

## Pitfalls

Release differences can change endpoints and calls. The v0.3.0 overlap edges document the same patients in several TCGA-PRAD representations; one cannot independently validate another. Sources: v0.3.0 resource_universe.tsv, overlap_edges.tsv and trusted upstream assessments.

## Must not claim

Portal availability does not establish admission, independent patients or a mechanism.

## Labelling

The source guidance is VERIFIED_SOURCE; this is not blanket data admission. Label outputs from admitted agent execution within its checks as agent-verified; label external calculations "host-computed, not agent-verified".
