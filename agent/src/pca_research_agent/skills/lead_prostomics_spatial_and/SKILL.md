---
{
  "name": "lead_prostomics_spatial_and",
  "description": "Unverified database lead: ProstOmics spatial and bulk multiomics cohort.",
  "kind": "database",
  "keywords": [
    "ProstOmics",
    "and",
    "bulk",
    "cohort",
    "multiomics",
    "spatial"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: ProstOmics spatial and bulk multiomics cohort.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 07; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [EGAS50000000413](https://ega-archive.org/studies/EGAS50000000413) and [spatial EGAD50000000603](https://ega-archive.org/datasets/EGAD50000000603).
- **Data type and unit:** Visium spot-level RNA counts/histology, linked bulk RNA and methylation; publication includes laser-microdissected proteomics. Proteomic intensity scale **UNVERIFIED**.
- **Stage / treatment; species:** Primary prostate cancer, prostatectomy without prior cancer-specific treatment. Human.
- **Counts / evidence:** EGA table: n = 32 spatial tissue samples/n = 8 patients, >20,000 spots; five patients subsequently relapsed. Linked bulk RNA: n = 176 samples/n = 37 patients. Project-wide collection of 498 samples/114 patients is not the spatial denominator.
- **Access; licence:** Controlled. EGA conditions include biomedical use, collaboration, ethics approval, project/time/institution restrictions, agreement and GDPR compliance.
- **Primary publication:** [Andersen et al., Communications Biology 2024](https://www.nature.com/articles/s42003-024-07161-x), DOI **10.1038/s42003-024-07161-x**.
- **Typical uses:** Stromal biomarker localization, cross-modality expression comparisons, recurrence-associated spatial patterns.
- **Known pitfalls:** Repeated tissues per patient; outcome-enriched selection; different modality denominators. Linked Kiviaho/Krossa follow-up studies may reuse ProstOmics material and are not automatically independent validation cohorts.
- **Checked:** 2026-10-16.

## Steps
Verify source identity, version, access, licence, units, counts and intended use before use.
Controlled access requires the stated permissions; this card grants none. Controlled raw
files do not make the publication's supplementary per-patient tables unavailable: list them
with pca_lookup(source="supplementary_files", query=<DOI>) before declaring data blocked.

## Definitions the answer must state
Source version, statistical unit, disease/treatment context and unresolved fields.

## Pitfalls
Counts are source snapshots, not independently deduplicated totals.
Integrated portals may reuse registered cohorts; absence from a registry does not
establish independent patients. Article licences do not establish dataset licences.

## Must not claim
Do not promote UNVERIFIED fields, scouting judgments or this card into verified facts,
admission, independent validation or completed analysis.

## Labelling
Leads are not facts; verify before use.
Status: UNVERIFIED_LEAD. Host computation is "host-computed, not agent-verified".
