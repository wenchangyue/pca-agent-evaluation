---
{
  "name": "lead_ak_eksi_2024",
  "description": "Unverified database lead: Ak/Eksi 2024 whole-section cyclic immunofluorescence cohort.",
  "kind": "database",
  "keywords": [
    "2024",
    "Ak",
    "Eksi",
    "cohort",
    "cyclic",
    "immunofluorescence",
    "whole-section"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Ak/Eksi 2024 whole-section cyclic immunofluorescence cohort.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 08; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [PubMed PMID39246442](https://pubmed.ncbi.nlm.nih.gov/39246442/); methods/data availability inspected through official indexed [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC11379676/). Data DOI **10.25452/figshare.plus.25199468** found in publication; DOI opening failed.
- **Data type and unit:** Cyclic immunofluorescence images, protein-marker intensities, segmented cells and spatial neighborhoods; processed intensity normalization **UNVERIFIED**.
- **Stage / treatment; species:** Treatment-naive localized cancer, radical prostatectomy; adjacent normal and low/high-grade regions. Human.
- **Counts / evidence:** Methods “Human subjects”: n = 13 patients; Discussion: 13 specimens; Figure 1: n = 699,461 segmented cells, 27 annotated cell types.
- **Access; licence:** Article states imaging data open on Figshare+; current download **UNVERIFIED**. Dataset licence **UNVERIFIED**; article CC BY-NC-ND 4.0 is separate.
- **Primary publication:** *iScience* 2024, DOI **10.1016/j.isci.2024.110668**; PMID **39246442**.
- **Typical uses:** AR-positive stromal organization, immune neighborhoods, multiplex-imaging benchmarks.
- **Known pitfalls:** Small, demographically restricted cohort; cells are not independent patients; antibody panel and segmentation limit interpretation. Supporting scATAC GSE171559 is reused, not newly generated imaging data.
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
