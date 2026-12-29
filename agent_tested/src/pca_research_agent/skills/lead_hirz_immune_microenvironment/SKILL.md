---
{
  "name": "lead_hirz_immune_microenvironment",
  "description": "Unverified database lead: Hirz immune microenvironment and Slide-seqV2 resource.",
  "kind": "database",
  "keywords": [
    "Hirz",
    "Slide-seqV2",
    "and",
    "immune",
    "microenvironment",
    "resource"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Hirz immune microenvironment and Slide-seqV2 resource.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 19; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [GSE181294](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE181294), PRJNA751490; opened [PMC9905093](https://pmc.ncbi.nlm.nih.gov/articles/PMC9905093/).
- **Data type and unit:** 10x scRNA-seq and Slide-seqV2; cell-level and spatial-bead expression. Deposited numerical units **UNVERIFIED**.
- **Stage / treatment; species:** Treatment-naive localized adenocarcinoma, low/high grades. Human.
- **Counts / evidence:** Article Results: n = 19 cancer patients, n = 15 adjacent-benign specimens, n = 5 non-PCa control donors, n = 179,359 cells. Spatial arm used two healthy prostates and two cancer cases with adjacent tissues. GEO summary says 20 tumors; Figure 1 uses 18 tumor/14 adjacent samples. Reconciliation **UNVERIFIED**.
- **Access; licence:** Paper states GEO raw/processed data public. Dataset licence **UNVERIFIED**; article CC BY 4.0 is separate.
- **Primary publication:** Hirz et al., Nature Communications 2023; DOI **10.1038/s41467-023-36325-2**; PMID **36750562**.
- **Typical uses:** Immune/stromal reference and spatial localization.
- **Known pitfalls:** Immune-enriching dissociation changes measured proportions; control donors had other cancers. Collection, assay and post-QC counts differ; beads/cells are not independent patients.
- **Checked:** 2026-10-16.

## Steps
Verify source identity, version, access, licence, units, counts and intended use before use.
Controlled access requires the stated permissions; this card grants none. Controlled raw
files do not make the publication's supplementary per-patient tables unavailable: list them
with pca_lookup(source="supplementary_files", query=<DOI>) before declaring data blocked.

## Definitions the answer must state
Source version, statistical unit, disease/treatment context and unresolved fields.

## Pitfalls
For entries 15–19, GEO URLs were opened but returned CAPTCHA; repository fields came from official indexed metadata, supplemented by the opened publication listed for each. Downloads were not tested.
Counts are source snapshots, not independently deduplicated totals.
Integrated portals may reuse registered cohorts; absence from a registry does not
establish independent patients. Article licences do not establish dataset licences.

## Must not claim
Do not promote UNVERIFIED fields, scouting judgments or this card into verified facts,
admission, independent validation or completed analysis.

## Labelling
Leads are not facts; verify before use.
Status: UNVERIFIED_LEAD. Host computation is "host-computed, not agent-verified".
