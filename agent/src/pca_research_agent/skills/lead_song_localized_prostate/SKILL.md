---
{
  "name": "lead_song_localized_prostate",
  "description": "Unverified database lead: Song localized prostate cancer single-cell cohort.",
  "kind": "database",
  "keywords": [
    "Song",
    "cancer",
    "cohort",
    "localized",
    "prostate",
    "single-cell"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Song localized prostate cancer single-cell cohort.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 15; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [GSE176031](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176031); opened [PubMed PMID35013146](https://pubmed.ncbi.nlm.nih.gov/35013146/).
- **Data type and unit:** Seq-Well scRNA-seq, expression per cell; organoid assays also present. Deposited matrix numerical unit **UNVERIFIED**.
- **Stage / treatment; species:** Localized prostate cancer; previous treatment **UNVERIFIED**. Human.
- **Counts / evidence:** PubMed Figure 1: n = 21,743 cells, 6 biopsy specimens + 12 prostatectomy specimens. GEO Overall design: n = 11 patients (3 biopsy, 4 tumor-only prostatectomy, 4 tumor/normal paired prostatectomy). Organoids are additional assays, not additional patients.
- **Access; licence:** GEO lists public processed/sequencing data; dataset licence **UNVERIFIED**.
- **Primary publication:** Song et al., Nature Communications 2022; DOI **10.1038/s41467-021-27322-4**; PMID **35013146**.
- **Typical uses:** Epithelial/club-cell states, ERG-associated heterogeneity, organoid fidelity.
- **Known pitfalls:** Repeated specimens and organoids require donor grouping; Seq-Well/10x platform differences complicate integration.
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
