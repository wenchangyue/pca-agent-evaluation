---
{
  "name": "lead_vancouver_annala_72",
  "description": "Unverified database lead: Vancouver/Annala 72-gene cfDNA resource, including randomized ARPI subset.",
  "kind": "database",
  "keywords": [
    "72-gene",
    "ARPI",
    "Annala",
    "Vancouver",
    "cfDNA",
    "including",
    "randomized",
    "resource",
    "subset"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Vancouver/Annala 72-gene cfDNA resource, including randomized ARPI subset.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 13; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [EGAS00001003113](https://ega-archive.org/studies/EGAS00001003113) and [EGAD00001004208](https://ega-archive.org/datasets/EGAD00001004208).
- **Data type and unit:** 72-gene hybrid-capture sequencing of plasma cfDNA/matched WBC DNA; specimen-level variants, reported median coverage 750×. EGA says its “Amplicon sequencing” classification is erroneous.
- **Stage / treatment; species:** Metastatic prostate cancer; treatment-naive mCRPC subset randomized to abiraterone/enzalutamide. Human.
- **Counts / evidence:** EGA: n = 712 plasma + n = 428 WBC specimens from n = 428 men, total 1,140 samples. Annala 2018 sequencing methods identify randomized n = 202 patients as PC-001–PC-202 within this accession; not the entire deposit.
- **Access; licence:** Controlled EGA, requester/DAC Data Access Agreement; further reuse terms **UNVERIFIED**.
- **Primary publications:** Broad resource [Annala et al., Communications Biology 2018](https://pubmed.ncbi.nlm.nih.gov/30272002/), DOI **10.1038/s42003-018-0128-1**, PMID **30272002**. Randomized subset [Cancer Discovery 2018](https://pubmed.ncbi.nlm.nih.gov/29367197/), DOI **10.1158/2159-8290.CD-17-0937**, PMID **29367197**.
- **Typical uses:** Liquid-biopsy genomics, ARPI resistance, noncoding FOXA1 alterations.
- **Known pitfalls:** Container/subset distinction is essential; EGA reports only 62% of samples above 2% ctDNA. Low shedding and repeated draws affect sensitivity and independence.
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
