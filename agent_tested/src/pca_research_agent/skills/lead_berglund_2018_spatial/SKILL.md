---
{
  "name": "lead_berglund_2018_spatial",
  "description": "Unverified database lead: Berglund 2018 spatial prostate heterogeneity cohort.",
  "kind": "database",
  "keywords": [
    "2018",
    "Berglund",
    "cohort",
    "heterogeneity",
    "prostate",
    "spatial"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Berglund 2018 spatial prostate heterogeneity cohort.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 05; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [official laboratory dataset page](https://www.spatialresearch.org/resources-published-datasets/10-1038-s41467-018-04724-5/) and [EGAD00001004121](https://ega-archive.org/datasets/EGAD00001004121); EGA names parent EGAS00001003001.
- **Data type and unit:** Spatial RNA counts per 100-µm spot, histology; associated WGS analyses.
- **Stage / treatment; species:** Prostatectomy, Gleason 3+4, pT3b; presurgical systemic treatment **UNVERIFIED**. Human.
- **Counts / evidence:** Main spatial experiment: n = 12 sections, n = 5,910 regions, one prostate (article Results, “Measuring spatial gene expression”); EGA lists n = 14 samples. Total unique donors across additional experiments **UNVERIFIED**.
- **Access; licence:** Laboratory count matrices public; EGA raw reads controlled through DAC and consent-based Data Access Agreement. Processed-data licence **UNVERIFIED**.
- **Primary publication:** [Berglund et al., Nature Communications 2018](https://www.nature.com/articles/s41467-018-04724-5), DOI **10.1038/s41467-018-04724-5**.
- **Typical uses:** Spatial compartment identification, histology-expression correspondence, intraprostatic heterogeneity.
- **Known pitfalls:** Sections/spots are not independent patients; 14 deposited samples differ from the 12-section experiment; spots mix cells. The article's displayed accession is truncated; prefer EGA's full identifier.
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
