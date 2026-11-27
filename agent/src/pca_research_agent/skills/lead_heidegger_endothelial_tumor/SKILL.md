---
{
  "name": "lead_heidegger_endothelial_tumor",
  "description": "Unverified database lead: Heidegger endothelial/tumor-microenvironment cohort.",
  "kind": "database",
  "keywords": [
    "Heidegger",
    "cohort",
    "endothelial",
    "tumor-microenvironment"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Heidegger endothelial/tumor-microenvironment cohort.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 18; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [GSE193337](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193337), PRJNA795811; opened [PMC9206324](https://pmc.ncbi.nlm.nih.gov/articles/PMC9206324/).
- **Data type and unit:** Tissue scRNA-seq and bulk RNA-seq of cultured normal/tumor endothelial cells; per-cell or per-culture expression. Numerical units **UNVERIFIED**.
- **Stage / treatment; species:** Primary prostate cancer at radical prostatectomy; previous treatment **UNVERIFIED**. Human.
- **Counts / evidence:** Article Results/Figure 4: n = 4 scRNA patients, n = 16,529 high-quality cells; precise scRNA specimen count **UNVERIFIED**. Broader study's n = 67 prostatectomy specimens is not the single-cell denominator.
- **Access; licence:** Public GEO processed files/SRA raw data per repository metadata; dataset licence **UNVERIFIED**.
- **Primary publication:** Heidegger et al., Molecular Cancer 2022; DOI **10.1186/s12943-022-01597-7**.
- **Typical uses:** Vascular/endothelial states, CXCL12-associated expression, stromal annotation.
- **Known pitfalls:** Four scRNA donors; culture changes cell states; series mixes assays and denominators.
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
