---
{
  "name": "lead_cribriform_intraductal_carcinoma",
  "description": "Unverified database lead: Cribriform/intraductal carcinoma single-cell cohort.",
  "kind": "database",
  "keywords": [
    "Cribriform",
    "carcinoma",
    "cohort",
    "intraductal",
    "single-cell"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Cribriform/intraductal carcinoma single-cell cohort.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 16; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [GSE185344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE185344), PRJNA768795/SRP340106; opened [primary publication](https://www.nature.com/articles/s41467-022-33780-1).
- **Data type and unit:** scRNA-seq, TCR sequencing and feature barcoding; cell expression and clonotypes. Deposited expression numerical unit **UNVERIFIED**.
- **Stage / treatment; species:** Prostatectomy ICC/IDC, no prior prostate-cancer treatment (Methods). Human.
- **Counts / evidence:** Article Results/Methods: n = 7 patients with paired benign-enriched and ICC/IDC-enriched tissue (14 fractions, arithmetic); >57,000 cells, >15,000 with TCR sequencing. GEO lists n = 21 assay records.
- **Access; licence:** GEO processed RDS/CSV and SRA raw data public per metadata; dataset licence **UNVERIFIED**.
- **Primary publication:** Wong et al., Nature Communications 2022; DOI **10.1038/s41467-022-33780-1**; PMID **36229464**.
- **Typical uses:** Aggressive-histology cell states, fibroblast/endothelial features, T-cell clonotypes.
- **Known pitfalls:** Histology-enriched selection and flow sorting; seven donors despite many cells; adjacent benign is not unrelated healthy tissue.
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
