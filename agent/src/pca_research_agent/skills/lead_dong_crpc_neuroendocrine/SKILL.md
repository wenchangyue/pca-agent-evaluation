---
{
  "name": "lead_dong_crpc_neuroendocrine",
  "description": "Unverified database lead: Dong CRPC/neuroendocrine differentiation single-cell cohort.",
  "kind": "database",
  "keywords": [
    "CRPC",
    "Dong",
    "cohort",
    "differentiation",
    "neuroendocrine",
    "single-cell"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Dong CRPC/neuroendocrine differentiation single-cell cohort.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 17; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [GSE137829](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE137829), PRJNA573608/SRP222939; opened [PMC7745034](https://pmc.ncbi.nlm.nih.gov/articles/PMC7745034/).
- **Data type and unit:** 10x scRNA-seq, gene-by-cell UMI measurements.
- **Stage / treatment; species:** CRPC including neuroendocrine phenotypes; five patients described with ADT/bicalutamide exposure and one with docetaxel-treated small-cell disease. Human.
- **Counts / evidence:** Article abstract: n = 21,292 cells from six needle-biopsy cancers; Results/GEO Overall design specify n = 6 patients.
- **Access; licence:** Public GEO processed files and SRA reads per repository metadata; dataset licence **UNVERIFIED**.
- **Primary publication:** Dong et al., Communications Biology 2020; DOI **10.1038/s42003-020-01476-1**; PMID **33328604**.
- **Typical uses:** CRPC cell-state reference, NE-associated expression, within-tumor heterogeneity.
- **Known pitfalls:** Six donors with treatment/pathology heterogeneity; pseudotime and RNA velocity do not establish lineage ancestry or causal transdifferentiation.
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
