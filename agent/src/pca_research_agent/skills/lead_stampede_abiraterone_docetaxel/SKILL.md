---
{
  "name": "lead_stampede_abiraterone_docetaxel",
  "description": "Unverified database lead: STAMPEDE abiraterone/docetaxel transcriptomic biomarker resource.",
  "kind": "database",
  "keywords": [
    "STAMPEDE",
    "abiraterone",
    "biomarker",
    "docetaxel",
    "resource",
    "transcriptomic"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: STAMPEDE abiraterone/docetaxel transcriptomic biomarker resource.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 11; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [GSE224644](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE224644), related PRJNA932000. Open returned CAPTCHA; substantive official GEO indexed metadata inspected. Direct record retrieval **UNVERIFIED**.
- **Data type and unit:** Affymetrix Human Exon 1.0 ST arrays, FFPE primary tumors; CEL and processed signals. Official [GSM7028258](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7028258) indexed metadata identifies SCAN-normalized signals; direct open CAPTCHA.
- **Stage / treatment; species:** High-risk localized and metastatic cancer starting ADT; randomized abiraterone/docetaxel comparisons. Human.
- **Counts / evidence:** GEO Overall design: n = 1,523 tumor transcriptomes; Samples: n = 1,531 records. Primary publication: n = 1,523 patients passing QC (832 metastatic, 691 non-metastatic).
- **Access; licence:** GEO lists public CEL/processed files, public since August 27, 2025. Licence and completeness of patient-level outcome linkage **UNVERIFIED**.
- **Primary publication:** Parry et al., *Tumor transcriptome-wide expression classifiers predict treatment sensitivity in advanced prostate cancers*, Cell 2025. DOI **10.1016/j.cell.2025.07.042**, PMID **40865526**, found in official search; [publisher DOI](https://doi.org/10.1016/j.cell.2025.07.042) open returned 403.
- **Typical uses:** Baseline classifiers and randomized treatment-interaction hypotheses.
- **Known pitfalls:** Primary tissue is not metastatic tissue; prognostic effects are not treatment interactions; assay records and QC patients differ.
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
