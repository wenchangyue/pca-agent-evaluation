---
{
  "name": "cohort_cohort033",
  "description": "Use when choosing the Chandran/Varambally prostate expression SuperSeries resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT033",
    "GSE6604",
    "GSE6605",
    "GSE6606",
    "GSE6608",
    "GSE6919",
    "MICROARRAY",
    "PRJNA104173",
    "PRJNA104175",
    "PRJNA104177",
    "PRJNA104179",
    "PRJNA98135"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use
Choose a resource matching the recorded disease context and assay.

## When not to use
Do not substitute this representation for another release or an unsupported use.

## Data and release choice
Release: v0.3.0; release_manifest.json sha256: ff7f869b272ca5b92458b7f6bd5d347eb042027e53620f871b52a178ee6396cc.
Field values describe the data project release, not today's portal.
Admission: NOT_AGENT_EXECUTABLE — the agent cannot run it; if the data are public, the host computes on this cohort and labels the result 'host-computed, not agent-verified'. Never replace a named cohort with an admitted one.
Admission applies only to the assessment's declared uses; runtime gates still apply.

- cohort_id: COHORT033
- cohort_name: Chandran/Varambally prostate expression SuperSeries
- source_system: GEO|BioProject
- study_accession: GSE6919
- related_accessions: GSE6604|GSE6605|GSE6606|GSE6608|PRJNA98135|PRJNA104173|PRJNA104175|PRJNA104177|PRJNA104179
- portal_study_id: unknown
- disease_stage: MIXED
- disease_context: Benign prostate, primary tumor, adjacent normal and metastatic prostate tissue packaged across assay-specific and tissue-specific component Series
- assay_type: MICROARRAY
- platform: Affymetrix HG-U133A|HG-U133B|HG-U133 Plus 2.0
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 504
- nominal_patient_count: 92
- count_definition: Official GEO decomposition: n = 504 GSM assay records from n = 173 source-visible specimens and n = 92 patient/donor aliases; n = 60 localized patients contribute paired primary and adjacent-normal specimens
- publication_pmid: 17430594|15254046
- publication_doi: 10.1186/1471-2407-7-64|10.1200/JCO.2004.05.158
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE6919
- source_version: GEO quick SOFT and component GSM metadata retained 2026-08-05
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: REVIEW
- notes: GSE6919 is a packaging SuperSeries, not an additional cohort. The four components contain n = 504 assay records from n = 173 specimens; GSE6606 and GSE6608 share n = 60 patients through different primary-tumor and adjacent-normal specimens. Same-recruitment component pairing is not independent external validation.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE6604, GSE6605, GSE6606, GSE6608, GSE6919.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
