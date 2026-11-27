---
{
  "name": "cohort_cohort002",
  "description": "Use when choosing the Integrative genomic profiling of human prostate cancer resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT002",
    "GSE21032",
    "GSE21034",
    "GSE21035",
    "GSE21036",
    "MICROARRAY",
    "MIRNA_ARRAY",
    "SNP_ARRAY",
    "TARGETED_DNA",
    "prad_mskcc"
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
Admission: ADMITTED (UA-0005: cohort_selection, genomic_association, survival_cox; endpoints DFS, OS; 157 patients in the pinned sample selection).
Admission applies only to the assessment's declared uses; runtime gates still apply.

- cohort_id: COHORT002
- cohort_name: Integrative genomic profiling of human prostate cancer
- source_system: GEO|cBioPortal
- study_accession: GSE21032
- related_accessions: GSE21034|GSE21035|GSE21036|prad_mskcc
- portal_study_id: prad_mskcc
- disease_stage: MIXED
- disease_context: Primary and metastatic prostate cancer
- assay_type: MICROARRAY|SNP_ARRAY|MIRNA_ARRAY|TARGETED_DNA
- platform: Affymetrix Human Exon 1.0 ST|Agilent 244K aCGH|Agilent miRNA V2
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 218
- nominal_patient_count: 218
- count_definition: Original human tumor cohort: 181 primary tumors plus 37 metastases from 218 patients; GEO SuperSeries contains 743 assay records
- publication_pmid: 20579941
- publication_doi: 10.1016/j.ccr.2010.05.026
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE21032
- source_version: GEO dated quick SOFT plus cBioPortal DataHub/API snapshot
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: REVIEW
- notes: GEO n = 743 GSM records collapse to n = 261 exact sample aliases; current cBioPortal has n = 240 samples/n = 238 portal entities, including n = 218 human patients, n = 14 known models and n = 6 unresolved entities. Do not treat any whole component pair as independent validation.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE21032, GSE21034, GSE21035, GSE21036, prad_mskcc.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
