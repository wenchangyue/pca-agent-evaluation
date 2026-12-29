---
{
  "name": "cohort_cohort010",
  "description": "Use when choosing the Molecular profiling stratifies diverse phenotypes of treatment-refractory metastatic castration-resistant prostate cancer resource or its release.",
  "kind": "database",
  "keywords": [
    "BULK_RNA_SEQ",
    "COHORT010",
    "GSE118435",
    "GSE126078",
    "PRJNA520923",
    "SRP183532"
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

- cohort_id: COHORT010
- cohort_name: Molecular profiling stratifies diverse phenotypes of treatment-refractory metastatic castration-resistant prostate cancer
- source_system: GEO|SRA|BioSample
- study_accession: GSE126078
- related_accessions: PRJNA520923|SRP183532|GSE118435
- portal_study_id: unknown
- disease_stage: MCRPC
- disease_context: Treatment-refractory mCRPC; rapid-autopsy multisite tumors plus experimental models
- assay_type: BULK_RNA_SEQ
- platform: Illumina HiSeq 2500 stranded RNA-seq
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 98
- nominal_patient_count: 55
- count_definition: Human cohort: 98 CRPC metastases from 55 patients; GEO has 153 total records because 43 PDX and 12 cell-line experiment records are also present
- publication_pmid: 31361600
- publication_doi: 10.1172/JCI128212
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE126078
- source_version: GEO dated quick SOFT snapshot
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: YES
- notes: GSE126078 officially reanalyzes n = 39 GSE118435 records. It shares n = 21 stable donor aliases with GSE77930 at HIGH_PROBABILITY; exclude them for independent validation.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE118435, GSE126078.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
