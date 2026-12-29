---
{
  "name": "cohort_cohort005",
  "description": "Use when choosing the Substantial interindividual and limited intraindividual genomic diversity among tumors from men with metastatic prostate cancer resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT005",
    "GSE77930",
    "MICROARRAY",
    "SNP_ARRAY",
    "WES",
    "prad_fhcrc"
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

- cohort_id: COHORT005
- cohort_name: Substantial interindividual and limited intraindividual genomic diversity among tumors from men with metastatic prostate cancer
- source_system: GEO|cBioPortal
- study_accession: GSE77930
- related_accessions: prad_fhcrc
- portal_study_id: prad_fhcrc
- disease_stage: MCRPC
- disease_context: Disseminated lethal mCRPC; rapid-autopsy multisite tumors
- assay_type: WES|MICROARRAY|SNP_ARRAY
- platform: Agilent 44K expression array|Agilent 415K aCGH
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 176
- nominal_patient_count: 63
- count_definition: 176 tumors from 63 men; WES n=141 tumors/56 men, expression n=171 tumors/63 men, CGH n=149 tumors/60 men; GEO contains 320 assay records
- publication_pmid: 26928463
- publication_doi: 10.1038/nm.4053
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE77930
- source_version: GEO dated quick SOFT plus cBioPortal DataHub/API snapshot
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: YES
- notes: GSE77930 has n = 320 assay records from n = 176 tumors/n = 63 patients; prad_fhcrc mirrors n = 176 samples/n = 63 exact patient aliases. Keep multisite specimens and repeat assays separate.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE77930, prad_fhcrc.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
