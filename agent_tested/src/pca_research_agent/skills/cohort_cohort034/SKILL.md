---
{
  "name": "cohort_cohort034",
  "description": "Use when choosing the TAPIR PCa/BPH cross-assay expression cohort resource or its release.",
  "kind": "database",
  "keywords": [
    "BULK_RNA_SEQ",
    "COHORT034",
    "GSE134051",
    "GSE134073",
    "MICROARRAY",
    "PRJNA553569",
    "PRJNA553688"
  ],
  "status": "UNVERIFIED_LEAD"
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

- cohort_id: COHORT034
- cohort_name: TAPIR PCa/BPH cross-assay expression cohort
- source_system: GEO|BioProject
- study_accession: GSE134051
- related_accessions: GSE134073|PRJNA553569|PRJNA553688
- portal_study_id: unknown
- disease_stage: MIXED
- disease_context: Localized prostate cancer and BPH; 16 exploration-cohort cancer patients also contributed adjacent tissue
- assay_type: MICROARRAY|BULK_RNA_SEQ
- platform: Agilent custom expression microarray|Illumina HiSeq 2000
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 319
- nominal_patient_count: 203
- count_definition: n = 255 GSE134051 microarray assay/sample records plus n = 64 GSE134073 RNA-seq assay/sample records; n = 203 unique human donors in the microarray cohort, with the n = 48-patient RNA-seq exploration cohort fully contained and therefore not added again
- publication_pmid: 32365858
- publication_doi: 10.3390/cancers12051122
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE134051
- source_version: GEO quick SOFT and PMC BioC source artifacts retained 2026-08-12
- checked_at: 2026-08-12
- verification_status: CONFLICT
- included_in_pilot: REVIEW
- notes: Official Data Availability identifies GSE134073 as the exploration cohort and GSE134051 as covering all exploration and validation patients; n = 48 shared patients produce n = 64 RNA-seq records because 16 also contributed adjacent tissue. The paper uses “validation cohort” inconsistently, retained as a source conflict without changing the explicit exploration-cohort containment.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE134051, GSE134073.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
