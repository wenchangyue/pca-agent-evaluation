---
{
  "name": "cohort_cohort009",
  "description": "Use when choosing the PROstate Cancer Medically Optimized Genome Enhanced ThErapy (PROMOTE) of CRPC Patients Treated with Abiraterone Acetate resource or its release.",
  "kind": "database",
  "keywords": [
    "BULK_RNA_SEQ",
    "COHORT009",
    "NCT01953640",
    "PRJNA325181",
    "SRP082386",
    "WES",
    "phs001141.v1.p1",
    "phs001141.v2.p1"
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

- cohort_id: COHORT009
- cohort_name: PROstate Cancer Medically Optimized Genome Enhanced ThErapy (PROMOTE) of CRPC Patients Treated with Abiraterone Acetate
- source_system: dbGaP|SRA|BioProject
- study_accession: phs001141.v2.p1
- related_accessions: phs001141.v1.p1|SRP082386|PRJNA325181|NCT01953640
- portal_study_id: unknown
- disease_stage: MCRPC
- disease_context: Baseline and 12-week post-abiraterone metastatic biopsies with matched blood controls
- assay_type: WES|BULK_RNA_SEQ
- platform: Illumina HiSeq 2000|Illumina HiSeq 2500
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 398
- nominal_patient_count: 88
- count_definition: Official SRA RunInfo: n = 398 assay records from n = 255 submitted specimen aliases and n = 88 patient aliases. V1 contributes n = 246 records; V2 contributes n = 152. Primary paper analysis denominators WES n = 82 and RNA-seq n = 75 are not repository inventory counts.
- publication_pmid: 29069303|36135372
- publication_doi: 10.1093/annonc/mdx689|10.1158/1541-7786.MCR-22-0099
- official_url: https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001141.v2.p1
- source_version: Live dbGaP v1/v2, SRA, BioProject and PMC snapshots retained 2026-08-06
- checked_at: 2026-08-06
- verification_status: VERIFIED
- included_in_pilot: REVIEW
- notes: Public SRA metadata directly resolve S1-S88, V1/V2, blood versus tumor site, DNA/RNA, SRS, SAMN, SRX and SRR levels. phs001141 versions, SRP082386 and PRJNA325181 are REJECT_FOR_THIS_USE as independent cohorts; analysis-specific QC membership still requires the stated paper subset or controlled phenotype table.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: PRJNA325181, SRP082386, phs001141.v1.p1, phs001141.v2.p1.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
