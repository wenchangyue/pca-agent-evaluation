---
{
  "name": "cohort_cohort008",
  "description": "Use when choosing the Neuroendocrine Prostate Cancer (Multi-Institute, Nature Medicine 2016) resource or its release.",
  "kind": "database",
  "keywords": [
    "BULK_RNA_SEQ",
    "COHORT008",
    "DNA_METHYLATION",
    "WES",
    "nepc_wcm_2016",
    "phs000909.v1.p1"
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

- cohort_id: COHORT008
- cohort_name: Neuroendocrine Prostate Cancer (Multi-Institute, Nature Medicine 2016)
- source_system: dbGaP|cBioPortal
- study_accession: phs000909.v1.p1
- related_accessions: nepc_wcm_2016
- portal_study_id: nepc_wcm_2016
- disease_stage: NEPC
- disease_context: mCRPC adenocarcinoma and treatment-emergent neuroendocrine prostate cancer
- assay_type: WES|BULK_RNA_SEQ|DNA_METHYLATION
- platform: Multiple
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 114
- nominal_patient_count: 81
- count_definition: Official paper and cBioPortal metadata: n = 114 metastatic tumor sample records from n = 81 patients; n = 17 patients have multiple records. The parent dbGaP study separately lists n = 94 consented subjects.
- publication_pmid: 26855148
- publication_doi: 10.1038/nm.4045
- official_url: https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000909.v1.p1
- source_version: Live dbGaP, cBioPortal and PMC snapshots retained 2026-08-06
- checked_at: 2026-08-06
- verification_status: VERIFIED
- included_in_pilot: REVIEW
- notes: phs000909 and nepc_wcm_2016 are official same-recruitment representations and are REJECT_FOR_THIS_USE as independent training/validation cohorts. Exact membership of the n = 13 consented-subject denominator difference is not public.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: nepc_wcm_2016, phs000909.v1.p1.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
