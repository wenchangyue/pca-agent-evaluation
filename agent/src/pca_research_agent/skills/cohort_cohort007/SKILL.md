---
{
  "name": "cohort_cohort007",
  "description": "Use when choosing the Metastatic Prostate Adenocarcinoma (SU2C/PCF Dream Team, PNAS 2019) resource or its release.",
  "kind": "database",
  "keywords": [
    "BULK_RNA_SEQ",
    "CNA",
    "COHORT007",
    "STRUCTURAL_VARIANTS",
    "WES",
    "phs000915",
    "prad_su2c_2015",
    "prad_su2c_2019"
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
Admission: ADMITTED (UA-0006: cohort_selection, genomic_association; 414 patients in the pinned sample selection).
Admission applies only to the assessment's declared uses; runtime gates still apply.

- cohort_id: COHORT007
- cohort_name: Metastatic Prostate Adenocarcinoma (SU2C/PCF Dream Team, PNAS 2019)
- source_system: cBioPortal
- study_accession: prad_su2c_2019
- related_accessions: prad_su2c_2015|phs000915
- portal_study_id: prad_su2c_2019
- disease_stage: MCRPC
- disease_context: Metastatic castration-resistant prostate cancer
- assay_type: WES|BULK_RNA_SEQ|CNA|STRUCTURAL_VARIANTS
- platform: Multiple
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 444
- nominal_patient_count: 429
- count_definition: Dated cBioPortal/DataHub snapshot contains 444 tumor sample IDs from 429 patient IDs; n = 150 reused 2015 patients contribute n = 158 sample records and n = 279 candidate-new patients contribute n = 286 sample records
- publication_pmid: 31061129
- publication_doi: 10.1073/pnas.1902651116
- official_url: https://www.cbioportal.org/study/summary?id=prad_su2c_2019
- source_version: cBioPortal/DataHub dated snapshot
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: YES
- notes: Whole release is not independent of 2015. The n = 279 candidate-new patients are ACCEPT_WITH_CONTROLS only after excluding every mapped 2015 patient and grouping all remaining records by 2019 PATIENT_ID.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: phs000915, prad_p1000, prad_su2c_2015, prad_su2c_2019.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
