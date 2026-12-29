---
{
  "name": "cohort_cohort023",
  "description": "Use when choosing the The long tail of oncogenic drivers in prostate cancer P1000 resource resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT023",
    "WES",
    "prad_broad",
    "prad_broad_2013",
    "prad_cpcg_2017",
    "prad_p1000",
    "prad_su2c_2015",
    "prad_tcga"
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

- cohort_id: COHORT023
- cohort_name: The long tail of oncogenic drivers in prostate cancer P1000 resource
- source_system: cBioPortal
- study_accession: prad_p1000
- related_accessions: prad_tcga|prad_su2c_2015|prad_broad|prad_broad_2013|prad_cpcg_2017
- portal_study_id: prad_p1000
- disease_stage: MIXED
- disease_context: Multi-source whole-exome resource containing primary and metastatic prostate cancers
- assay_type: WES
- platform: Multiple
- genome_build: hg19
- expression_unit: unknown
- nominal_sample_count: 1013
- nominal_patient_count: 1013
- count_definition: Official DataHub source field partitions 1,013 patient/sample IDs into TCGA 457, PCF_SU2C 287, Broad/Cornell 106, AAPC 99, Nelson 36 and NEPC 28; sample types are 680 primary and 333 metastasis
- publication_pmid: 29610475
- publication_doi: 10.1038/s41588-018-0078-z
- official_url: https://www.cbioportal.org/study/summary?id=prad_p1000
- source_version: cBioPortal/DataHub dated snapshot
- checked_at: 2026-08-05
- verification_status: PARTIALLY_VERIFIED
- included_in_pilot: REVIEW
- notes: This is a combined analysis resource, not one recruitment cohort. Exact public-ID reuse includes 457 TCGA, 111 SU2C-2015 and 106 prad_broad patients; original-publication links for every source label remain under review.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: TCGA-PRAD, prad_broad, prad_broad_2013, prad_cpcg_2017, prad_p1000, prad_su2c_2015, prad_su2c_2019, prad_tcga, prad_tcga_gdc, prad_tcga_pan_can_atlas_2018, prad_tcga_pub, prostate_dkfz_2018.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
