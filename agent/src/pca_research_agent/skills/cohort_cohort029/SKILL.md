---
{
  "name": "cohort_cohort029",
  "description": "Use when choosing the Race differences in prostate cancer MSK resource resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT029",
    "TARGETED_DNA",
    "prad_cdk12_mskcc_2020",
    "prad_idhmut_msk_2025",
    "prad_mcspc_mskcc_2020",
    "prad_msk_2025",
    "prad_msk_stopsack_2021",
    "prad_mskcc_2017",
    "prad_pik3r1_msk_2021",
    "prostate_msk_2024"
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

- cohort_id: COHORT029
- cohort_name: Race differences in prostate cancer MSK resource
- source_system: cBioPortal
- study_accession: prad_msk_stopsack_2021
- related_accessions: prad_cdk12_mskcc_2020|prad_idhmut_msk_2025|prad_mcspc_mskcc_2020|prad_msk_2025|prad_mskcc_2017|prad_pik3r1_msk_2021|prostate_msk_2024
- portal_study_id: prad_msk_stopsack_2021
- disease_stage: MIXED
- disease_context: MSK-IMPACT prostate cancers selected for race-difference analysis; current portal sample records include primary-solid-tumor and metastatic labels
- assay_type: TARGETED_DNA
- platform: MSK-IMPACT
- genome_build: hg19
- expression_unit: unknown
- nominal_sample_count: 2069
- nominal_patient_count: 2069
- count_definition: Dated cBioPortal API: n = 2,069 sample records and n = 2,069 exact public patient IDs
- publication_pmid: 34667026
- publication_doi: unknown
- official_url: https://www.cbioportal.org/study/summary?id=prad_msk_stopsack_2021
- source_version: cBioPortal import 2026-01-13; DataHub commit 165bd77077b03038f9c2ee104959eb474770b2a9
- checked_at: 2026-08-05
- verification_status: PARTIALLY_VERIFIED
- included_in_pilot: REVIEW
- notes: Exact patient and sample reuse with every other FAM018 resource is confirmed.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: prad_cdk12_mskcc_2020, prad_idhmut_msk_2025, prad_mcspc_mskcc_2020, prad_msk_2025, prad_msk_stopsack_2021, prad_mskcc_2017, prad_pik3r1_msk_2021, prostate_msk_2024.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
