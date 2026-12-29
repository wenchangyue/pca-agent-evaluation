---
{
  "name": "cohort_cohort006",
  "description": "Use when choosing the Metastatic Prostate Cancer (SU2C/PCF Dream Team, Cell 2015) resource or its release.",
  "kind": "database",
  "keywords": [
    "BULK_RNA_SEQ",
    "CNA",
    "COHORT006",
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
Admission: NOT_AGENT_EXECUTABLE — the agent cannot run it; if the data are public, the host computes on this cohort and labels the result 'host-computed, not agent-verified'. Never replace a named cohort with an admitted one.
Admission applies only to the assessment's declared uses; runtime gates still apply.

- cohort_id: COHORT006
- cohort_name: Metastatic Prostate Cancer (SU2C/PCF Dream Team, Cell 2015)
- source_system: cBioPortal|dbGaP
- study_accession: prad_su2c_2015
- related_accessions: phs000915|prad_su2c_2019
- portal_study_id: prad_su2c_2015
- disease_stage: MCRPC
- disease_context: Metastatic castration-resistant prostate cancer
- assay_type: WES|BULK_RNA_SEQ|CNA|STRUCTURAL_VARIANTS
- platform: Multiple
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 150
- nominal_patient_count: 150
- count_definition: Dated cBioPortal/DataHub snapshot contains 150 metastatic tumor sample IDs from 150 patient IDs; all 150 patients map into the expanded 2019 release
- publication_pmid: 26000489
- publication_doi: 10.1016/j.cell.2015.05.001
- official_url: https://www.cbioportal.org/study/summary?id=prad_su2c_2015
- source_version: cBioPortal/DataHub dated snapshot
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: YES
- notes: The 2019 source paper explicitly expands this resource from 150 to 429 patients. Whole-release use as independent validation is rejected; retain individual mapping evidence classes.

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
