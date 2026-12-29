---
{
  "name": "cohort_cohort014",
  "description": "Use when choosing the Exome sequencing identifies recurrent SPOP, FOXA1 and MED12 mutations in prostate cancer resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT014",
    "SNP_ARRAY",
    "WES",
    "prad_broad",
    "prad_broad_2013",
    "prad_cpcg_2017",
    "prad_p1000"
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

- cohort_id: COHORT014
- cohort_name: Exome sequencing identifies recurrent SPOP, FOXA1 and MED12 mutations in prostate cancer
- source_system: cBioPortal
- study_accession: prad_broad
- related_accessions: prad_broad_2013|prad_cpcg_2017|prad_p1000
- portal_study_id: prad_broad
- disease_stage: LOCALIZED
- disease_context: Broad/Cornell localized prostatectomy cohort
- assay_type: WES|SNP_ARRAY
- platform: unknown
- genome_build: hg19
- expression_unit: unknown
- nominal_sample_count: 123
- nominal_patient_count: 123
- count_definition: Current cBioPortal study membership has 123 unique public patient IDs and 123 sample IDs; the portal description separately states WES of 112 tumors, so portal membership and publication assay denominators remain distinct
- publication_pmid: 22610119
- publication_doi: 10.1038/ng.2279
- official_url: https://www.cbioportal.org/study/summary?id=prad_broad
- source_version: cBioPortal/DataHub dated snapshot
- checked_at: 2026-08-05
- verification_status: CONFLICT
- included_in_pilot: REVIEW
- notes: Exact public-ID overlaps are 14 with prad_broad_2013, 103 with prad_cpcg_2017 and 106 with prad_p1000; these establish reuse but do not resolve every source-publication assay denominator.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: TCGA-PRAD, prad_broad, prad_broad_2013, prad_cpcg_2017, prad_p1000, prad_su2c_2015, prad_tcga, prad_tcga_gdc, prad_tcga_pan_can_atlas_2018, prad_tcga_pub, prostate_dkfz_2018.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
