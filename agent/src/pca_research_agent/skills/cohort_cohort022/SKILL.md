---
{
  "name": "cohort_cohort022",
  "description": "Use when choosing the Current GDC TCGA prostate adenocarcinoma case set resource or its release.",
  "kind": "database",
  "keywords": [
    "BULK_RNA_SEQ",
    "COHORT022",
    "DNA_METHYLATION",
    "MIRNA_SEQ",
    "RPPA",
    "SNP_ARRAY",
    "TCGA-PRAD",
    "WES",
    "WGS",
    "prad_tcga",
    "prad_tcga_gdc",
    "prad_tcga_pan_can_atlas_2018",
    "prad_tcga_pub"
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

- cohort_id: COHORT022
- cohort_name: Current GDC TCGA prostate adenocarcinoma case set
- source_system: GDC|TCGA
- study_accession: TCGA-PRAD
- related_accessions: prad_tcga_pub|prad_tcga|prad_tcga_pan_can_atlas_2018|prad_tcga_gdc
- portal_study_id: unknown
- disease_stage: LOCALIZED
- disease_context: Current released GDC case set for TCGA prostate adenocarcinoma
- assay_type: WES|WGS|BULK_RNA_SEQ|MIRNA_SEQ|SNP_ARRAY|DNA_METHYLATION|RPPA
- platform: Multiple
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: unknown
- nominal_patient_count: 500
- count_definition: Dated GDC cases API returns 500 unique case submitter IDs; biospecimen/sample records were not enumerated in this patient-set audit
- publication_pmid: unknown
- publication_doi: unknown
- official_url: https://portal.gdc.cancer.gov/projects/TCGA-PRAD
- source_version: GDC live case snapshot 2026-08-05
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: REVIEW
- notes: Patient set is identical to the checked cBioPortal Firehose and GDC-import patient sets; sample counts remain blank because GDC biospecimen hierarchy was not collapsed into portal samples.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: TCGA-PRAD, prad_cpcg_2017, prad_p1000, prad_tcga, prad_tcga_gdc, prad_tcga_pan_can_atlas_2018, prad_tcga_pub.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
