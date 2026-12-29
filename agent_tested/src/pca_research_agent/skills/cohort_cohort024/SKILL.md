---
{
  "name": "cohort_cohort024",
  "description": "Use when choosing the Genomic hallmarks of localized non-indolent prostate cancer CPC-GENE resource resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT024",
    "WES",
    "WGS",
    "prad_broad",
    "prad_broad_2013",
    "prad_cpcg_2017",
    "prad_p1000",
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

- cohort_id: COHORT024
- cohort_name: Genomic hallmarks of localized non-indolent prostate cancer CPC-GENE resource
- source_system: cBioPortal
- study_accession: prad_cpcg_2017
- related_accessions: prad_tcga|prad_broad|prad_broad_2013|prad_p1000
- portal_study_id: prad_cpcg_2017
- disease_stage: LOCALIZED
- disease_context: CPC-GENE publication resource combined with multiple public localized prostate cohorts
- assay_type: WGS|WES
- platform: Multiple
- genome_build: hg19
- expression_unit: unknown
- nominal_sample_count: 477
- nominal_patient_count: unknown
- count_definition: Pinned cBioPortal files contain n = 477 portal patient aliases and n = 477 portal sample records across official source strata 205/130/87/41/10/4. PMID 28068672 separately reports n = 200 WGS and n = 277 additional WES tumour sequences. The equal totals do not establish one-to-one donor or assay-to-alias mapping; endpoint-wide independent-donor n is unresolved.
- publication_pmid: 28068672
- publication_doi: 10.1038/nature20788
- official_url: https://www.cbioportal.org/study/summary?id=prad_cpcg_2017
- source_version: cBioPortal/DataHub dated snapshot
- checked_at: 2026-08-12
- verification_status: PARTIALLY_VERIFIED
- included_in_pilot: REVIEW
- notes: Only n = 130 aliases carry the CPC-GENE source label; this stratum is not identified with the paper's n = 200 WGS series. Portal aliases, sample records, tumour sequence records and donors remain distinct units.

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
