---
{
  "name": "cohort_cohort016",
  "description": "Use when choosing the The mutational landscape of lethal castration-resistant prostate cancer resource or its release.",
  "kind": "database",
  "keywords": [
    "ARRAY_CGH",
    "COHORT016",
    "COPY_NUMBER",
    "GSE35988",
    "MICROARRAY",
    "PRJNA151651",
    "STRUCTURAL_VARIANTS",
    "WES",
    "prad_mich"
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

- cohort_id: COHORT016
- cohort_name: The mutational landscape of lethal castration-resistant prostate cancer
- source_system: GEO|BioProject|cBioPortal
- study_accession: GSE35988
- related_accessions: PRJNA151651
- portal_study_id: prad_mich
- disease_stage: MIXED
- disease_context: Michigan lethal mCRPC resource with localized tumor and benign prostate comparators
- assay_type: MICROARRAY|ARRAY_CGH|WES|COPY_NUMBER|STRUCTURAL_VARIANTS
- platform: Agilent expression arrays|Agilent array CGH|WES
- genome_build: hg19
- expression_unit: GEO log2 test/reference; portal mRNA Z-score
- nominal_sample_count: 149
- nominal_patient_count: unknown
- count_definition: Exact specimen-alias union n=149 across n=122 GSE35988 specimens and n=121 portal samples; GEO has n=244 GSM assay records; portal has n=119 patient IDs; leakage-safe group union n=130 is not a confirmed independent-patient count
- publication_pmid: 22722839
- publication_doi: 10.1038/nature11125
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE35988|https://www.ncbi.nlm.nih.gov/bioproject/PRJNA151651|https://www.cbioportal.org/study/summary?id=prad_mich
- source_version: GEO last update 2019-01-23; DataHub 165bd77077b03038f9c2ee104959eb474770b2a9; live API 2026-08-05
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: REVIEW
- notes: GSE35988 and prad_mich share n=94 exact tumor specimen/patient aliases. Portal WES has n=61 tumor samples from n=59 patients; WA43 has three metastatic foci. PRJNA151651 is the GEO array BioProject alias with n=0 SRA records, not a WES run accession. The portal mRNA stable ID contains rna_seq although its n=94 samples exactly match the GEO microarrays.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE35988, prad_mich.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
