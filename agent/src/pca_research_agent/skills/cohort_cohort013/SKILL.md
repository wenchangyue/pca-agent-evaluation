---
{
  "name": "cohort_cohort013",
  "description": "Use when choosing the Single-cell analysis of treatment-resistant prostate cancer: Implications of cell state changes for cell surface antigen-targeted therapies resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT013",
    "DUOS-000115",
    "GSE210358",
    "GSE264573",
    "PRJNA1103171",
    "SCRNA_SEQ",
    "SRP503345"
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

- cohort_id: COHORT013
- cohort_name: Single-cell analysis of treatment-resistant prostate cancer: Implications of cell state changes for cell surface antigen-targeted therapies
- source_system: GEO|SRA|BioSample
- study_accession: GSE264573
- related_accessions: PRJNA1103171|SRP503345|GSE210358|DUOS-000115
- portal_study_id: unknown
- disease_stage: MIXED
- disease_context: Naive/castration-sensitive prostate cancer and late-stage CRPC/NEPC
- assay_type: SCRNA_SEQ
- platform: 10x Genomics|Illumina NovaSeq 6000
- genome_build: hg38
- expression_unit: unknown
- nominal_sample_count: 23
- nominal_patient_count: 21
- count_definition: PNAS Dataset S03 has 23 tumor rows and 21 patient IDs after filling the two within-patient specimen rows; GEO registers only four newly generated GSMs
- publication_pmid: 38968122
- publication_doi: 10.1073/pnas.2322203121
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE264573
- source_version: GEO last update 2024-08-09
- checked_at: 2026-08-03
- verification_status: CONFLICT
- included_in_pilot: YES
- notes: Final analysis arithmetic is 13 old GSE210358 specimens/12 patients + 4 new specimens/3 patients + 6 DUOS specimens/patients; HMP15 has an official GEO relation but is absent from Dataset S03

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: DUOS-000115, GSE210358, GSE264573.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
