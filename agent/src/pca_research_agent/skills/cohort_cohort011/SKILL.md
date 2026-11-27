---
{
  "name": "cohort_cohort011",
  "description": "Use when choosing the Single cell analysis reveals transcriptomic remodellings in distinct cell types that contribute to human prostate cancer progression resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT011",
    "GSE141445",
    "GSE210347",
    "HRA000312",
    "PRJCA002816",
    "PRJNA593510",
    "SAMN13480418",
    "SCRNA_SEQ"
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

- cohort_id: COHORT011
- cohort_name: Single cell analysis reveals transcriptomic remodellings in distinct cell types that contribute to human prostate cancer progression
- source_system: GEO|BioProject|BioSample|GSA-Human
- study_accession: GSE141445
- related_accessions: PRJNA593510|SAMN13480418|HRA000312|PRJCA002816|GSE210347
- portal_study_id: unknown
- disease_stage: MIXED
- disease_context: Primary prostate cancer with one lymphatic-metastasis specimen; source resource later reused in a pan-cancer reanalysis
- assay_type: SCRNA_SEQ
- platform: 10x Genomics|Illumina NovaSeq 6000
- genome_build: hg38
- expression_unit: unknown
- nominal_sample_count: 13
- nominal_patient_count: 12
- count_definition: GSE141445 packages 13 tissue specimens and 36424 cells under one GSM. Public HRA000312 metadata explicitly maps 13 samples/BioSamples to 12 individuals; SC171 and SC172 share HRI047907. GEO separately exposes 13 unmatched patient aliases, retained as a conflict.
- publication_pmid: 33420488
- publication_doi: 10.1038/s41556-020-00613-6
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141445|https://ngdc.cncb.ac.cn/gsa-human/browse/HRA000312|https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210347
- source_version: GEO, GSA-Human, paper supplement and GSE210347 submission metadata checked 2026-08-05
- checked_at: 2026-08-05
- verification_status: CONFLICT
- included_in_pilot: REVIEW
- notes: One GSM is a container, not one patient. HRA000312 raw data are controlled; no controlled files were accessed. GSE210347 officially reanalyzes GSM4203181 and includes 11 high-probability SCxxx specimen partitions, so the whole resources cannot be independent external-validation cohorts.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: unknown (no matching edge recorded).
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
