---
{
  "name": "cohort_cohort004",
  "description": "Use when choosing the Ross-Adams Cambridge discovery and Stockholm validation publication resource resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT004",
    "GSE70768",
    "GSE70769",
    "GSE70770",
    "GSE71965",
    "GSE73011",
    "GSE73012",
    "GSE73076",
    "MICROARRAY",
    "PRJNA289507",
    "PRJNA289509",
    "PRJNA289512",
    "PRJNA292592",
    "PRJNA295974",
    "PRJNA295975",
    "PRJNA296053",
    "SNP_ARRAY"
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

- cohort_id: COHORT004
- cohort_name: Ross-Adams Cambridge discovery and Stockholm validation publication resource
- source_system: GEO|BioProject
- study_accession: GSE70770
- related_accessions: GSE70768|GSE70769|GSE71965|GSE73011|GSE73012|GSE73076|PRJNA289507|PRJNA289509|PRJNA289512|PRJNA292592|PRJNA295974|PRJNA295975|PRJNA296053
- portal_study_id: unknown
- disease_stage: LOCALIZED
- disease_context: Two separate recruitment cohorts packaged as one SuperSeries with expression-array and SNP-array component records
- assay_type: MICROARRAY|SNP_ARRAY
- platform: Illumina HumanHT-12 v4|Illumina HumanOmni2.5-8|Illumina HumanOmni2.5M-8v1-1|Affymetrix Genome-Wide Human SNP 6.0
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 808
- nominal_patient_count: 272
- count_definition: Public GEO component union: n = 808 GSM assay records and n = 272 exact source-visible patient aliases; this is not the publication analytic denominator or a molecularly confirmed independent-donor count
- publication_pmid: 26501111
- publication_doi: 10.1016/j.ebiom.2015.07.017
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE70770|https://pmc.ncbi.nlm.nih.gov/articles/PMC4588396/
- source_version: GEO live metadata and Europe PMC official full text/supplement retained 2026-08-05
- checked_at: 2026-08-05
- verification_status: CONFLICT
- included_in_pilot: REVIEW
- notes: GSE70770 adds n = 0 GSMs beyond its six SubSeries. Cambridge has n = 178 public patient aliases and Stockholm n = 94 with n = 0 exact cross-recruitment aliases. Paper n = 259 men, copied GEO n = 289 men, supplement n = 256 aliases and public GEO n = 272 aliases remain distinct source boundaries.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE70768, GSE70769, GSE70770, GSE71965, GSE73011, GSE73012, GSE73076.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
