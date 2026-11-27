---
{
  "name": "cohort_cohort017",
  "description": "Use when choosing the Plasma cells are enriched in localized prostate cancer in Black men and are associated with improved outcomes resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT017",
    "GSE153352",
    "GSE157547",
    "GSE157548",
    "MICROARRAY",
    "PRJNA644900",
    "PRJNA661755",
    "PRJNA661756"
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

- cohort_id: COHORT017
- cohort_name: Plasma cells are enriched in localized prostate cancer in Black men and are associated with improved outcomes
- source_system: GEO|BioProject
- study_accession: GSE157548
- related_accessions: GSE153352|GSE157547|PRJNA661755|PRJNA644900|PRJNA661756
- portal_study_id: unknown
- disease_stage: LOCALIZED
- disease_context: JHMI discovery cohort and independent DVA validation cohort within one SuperSeries resource
- assay_type: MICROARRAY
- platform: Affymetrix Human Exon 1.0 ST Array (GPL5175)
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 838
- nominal_patient_count: 838
- count_definition: Official cohort-membership sum: JHMI n = 300 patients/arrays plus DVA n = 538 patients/arrays; SuperSeries adds n = 0 GSMs. The n = 838 namespaced patient groups are not a molecularly confirmed cross-recruitment donor census.
- publication_pmid: 33568675
- publication_doi: 10.1038/s41467-021-21245-w
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157548
- source_version: GEO quick SOFT and linked official paper/supplement, checked 2026-08-05
- checked_at: 2026-08-05
- verification_status: VERIFIED
- included_in_pilot: REVIEW
- notes: GSE153352 and GSE157547 reuse raw local labels PCA.1 through PCA.300 across separate JHMI and DVA recruitments. These n = 300 identifier collisions are not patient-overlap evidence. Namespace all labels by recruitment. DVA individual race is absent from GEO; a 538-row supplement alignment is HIGH_PROBABILITY and remains REVIEW_REQUIRED for individual race analysis.

## Steps
Use the official_url and recorded accession to plan access. Call pca_find_data to
check the intended use before execution; this card neither downloads nor admits data.
Controlled raw files do not make a publication's supplementary per-patient tables
unavailable: list them with pca_lookup(source="supplementary_files", query=<DOI>).

## Definitions the answer must state
Release, assay, statistical unit, count_definition, missing fields and intended use.

## Pitfalls
Overlap partners from overlap_edges.tsv: GSE153352, GSE157547, GSE157548.
Do not use as independent validation. No recorded edge does not establish independence.
Keep the source verification_status and notes above visible, including conflicts.

## Must not claim
Do not equate samples with patients, source verification with admission, or association
with mechanism. Missing data is not wild type or negative.

## Labelling
Source fields are release-verified metadata, subject to their recorded verification_status.
Only checked admitted-tool outputs are agent-verified analysis; other computation is
"host-computed, not agent-verified".
