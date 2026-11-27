---
{
  "name": "cohort_cohort035",
  "description": "Use when choosing the MSKCC 79-patient recurrence expression cohort resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT035",
    "GSE25136",
    "MICROARRAY",
    "PMID:15948174::MSKCC_79_PATIENT_COHORT"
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

- cohort_id: COHORT035
- cohort_name: MSKCC 79-patient recurrence expression cohort
- source_system: GEO|PUBLICATION_DEFINED_COHORT
- study_accession: GSE25136
- related_accessions: PMID:15948174::MSKCC_79_PATIENT_COHORT
- portal_study_id: unknown
- disease_stage: LOCALIZED
- disease_context: Clinically localized prostate cancer treated by radical prostatectomy at MSKCC in 1993-1999
- assay_type: MICROARRAY
- platform: Affymetrix Human Genome U133A
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 79
- nominal_patient_count: 79
- count_definition: n = 79 GSE25136 assay/sample records from n = 79 patients; the upstream Stephenson publication-defined cohort is the same recruitment cohort and is not an additional resource or patient set
- publication_pmid: 19343730|15948174
- publication_doi: 10.1002/pros.20961|10.1002/cncr.21157
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE25136
- source_version: GEO quick SOFT, source-paper BioC and official PubMed XML retained 2026-08-12
- checked_at: 2026-08-12
- verification_status: CONFLICT
- included_in_pilot: REVIEW
- notes: GSE25136 explicitly reanalyses the Stephenson MSKCC 79-patient dataset. Outcome labels differ between versions: 37/42 recurrent/nonrecurrent upstream versus updated 39/40 in the deposit paper; total cohort n = 79 is unchanged. No upstream accession is invented.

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
