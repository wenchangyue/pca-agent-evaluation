---
{
  "name": "cohort_cohort012",
  "description": "Use when choosing the Lineage plasticity in prostate cancer depends on JAK/STAT inflammatory signaling resource or its release.",
  "kind": "database",
  "keywords": [
    "COHORT012",
    "GSE210358",
    "GSE264573",
    "PRJNA865372",
    "SCRNA_SEQ",
    "SRP389538"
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

- cohort_id: COHORT012
- cohort_name: Lineage plasticity in prostate cancer depends on JAK/STAT inflammatory signaling
- source_system: GEO|SRA|BioSample
- study_accession: GSE210358
- related_accessions: PRJNA865372|SRP389538|GSE264573
- portal_study_id: unknown
- disease_stage: MCRPC
- disease_context: Human mCRPC adenocarcinoma and NEPC embedded in a mixed human/mouse/organoid series
- assay_type: SCRNA_SEQ
- platform: 10x Genomics|Illumina HiSeq 4000
- genome_build: unknown
- expression_unit: unknown
- nominal_sample_count: 14
- nominal_patient_count: 12
- count_definition: GEO has 14 human HMP sample records among 49 total records; the Science paper reports 12 human CRPC biopsy samples/patients
- publication_pmid: 35981096
- publication_doi: 10.1126/science.abn0478
- official_url: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE210358
- source_version: GEO last update 2024-08-09
- checked_at: 2026-08-03
- verification_status: CONFLICT
- included_in_pilot: YES
- notes: RunInfo has 49 SRX/49 BioSample/96 SRR; 14 human GSM declare reanalysis by GSE264573, but only 13 appear in PNAS Dataset S03 and HMP15 is the conflict case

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
