---
{
  "name": "lead_pcaprofiler_bolis_prostate",
  "description": "Unverified database lead: PCaProfiler / Bolis Prostate Cancer Transcriptome Atlas.",
  "kind": "database",
  "keywords": [
    "Atlas",
    "Bolis",
    "Cancer",
    "PCaProfiler",
    "Prostate",
    "Transcriptome"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: PCaProfiler / Bolis Prostate Cancer Transcriptome Atlas.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 04; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [atlas application](https://www.prostatecanceratlas.org/), opened as an empty text shell; [project landing page](https://prostatecanceratlas.com/), opened/indexed; [primary article](https://www.nature.com/articles/s41467-021-26840-5), indexed full text inspected, direct open blocked by redirect. Reproduction deposit DOI **10.5281/zenodo.5546618**, opening attempted but failed.
- **Data type and unit:** Harmonized bulk RNA-seq, VST-normalized expression per sample; linked experimental single-cell data. E-MTAB-9930 and E-MTAB-9903 are listed in the article, but accession pages **UNVERIFIED**.
- **Stage / treatment; species:** Normal, primary and mCRPC human tissue; linked LuCaP xenograft/LNCaP experiments include androgen/EZH2 perturbations. Human clinical atlas; human/mouse components in experimental arm.
- **Counts / evidence:** n = 1,223 bulk profiles in the original article's “Batch-effect correction and PCA” section. Unique patients and present portal-release counts **UNVERIFIED**.
- **Access; licence:** Public interface and deposited processed-data route described; interactive functionality/download not tested. Dataset licence **UNVERIFIED**.
- **Primary publication:** Bolis et al., *Dynamic prostate cancer transcriptome analysis delineates the trajectory to disease progression*, 2021. DOI **10.1038/s41467-021-26840-5**; PMID **34857732**.
- **Typical uses:** Explore expression across disease states and generate hypotheses about progression-associated programs.
- **Known pitfalls:** Reuses registered cohorts; inferred trajectories are not patient follow-up. Clinical bulk data and experimental xenografts require separate interpretation. Article records a 2025 interface-link update; do not use obsolete addresses.
- **Checked:** 2026-10-16.

## Steps
Verify source identity, version, access, licence, units, counts and intended use before use.
Controlled access requires the stated permissions; this card grants none. Controlled raw
files do not make the publication's supplementary per-patient tables unavailable: list them
with pca_lookup(source="supplementary_files", query=<DOI>) before declaring data blocked.

## Definitions the answer must state
Source version, statistical unit, disease/treatment context and unresolved fields.

## Pitfalls
Counts are source snapshots, not independently deduplicated totals.
Integrated portals may reuse registered cohorts; absence from a registry does not
establish independent patients. Article licences do not establish dataset licences.

## Must not claim
Do not promote UNVERIFIED fields, scouting judgments or this card into verified facts,
admission, independent validation or completed analysis.

## Labelling
Leads are not facts; verify before use.
Status: UNVERIFIED_LEAD. Host computation is "host-computed, not agent-verified".
