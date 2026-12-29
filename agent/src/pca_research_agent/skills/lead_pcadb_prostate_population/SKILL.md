---
{
  "name": "lead_pcadb_prostate_population",
  "description": "Unverified database lead: PCaDB — prostate population transcriptome portal.",
  "kind": "database",
  "keywords": [
    "PCaDB",
    "population",
    "portal",
    "prostate",
    "transcriptome"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: PCaDB — prostate population transcriptome portal.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 01; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [author-maintained repository](https://github.com/rli012/PCaDB), opened; [portal](http://bioinfo.jialab-ucr.org/PCaDB/), opening failed. Not the unrelated androgen-responsive proteomics database also named PCaDB.
- **Data type and unit:** Harmonized bulk transcriptomes and clinical metadata, sample-level; normal-prostate single-cell reference. Exact expression units vary by source and are **UNVERIFIED** for current downloads.
- **Stage / treatment; species:** Normal prostate, primary and metastatic cancer; treatment varies by constituent cohort and is **UNVERIFIED** at portal level. Human.
- **Counts / evidence:** n = 77 transcriptomic datasets, n = 9,068 patient samples, approximately n = 30,000 normal-prostate cells: opened [official `ui.R`, “About PCaDB”](https://github.com/rli012/PCaDB/blob/master/ui.R). Unique patients **UNVERIFIED**; these are author-displayed counts, not a current file census.
- **Access; licence:** Public source repository; current hosted application availability **UNVERIFIED**. Dataset/software reuse licence **UNVERIFIED**.
- **Primary publication:** Li et al., *PCaDB — a comprehensive and interactive database for transcriptomes from prostate cancer population cohorts*, bioRxiv, DOI **10.1101/2021.06.29.449134**; linked by official README; DOI opening failed. Peer-reviewed successor **UNVERIFIED**.
- **Typical uses:** Find expression cohorts and clinical endpoints; compare published prognostic signatures.
- **Known pitfalls:** Reuses registered cohorts; aggregation cannot establish independent validation. Release counts differ from older preprint versions; endpoint definitions and normalization require source-level review.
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
