---
{
  "name": "lead_pixdb_prostate_integrative",
  "description": "Unverified database lead: PIXdb — Prostate Integrative Expression Database.",
  "kind": "database",
  "keywords": [
    "Database",
    "Expression",
    "Integrative",
    "PIXdb",
    "Prostate"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: PIXdb — Prostate Integrative Expression Database.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 02; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [official primary article archive](https://pmc.ncbi.nlm.nih.gov/articles/PMC7838904/), indexed full-text passage inspected; open returned CAPTCHA. [PIXdb](http://www.pixdb.org.uk), opening failed; [PubMed record](https://pubmed.ncbi.nlm.nih.gov/33477882/) opened with empty extracted body.
- **Data type and unit:** Integrated microarray/RNA-seq mRNA profiles per tissue sample; platform-specific expression transformed for integration, not raw counts.
- **Stage / treatment; species:** Normal/benign, adjacent normal, HGPIN, localized primary, primary with metastasis, metastatic tissue. Source inclusion selected untreated biological types. Human.
- **Counts / evidence:** n = 1,488 retained profiles from 20 datasets (2 RNA-seq, 18 array), out of n = 2,396 collected profiles: primary article Introduction, Methods §2.1, Results §3.1. Unique patient count **UNVERIFIED**.
- **Access; licence:** Publication describes free online interrogation; current portal/data retrieval **UNVERIFIED**. Dataset licence **UNVERIFIED**.
- **Primary publication:** Marzec et al., *The Transcriptomic Landscape of Prostate Cancer Development and Progression: An Integrative Analysis*, 2021. DOI **10.3390/cancers13020345**; PMID **33477882**.
- **Typical uses:** Explore stage-associated expression, particularly HGPIN and benign-to-primary comparisons.
- **Known pitfalls:** Legacy source cutoff December 2013; cross-platform integration and tissue purity affect comparisons. Cross-sectional stages are not longitudinal progression; constituent studies overlap existing resources.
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
