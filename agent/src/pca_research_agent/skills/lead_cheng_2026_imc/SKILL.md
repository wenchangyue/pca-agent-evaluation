---
{
  "name": "lead_cheng_2026_imc",
  "description": "Unverified database lead: Cheng 2026 IMC and neoadjuvant-treatment single-cell resource.",
  "kind": "database",
  "keywords": [
    "2026",
    "Cheng",
    "IMC",
    "and",
    "neoadjuvant-treatment",
    "resource",
    "single-cell"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Cheng 2026 IMC and neoadjuvant-treatment single-cell resource.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 09; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [Dryad 10.5061/dryad.tqjq2bwb3](https://datadryad.org/dataset/doi:10.5061/dryad.tqjq2bwb3).
- **Data type and unit:** IMC cell-level scaled background-subtracted metal intensities for 38 proteins; SeekOne scRNA gene counts. Deposit also includes mouse tumor counts/FPKM and 293T ribosome profiling.
- **Stage / treatment; species:** Human acinar, intraductal and ductal cancers; ADT, HHT+ADT or untreated surgical tissues. Human and mouse experimental components must be separated; exact HHT regimen details **UNVERIFIED**.
- **Counts / evidence:** Dryad README: n = 71 IMC ROIs; n = 10 human scRNA tissue samples (4 ADT, 4 HHT+ADT, 2 untreated). Unique patient counts **UNVERIFIED**.
- **Access; licence:** Open processed files. Licence **UNVERIFIED** from direct repository inspection; official NLM indexed catalogue reports CC0-1.0, but direct catalogue opening was blocked.
- **Primary publication:** [PubMed PMID41707646](https://pubmed.ncbi.nlm.nih.gov/41707646/), DOI **10.1016/j.xcrm.2026.102619**, *A conserved eIF1A+ luminal cell-centered hypoxic and “cold” tumor microenvironment promotes pan-subtype prostate cancer progression*.
- **Typical uses:** Histological-subtype spatial proteomics; exploratory neoadjuvant immune changes.
- **Known pitfalls:** Small treatment groups; ROI/sample/patient denominators differ; mixed-species/model files. Preprint reports 39 proteins versus 38 in deposited README/published abstract; pin the version.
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
