---
{
  "name": "lead_toparp_b_acquired",
  "description": "Unverified database lead: TOPARP-B acquired PARP-inhibitor resistance longitudinal cfDNA resource.",
  "kind": "database",
  "keywords": [
    "PARP-inhibitor",
    "TOPARP-B",
    "acquired",
    "cfDNA",
    "longitudinal",
    "resistance",
    "resource"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: TOPARP-B acquired PARP-inhibitor resistance longitudinal cfDNA resource.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 12; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [EGAD50000000407](https://ega-archive.org/datasets/EGAD50000000407), linked EGAS50000000280/EGAS50000000281. EGA title spells “TOAPR-B.”
- **Data type and unit:** cfDNA WGS/WES and sequencing files; longitudinal blood specimens.
- **Stage / treatment; species:** mCRPC with DDR alterations; olaparib treatment and acquired resistance. Human.
- **Counts / evidence:** EGA: n = 255 samples. Primary methods focus on n = 19 BRCA2/PALB2-mutated responders plus n = 9 BRCA2-homozygously-deleted responders, selected from 43 confirmed responders. Whole-deposit unique patients **UNVERIFIED**. [Primary article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7618010/) indexed text inspected; direct open CAPTCHA.
- **Access; licence:** Controlled EGA, intended-use disclosure, citation, confidentiality/data-protection terms. Intermediate files at [Zenodo DOI 10.5281/zenodo.10853381](https://zenodo.org/doi/10.5281/zenodo.10853381) are **restricted** per indexed record; direct retrieval failed.
- **Primary publication:** [Seed et al., Cancer Cell 2024](https://pubmed.ncbi.nlm.nih.gov/39577422/), DOI **10.1016/j.ccell.2024.10.015**; PMID **39577422**.
- **Typical uses:** Reversion mutations, clonal dynamics, PARPi resistance.
- **Known pitfalls:** Selected responders and repeated draws preclude unselected prevalence estimates; assay coverage varies. Public metadata do not imply open files.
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
