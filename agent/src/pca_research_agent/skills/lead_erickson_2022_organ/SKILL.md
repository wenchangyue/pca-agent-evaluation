---
{
  "name": "lead_erickson_2022_organ",
  "description": "Unverified database lead: Erickson 2022 organ-wide spatial clonal atlas — prostate subset.",
  "kind": "database",
  "keywords": [
    "2022",
    "Erickson",
    "atlas",
    "clonal",
    "organ-wide",
    "prostate",
    "spatial",
    "subset"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Erickson 2022 organ-wide spatial clonal atlas — prostate subset.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 06; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [EGAS00001006124](https://ega-archive.org/studies/EGAS00001006124) and [EGAD00001008644](https://ega-archive.org/datasets/EGAD00001008644).
- **Data type and unit:** Original 1k spatial arrays and 10x Visium, gene counts and RNA-inferred CNV per spot.
- **Stage / treatment; species:** Cancer-containing radical-prostatectomy organs and benign tissue; pretreatment details **UNVERIFIED**. Human.
- **Counts / evidence:** EGA description: n = 58 sections from n = 2 patients; patient 1 has 21 original-array and 9 Visium sections, patient 2 has 28 Visium sections.
- **Access; licence:** Controlled raw reads; EGA policy specifies nonprofit biomedical research, ethics approval, project-specific agreement and redistribution restrictions. Paper lists public matrices/histology at Mendeley DOI **10.17632/svw96g68dv.1**; DOI open failed, so current processed access/licence **UNVERIFIED**.
- **Primary publication:** [Erickson et al., Nature 2022](https://www.nature.com/articles/s41586-022-05023-2), DOI **10.1038/s41586-022-05023-2**; PMID **35948708**.
- **Typical uses:** Spatial clonal structure, CNV-inference benchmarking, sampling effects.
- **Known pitfalls:** Many sections but only two prostate donors; platform measurements can overlap biologically. Article-wide 120,000 regions/ten patients includes other organs. RNA-inferred CNV is not direct DNA validation.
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
