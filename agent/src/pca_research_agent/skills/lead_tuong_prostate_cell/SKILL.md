---
{
  "name": "lead_tuong_prostate_cell",
  "description": "Unverified database lead: Tuong Prostate Cell Atlas.",
  "kind": "database",
  "keywords": [
    "Atlas",
    "Cell",
    "Prostate",
    "Tuong"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Tuong Prostate Cell Atlas.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 21; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [Prostate Cell Atlas](https://www.prostatecellatlas.org/); portal states **EGAS00001005787**. Direct EGA record opening **UNVERIFIED** because the apparent portal link resolved back to the portal.
- **Data type and unit:** scRNA-seq atlas, public `.h5ad`/`.rds` and viewer; cell-level expression, numerical matrix units **UNVERIFIED**.
- **Stage / treatment; species:** Cancer/adjacent-normal diagnostic biopsies; precise stage/treatment history **UNVERIFIED**. Human atlas; mouse validation in the paper is separate.
- **Counts / evidence:** Official indexed [primary PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC8721283/), Results/Figure 1: n = 10 subjects, paired biopsies (20 tissues, arithmetic), n = 15,492 post-QC cells. Direct PMC open returned CAPTCHA.
- **Access; licence:** Public processed portal downloads; raw EGA data controlled by DAC. Dataset-specific licence **UNVERIFIED**; general legal page does not establish it.
- **Primary publication:** Tuong et al., *Resolving the immune landscape of human prostate at a single-cell level in health and cancer*, Cell Reports 2021; DOI **10.1016/j.celrep.2021.110132**, displayed by official portal.
- **Typical uses:** Prostate immune-cell reference and macrophage states.
- **Known pitfalls:** Immune-enriching preparation; paired tissues require donor-aware comparisons; prognostic signatures do not establish causal immune effects.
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
