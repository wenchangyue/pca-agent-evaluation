---
{
  "name": "lead_pcta_you_cedars",
  "description": "Unverified database lead: PCTA — You/Cedars-Sinai Prostate Cancer Transcriptome Atlas.",
  "kind": "database",
  "keywords": [
    "Atlas",
    "Cancer",
    "Cedars-Sinai",
    "PCTA",
    "Prostate",
    "Transcriptome",
    "You"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: PCTA — You/Cedars-Sinai Prostate Cancer Transcriptome Atlas.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 03; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** [primary PubMed record](https://pubmed.ncbi.nlm.nih.gov/27302169/), opened with abstract and figure captions; [original PCTA portal](http://www.thepcta.org/), opening failed.
- **Data type and unit:** Integrated expression profiles and pathway-based PCS1–3 subtype annotations per specimen. Current downloadable numeric scale **UNVERIFIED**.
- **Stage / treatment; species:** Primary and metastatic prostate cancer with benign comparators; treatment heterogeneous, exact treatment inventory **UNVERIFIED**. Human atlas; separate experimental validation includes cell lines/mouse models.
- **Counts / evidence:** n = 1,321 tumor transcriptome profiles from 38 cohorts (PubMed abstract); n = 2,115 cases in broader clinical-composition display (Figure 1 caption). Unique patients **UNVERIFIED**; these denominators must not be interchanged.
- **Access; licence:** Historically public web exploration; current portal access **UNVERIFIED**. Data licence **UNVERIFIED**.
- **Primary publication:** You et al., *Integrated Classification of Prostate Cancer Reveals a Novel Luminal Subtype with Poor Outcome*, 2016. DOI **10.1158/0008-5472.CAN-16-0902**; PMID **27302169**.
- **Typical uses:** Explore PCS subtypes and stage-associated expression; locate original cohorts for subsequent validation.
- **Known pitfalls:** Different resource from Bolis PCaProfiler below. Aggregated cohorts include existing data; PCS labels are not equivalent to PAM50 labels. Historical portal availability needs rechecking before recommending an executable workflow.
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
