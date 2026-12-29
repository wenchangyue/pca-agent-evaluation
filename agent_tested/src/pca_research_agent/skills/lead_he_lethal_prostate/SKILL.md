---
{
  "name": "lead_he_lethal_prostate",
  "description": "Unverified database lead: He lethal prostate cancer single-cell resource.",
  "kind": "database",
  "keywords": [
    "He",
    "cancer",
    "lethal",
    "prostate",
    "resource",
    "single-cell"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: He lethal prostate cancer single-cell resource.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 20; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [SCP1244](https://singlecell.broadinstitute.org/single_cell/study/SCP1244/transcriptional-mediators-of-treatment-resistance-in-lethal-prostate-cancer), [phs001988.v1.p1](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001988.v1.p1) and [primary article](https://pmc.ncbi.nlm.nih.gov/articles/PMC7960507/).
- **Data type and unit:** Smart-seq2 scRNA-seq, TPM per cell; matched bulk RNA/WES where available.
- **Stage / treatment; species:** mCRPC bone/lymph-node/liver biopsies, before/after enzalutamide exposure; one small-cell carcinoma. Human.
- **Counts / evidence:** Paper Results: n = 2,170 post-QC cells, n = 15 biopsies, n = 14 patients. dbGaP v1 lists n = 38 consented subjects in a broader study also containing high-risk localized specimens.
- **Access; licence:** Public processed expression/clusters; controlled dbGaP sequencing with Data Use Certification. Processed-data licence **UNVERIFIED**.
- **Primary publication:** He et al., Nature Medicine 2021; DOI **10.1038/s41591-021-01244-6**; PMID **33664492**.
- **Typical uses:** AR isoforms, treatment-associated states, immune clonotypes.
- **Known pitfalls:** Small donor count, repeated biopsy and metastatic-site confounding. dbGaP v1 is superseded by v2; current-version membership **UNVERIFIED**.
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
