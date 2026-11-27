---
{
  "name": "lead_hartwig_medical_database",
  "description": "Unverified database lead: Hartwig Medical Database — CPCT-02 prostate metastatic-biopsy subset.",
  "kind": "database",
  "keywords": [
    "CPCT-02",
    "Database",
    "Hartwig",
    "Medical",
    "metastatic-biopsy",
    "prostate",
    "subset"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Hartwig Medical Database — CPCT-02 prostate metastatic-biopsy subset.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 10; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [Hartwig methods](https://hartwigmedical.github.io/documentation/data-access-request-methods.html) and [requests/terms](https://www.hartwigmedicalfoundation.nl/data/aanvragen-data/). Prostate subset accession **UNVERIFIED**.
- **Data type and unit:** Tumor–blood WGS, variants and copy-number profiles, indexed by biopsy/patient. RNA-seq coverage in this specific subset **UNVERIFIED**.
- **Stage / treatment; species:** mCRPC; CPCT-02 obtains biopsies before systemic treatment across treatment lines. Human.
- **Counts / evidence:** Vis et al. methods: n = 386 mCRPC samples, including n = 378 metastatic-site biopsies; unique patients **UNVERIFIED**. [Primary article](https://pmc.ncbi.nlm.nih.gov/articles/PMC11927350/) was search-readable; direct open CAPTCHA. Do not substitute whole-database counts.
- **Access; licence:** Controlled; institutional agreement, approval, public-interest/cancer-treatment research purpose, publication policy and privacy safeguards.
- **Primary publication:** [Vis et al., Genome Medicine 2025](https://pubmed.ncbi.nlm.nih.gov/40114169/), DOI **10.1186/s13073-025-01445-5**; PMID **40114169** (prostate subset publication).
- **Typical uses:** Metastatic-site genomics, structural alterations, DNA-repair features, treatment-linked research.
- **Known pitfalls:** CPCT-02, DRUP and WIDE are database sources, not automatically independent cohorts. Release, patient identities, prior therapy and biopsy sites need review.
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
