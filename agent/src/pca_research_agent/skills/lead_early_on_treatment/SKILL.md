---
{
  "name": "lead_early_on_treatment",
  "description": "Unverified database lead: Early on-treatment ctDNA during first-line enzalutamide/abiraterone.",
  "kind": "database",
  "keywords": [
    "Early",
    "abiraterone",
    "ctDNA",
    "during",
    "enzalutamide",
    "first-line",
    "on-treatment"
  ],
  "status": "UNVERIFIED_LEAD"
}
---

## When to use
Discover a possible resource: Early on-treatment ctDNA during first-line enzalutamide/abiraterone.

## When not to use
Do not treat this lead as verified metadata or dataset admission.

## Data and release choice
Source: S-8_database_leads_2026-10-16.md, entry 14; checked 2026-10-16.
The following fields are copied from scouting, not independently verified.

- **Accession / URL:** Opened [EGAS00001006856](https://ega-archive.org/studies/EGAS00001006856) and [EGAD00001010105](https://ega-archive.org/datasets/EGAD00001010105).
- **Data type and unit:** Targeted paired-end DNA FASTQ; publication derives circulating tumor fraction and copy-number profiles. Unit is blood specimen/time point.
- **Stage / treatment; species:** mCRPC, baseline and four weeks after first-line ARPI; observational NCT02426333/NCT02471469. Human.
- **Counts / evidence:** EGA: n = 242 samples; publication abstract: n = 81 patients. Mapping all archive records to specimen classes **UNVERIFIED**.
- **Access; licence:** Controlled EGA, DAA; explicit DUO terms permit health/medical/biomedical research and non-commercial use only.
- **Primary publication:** Tolmeijer et al., Clinical Cancer Research 2023, DOI **10.1158/1078-0432.CCR-22-2998**; PMID **UNVERIFIED**. [Primary publisher source found by search](https://aacrjournals.org/clincancerres/article-pdf/29/15/2835/3350783/2835.pdf).
- **Typical uses:** Early molecular response and longitudinal biomarker/outcome associations.
- **Known pitfalls:** Observational treatment allocation; low baseline ctDNA affects change estimates; 242 records are not 242 patients. EGA lists two files despite 242 samples, so file packaging/sample manifest needs clarification.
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
