---
{
  "name": "expression_and_pathway",
  "description": "Use for host-led expression comparisons or pathway enrichment with explicit measurement and gene-set definitions.",
  "kind": "task",
  "keywords": [
    "expression",
    "pathway",
    "RNA",
    "DESeq2",
    "enrichment",
    "gene sets"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Guide the host from an expression question to a reproducible contrast or enrichment analysis.

## When not to use

Do not treat expression as protein abundance, pathway activity or a perturbation mechanism.

## Data and release choice

Read matching database cards, identify disease/treatment context and expression unit, and check use rights and patient overlap. Public expression inputs are not admitted by the current lean public recipes (analysis/data_catalog.py). A local copy does not bypass public-data admission.

## Default choices when unspecified

Apply relevant rules before analysis; defaults do not grant admission.

- Recurrence after prostatectomy: BCR, GDC Biotab (UA-0002). Report both `bcr_event_source` values: `patient_and_follow_up` (unchanged default) and `patient_table_only`.
- Disease-free survival: cBioPortal DFS in the named release. Without a named release, prefer Firehose Legacy DFS for completeness (494/500 versus PanCan 334/494); state diagnosis versus initial-treatment time origins. Progression/PFS: PanCan PFS. Never present OS as recurrence.
- Unspecified endpoint ("prognosis", "outcome", "survival" with no type): the tool runs every admitted endpoint of the chosen release (PanCan: OS, PFS, DFS; Firehose: OS, DFS) as equally weighted co-primary analyses; `endpoint_scope="as_specified"` turns it off. Report all in the first paragraph with n and events; do not pick the endpoint with the best p.
- Named cohort that is not agent-executable: answer for that cohort with labelled host computation; an admitted TCGA analysis is a supplement, never a replacement.
- Follow the named release; otherwise choose by endpoint completeness and state why. Never pool releases.
- Unqualified deletion/loss or amplification/gain: set `definition_scope="unqualified"`; report {-1,-2}/{-2} or {+1,+2}/{+2} as equally prominent co-primary definitions in the first paragraph, neither alone. Stated states: use `definition_scope="as_specified"` with those states; retain sensitivity.
- Mutation: `non_silent`; report classes. The implemented rule excludes Silent, Intron, 3'UTR, 5'UTR, 3'Flank, 5'Flank, IGR and RNA (`analysis/public_fetch.py`).
- Screens over more than one gene: use `multi_gene_screen`, prespecify the gene list, report the number of tests and Benjamini–Hochberg FDR, and treat hits as hypotheses.
- Before calling a cohort independent validation, call `pca_check_independence`. `NOT_INDEPENDENT` is not validation; unknown IDs or absent edges do not prove independence.
- Race: use GDC Biotab (UA-0003) and say "recorded race", not ancestry.

## Steps

1. Call `pca_find_data(method="differential_expression")` to inspect actual availability; a catalog lead is not admission.
2. For authorized host work, record dataset/release, file hashes, gene identifiers, counts versus transformed values and patient/sample mapping.
3. Specify comparison, reference, covariates and pairing before calculation; use integer counts for DESeq2 and patient-blocked complete pairs where appropriate.
4. Check filtering, normalization and model diagnostics; report effect sizes and multiple-testing correction.
5. For preranked enrichment, record signed finite ranking statistic, unique gene IDs, gene-set release and size filters; retain leading genes and uncertainty.

## Definitions the answer must state

Unit, biological groups, counts/normalization, pairing, covariates, tested-gene universe, rank definition, gene-set version, thresholds and n per group.

## Pitfalls

Integer-count methods do not accept arbitrary normalized expression. Paired observations are not independent patients. Enrichment does not establish pathway activity. Sources: analysis/recipes.py and AGENTS.md concept boundaries.

## Must not claim

Do not claim causal pathway activation or agent execution for host calculations.

## Labelling

Label every analysis result "host-computed, not agent-verified". A verified source card establishes source provenance, not analysis verification.
