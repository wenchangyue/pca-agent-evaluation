---
{
  "name": "gwas_locus_gene",
  "description": "Use when ranking candidate genes at a prostate cancer GWAS locus or checking a gene's genetic-association evidence.",
  "kind": "task",
  "keywords": [
    "GWAS",
    "locus",
    "causal_gene",
    "risk_variant",
    "SNP",
    "Open_Targets",
    "fine-mapping"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Rank genes in a prostate cancer risk locus by published genetic-association evidence.

## When not to use

Not for somatic driver frequency (use `alteration_frequency`) or germline carrier analysis of patient data.

## Data and release choice

Use published GWAS summaries through `pca_lookup`; no patient-level data is downloaded, so no dataset admission applies. Record retrieval dates.

## Default choices when unspecified


Apply relevant rules before analysis; defaults do not grant admission.

- Recurrence after prostatectomy: BCR, GDC Biotab (UA-0002). Report both `bcr_event_source` values: `patient_and_follow_up` (unchanged default) and `patient_table_only`.
- Disease-free survival: cBioPortal DFS in the named release. Without a named release, prefer Firehose Legacy DFS for completeness (494/500 versus PanCan 334/494); state diagnosis versus initial-treatment time origins. Progression/PFS: PanCan PFS. Never present OS as recurrence.
- Unspecified endpoint ("prognosis", "outcome", "survival" with no type): the tool runs every admitted endpoint of the chosen release (PanCan: OS, PFS, DFS; Firehose: OS, DFS) as equally weighted co-primary analyses; `endpoint_scope="as_specified"` turns it off. Report all in the first paragraph with n and events; do not pick the endpoint with the best p.
- Named cohort that is not agent-executable: answer for that cohort with labelled host computation; an admitted TCGA analysis is a supplement, never a replacement.
- Follow the named release; otherwise choose by endpoint completeness and state why. Never pool releases.
- Unqualified deletion/loss or amplification/gain: set `definition_scope="unqualified"`; report {-1,-2}/{-2} or {+1,+2}/{+2} as equally prominent co-primary definitions in the first paragraph, neither alone. Stated states: use `definition_scope="as_specified"` with those states; retain sensitivity.
- Unspecified alteration: set `definition_scope="unqualified"`; the tool reports mutation-only and mutation (non-silent) OR CNA {−2,+2} as co-primary. Report both. If a definition yields zero carriers, report it and widen as a labelled sensitivity; never stop there. `gene_frequency` is exempt from automatic widening: zero is a valid frequency.
- Mutation: `non_silent`; report classes. The implemented rule excludes Silent, Intron, 3'UTR, 5'UTR, 3'Flank, 5'Flank, IGR and RNA (`analysis/public_fetch.py`).
- Screens over more than one gene: use `multi_gene_screen`, prespecify the gene list, report the number of tests and Benjamini–Hochberg FDR, and treat hits as hypotheses.
- Before calling a cohort independent validation, call `pca_check_independence`. `NOT_INDEPENDENT` is not validation; unknown IDs or absent edges do not prove independence.
- Race: use GDC Biotab (UA-0003) and say "recorded race", not ancestry.

## Steps

1. `pca_lookup(source="gwas_catalog", genes=[every candidate])` (at most 40 per call): find the locus lead variant (smallest p for prostate carcinoma); note study accessions.
2. `pca_lookup(source="open_targets_l2g", query="<lead rsID>")`: locus-to-gene (L2G) scores of the prostate credible sets containing that variant. This is the primary, locus-specific ranking: how often each gene is top and its median L2G.
3. Only as secondary context, `pca_lookup(source="open_targets", genes=[...])`: disease-wide scores mix evidence from other loci and rare variants; never let them override step 2.
4. `pca_lookup(source="pubmed", query="GENE prostate cancer")` for functional evidence (eQTL, perturbation).
5. Answer with the top gene and runner-up, each with L2G, variants and links. If no prostate credible set contains the variant, say the locus is unresolved.

## Definitions the answer must state

Lead variant, credible sets used, score types (locus L2G versus disease-wide), study accessions and retrieval date.

## Pitfalls

Nearest gene is not causal gene. Scores rank evidence; correlated variants (LD) and ancestry limit resolution. The effector may be a non-coding gene absent from the candidate list: say so rather than forcing a listed gene.

## Must not claim

A high score is not a causal mechanism, therapeutic target or clinical risk estimate.

## Labelling

Label lookups "retrieved published records", not agent-verified analyses.
