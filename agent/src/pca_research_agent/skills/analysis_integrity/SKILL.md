---
{
  "name": "analysis_integrity",
  "description": "Use for every analysis you code yourself on public or local data: verify linkage, measurements, population, units and claims before and after modelling.",
  "kind": "task",
  "keywords": [
    "analysis",
    "integrity",
    "public",
    "data",
    "cohort",
    "merge",
    "linkage",
    "identifier",
    "measurement",
    "population",
    "missing",
    "reproduce",
    "extension",
    "self-coded"
  ],
  "status": "VERIFIED_SOURCE"
}
---

## When to use

Any analysis the host codes itself (D-279 researcher-directed public data, local tables, published-paper reproductions or extensions). Untrustworthy inputs and populations undermine any downstream statistical method.

## When not to use

Agent-executed recipes (`pca_run_analysis`) already apply admitted definitions; still check the reported denominators.

## Data and release choice

Before choosing or rejecting a source, inspect its actual field inventory and documentation (all clinical/characteristic fields, supplementary tables listed by `pca_lookup(source="supplementary_files")`, linked portals), not the field names you expect. Declare a task infeasible only after listing in results.json `sources_examined` which sources, files and fields were examined and why none carries the required measurement.

## Default choices when unspecified

- Unit of analysis: one row per independent patient unless the question is about samples or lesions; state it.
- Unknown or unavailable values stay missing, never coded as negative, control or censored without evidence.
- Build a minimal end-to-end deliverable first (entrypoint, results.json, report), then extend it.

## Steps

1. Linkage: keep source identifiers through every step. For every join print matched, unmatched and duplicated keys and the join cardinality; show that reordering inputs cannot change matches. Never match by position, first match or by overwriting row names.
2. Measurement identity: for each analysed column state what it measures, its unit, scale and processing history, citing the source documentation; inspect the returned values (range, levels, distribution) before applying thresholds or transformations, and justify each transformation.
3. Population: trace every inclusion, exclusion and missing-value branch from source records to the final table; verify retrieval completeness; reconcile the reported n (and events) with the table the model actually used.
4. Dependence: identify where one person contributes more than one row (multiple samples, regions, timepoints, repeated predictions); aggregate or model the dependence, and compute uncertainty over independent units.
5. Alternatives: name the strongest technical or sampling explanation for the result and run the diagnostic or sensitivity analysis that addresses it, or state precisely why the data cannot. Keep it secondary and on the same independent unit as the primary analysis (one row per patient); never report a sample- or cell-level variant, or an unrequested model, as the main result.
6. Claims: for every conclusion, point to the output that supports it. An inconclusive result is not evidence of no effect; numerical agreement with a paper is not independent replication.
7. Record the outcome of steps 1–6 in results.json `integrity_checks` (keys `record_linkage`, `measurement_identity`, `analysed_population`, `unit_of_analysis`, `alternative_explanation`, `claims_vs_outputs`) with the numbers your code printed (a check that does not apply: say so and why), then call `pca_check_deliverable`.

## Definitions the answer must state

Source identifiers and versions, join keys and match counts, measurement definitions and units, inclusion/exclusion flow with final n, unit of analysis, primary model and its covariates.

## Pitfalls

- A successful download or a matching column label is not proof that the intended measurement was obtained.
- A narrow metadata search is not proof that information is unavailable.
- Caveat sentences do not correct a stronger claim elsewhere in the report.
- Robustness claimed without an executed check.

## Must not claim

Mechanism or causality from association; absence of an effect from an inconclusive estimate; independence or replication without checking shared patients or data.

## Labelling

Self-coded analyses on unadmitted public data are labelled "not admitted analysis, researcher-directed" and `ASSOCIATION_ONLY`.
