# Prostate research task: lean analysis workflow

**Start here, before planning:** call `pca_skills(query=<the full question>)`. It returns the
dataset card and analysis rules for this question (event times, denominators, linkage). Then call
`pca_find_data(dataset=<accession>)` for any named dataset. The catalog is only what the agent can execute; if the
question needs other data (a paper's supplement: `pca_lookup(source="supplementary_files", query=<DOI>)`),
follow `data_not_available`; never substitute a catalog dataset.

`pca_workflow_guide` returns this text. Automated checks are not expert scientific review.

Researcher-directed unadmitted public data (D-279): only when the researcher's question
needs public, de-identified data that no admitted dataset covers. Agent tools never
download or analyse such data; you do, and the delivery is labelled "not admitted
analysis, researcher-directed" (still `ASSOCIATION_ONLY`). It never enters the catalog.
a. First call `pca_skills(name="analysis_integrity")` and follow its checks (linkage, measurement,
   population, unit, alternatives, claims).
b. Before using each dataset, record in results.json `data_sources` its identity
   (accession, version), retrieval date, licence/terms, disease stage/treatment/sample
   type and statistical unit. If no dataset fits the question, report the gap; never substitute.
c. One entrypoint downloads every input from its public source.
d. Before delivery call `pca_check_deliverable(directory)`, fix findings, run its clean replay; deliver what replays.

0. Before independent validation, call `pca_check_independence(datasets=[...])`. Overlap
   excludes independence; unknown IDs or missing edges cannot prove it. For
   published evidence (literature, GWAS loci, Open Targets, trials, ClinVar, ChEMBL) call
   `pca_lookup`; records are leads to verify.
1. Call `pca_find_data(dataset=..., endpoint=..., field=..., gene=..., method=...)` for the
   endpoint or field the question needs. With no filters it lists short summaries of
   admitted datasets; narrow it for full fields. Read each dataset's
   methods, endpoint definitions, time origins, exposure sources, linkage and
   `example_parameters`. A filter miss returns available alternatives. Read
   null definitions or time origins as unknown in the pinned evidence; resolve
   them and replace example placeholders before approval. Read
   `not_available`: if fusion calls, expression, composite recurrence or another
   requirement is unavailable, explain the gap instead of substituting a different
   endpoint, molecular measurement or cohort.
2. Show the researcher the question, selected dataset, method, parameter choices,
   exclusions and limitations. Ask for explicit approval of that bounded analysis.
   Obtain `researcher_approval = {"researcher_id": "their supplied identity",
   "statement": "their approval statement"}`. Never invent identity, approval or
   declarations. Approval does not replace dataset admission. It also covers default
   sensitivity runs; `parameters.sensitivity=false` disables them.
3. Call `pca_run_analysis(question, dataset_id, method, parameters,
   researcher_approval)`. The question must name the cohort using an exact phrase
   from the researcher's request. Use the selected method's `example_parameters`
   as a starting point, keeping endpoint, time/event columns, time origin and
   exposure consistent with the catalog. Declare groups and reference categories
   before seeing data; do not select cutpoints from results. For linked exposures,
   retain the catalog's supported source and linkage. Missing
   approval refuses before network access. On refusal read `stage`, `error` and
   actionable `hint`; correct the specific issue without broadening scope.
4. Read `runs/<task_id>/REPORT.html` (under `PCA_RUNS_ROOT` when configured).
   Inspect estimates, confidence intervals, p values, patient and event counts,
   per-group counts, cohort flow, warnings and source/version. With the returned
   task, plan and work-node IDs, `summarize_recipe_result` reads the result and
   `render_recipe_report` renders it. Inspect an existing report before retrying.

The catalog lists all admitted datasets with separate endpoint and group-field
assessments; a field admitted in one dataset is not admitted in another. Evidence is bundled;
`PCA_UPSTREAM_ASSESSMENTS` names other hash-matching pins. Untrusted pins never
route to analysis; public data must never be relabeled as local.

`PCA_MCP_TOOLSET=core` exposes the lean tools above; `governed` and `full` keep the
step-by-step native workflow: intake, plan, focused proposal, scientific review and
researcher decision before fetching, preparing and executing inputs. Copy the exact `*_contract` objects returned by earlier
steps, preserving field names verbatim. Local tables need rights/ethics confirmation.

Deliver the report with omissions and limitations. Claim level is
`ASSOCIATION_ONLY`: associations do not establish mechanism, causality or clinical
recommendations. A report or automated PASS does not establish expert approval or completion of omitted research questions.

When a question names a release (e.g. “PanCancer Atlas”), use the matching dataset
and its release aliases; otherwise state which release was used and why (endpoint
completeness, time origin). TCGA releases share patients; never pool them. Biotab
linkage needs the release named in its trusted assessment.

Unqualified deletion/loss or amplification/gain: `parameters.definition_scope="unqualified"`; unnamed survival endpoint: automatic endpoint co-primaries. Report every co-primary in the first paragraph.
