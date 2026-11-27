# Tool Registry

本目录保存机器可读的工具说明书。高频、稳定并能明显提高可靠性或速度的工具可以标为 `CORE_INSTALLED`；其余工具按需安装、远程调用或由用户提供。

每个条目必须描述工具用途、适用输入、版本、维护状态、论文和代码来源、许可、安装、调用、smoke test、QC、常见失败和替代工具。详细字段见 `docs/specs/RESOURCE_TOOL_REGISTRY.md`。

Agent 优先复用本机兼容工具；缺失时按条目生成隔离安装计划。

## Selection interface

After validated research intake, the host calls `select_research_tools(tasks, task_inputs=...)`.
`task_inputs` maps each task to its own representation; one global `input_type` is also
supported for single-step queries. Unknown input types require host investigation,
not necessarily another researcher question. They never imply compatible data.

| Task | Input type | Tool |
| --- | --- | --- |
| survival_analysis | patient_time_event_table | r.survival |
| differential_expression | gene_integer_counts_with_sample_design | r.DESeq2 |
| differential_expression | donor_pseudobulk_integer_counts_with_design | r.DESeq2 |
| preranked_pathway_enrichment | named_gene_rank_vector_and_gene_sets | r.fgsea |
| single_cell_analysis | anndata_counts_with_donor_metadata | python.scanpy |
| statistical_visualization | tidy_source_table | r.ggplot2 |
| literature_retrieval | entrez_query | ncbi.eutilities |
| molecular_data_retrieval | verified_study_profile_sample_ids | cbioportal.public_api |
| optional_cox_verification | approved_r_cox_result | python.lifelines |

R/Python runtime dependencies are combined once. This is a tool set, not an executable
pipeline: transformations between count matrices, ranking vectors and figure tables
still require a reviewed plan. No implicit conversion or execution is performed.

`probe_local=True` runs only bounded allowlisted version checks. Python checks apply
to the current interpreter; R checks use PATH Rscript with `--vanilla`. Other environments
are not searched. Network services remain unprobed. A detected version does not prove
imports, dependency compatibility or scientific validity. `NOT_CHECKED` differs from
`NOT_INSTALLED_IN_CURRENT_PYTHON` and `PROBE_FAILED`.

New analysis entries link official documentation, checked dates and refresh intervals.
Legacy entries without a freshness policy return an unknown refresh flag; their old
verification labels do not establish present availability. Acquisition instructions
are plans only: resolve compatible releases and transitive dependencies in an isolated
environment after authorization, retain its lock, then run a scoped fixture. Do not
upgrade the separately approved lifelines verifier or register a Capability from a tool entry.
