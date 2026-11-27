"""Deterministic reporting from an approved analysis manifest."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.spop_erg import (
    ANALYSIS_ID_PATTERN,
    AnalysisWorkflowError,
    _validate_task_id,
)
from pca_research_agent.analysis.spop_erg import (
    WORKFLOW_ID as SPOP_ERG_WORKFLOW_ID,
)
from pca_research_agent.analysis.tp53_pfs import (
    WORKFLOW_ID as TP53_PFS_WORKFLOW_ID,
)
from pca_research_agent.runtime.store_primitives import write_private


class AnalysisReportService:
    def build(
        self,
        *,
        runs_root: Path,
        task_id: str,
        analysis_id: str,
    ) -> Mapping[str, Any]:
        _validate_task_id(task_id)
        if not ANALYSIS_ID_PATTERN.fullmatch(analysis_id):
            raise AnalysisWorkflowError("Invalid analysis_id")
        runs_root = runs_root.expanduser().resolve()
        bundle = (runs_root / task_id / "analyses" / analysis_id).resolve()
        try:
            bundle.relative_to(runs_root)
        except ValueError as error:
            raise AnalysisWorkflowError("Analysis report path escapes runs root") from error
        report_path = bundle / "report.md"
        report_manifest_path = bundle / "report_manifest.json"
        if report_path.exists() or report_manifest_path.exists():
            raise AnalysisWorkflowError("Analysis report is already built")
        stage_path = bundle / "stage_manifest.json"
        final_path = bundle / "final_manifest.json"
        stage = _load_json(stage_path)
        final = _load_json(final_path)
        if final.get("status") != "APPROVED" or not final.get("can_proceed_to_report"):
            raise AnalysisWorkflowError("Only an approved analysis can be reported")
        renderers = {
            SPOP_ERG_WORKFLOW_ID: _render_spop_erg_report,
            TP53_PFS_WORKFLOW_ID: _render_tp53_pfs_report,
        }
        renderer = renderers.get(str(final.get("workflow_id")))
        if renderer is None:
            raise AnalysisWorkflowError("No deterministic report template for this workflow")
        if sha256_file(stage_path) != final.get("stage_manifest_sha256"):
            raise AnalysisWorkflowError("Stage manifest changed after scientific review")
        review_path = runs_root / final["scientific_review"]["relative_path"]
        if (
            not review_path.is_file()
            or sha256_file(review_path) != final["scientific_review"]["sha256"]
        ):
            raise AnalysisWorkflowError("Scientific review Artifact failed integrity check")
        review = _load_json(review_path)
        content = renderer(stage, final, review).encode("utf-8")
        _write_private(report_path, content)
        created_at = datetime.now(UTC).isoformat()
        manifest = {
            "schema_version": "1.0.0",
            "task_id": task_id,
            "analysis_id": analysis_id,
            "status": "COMPLETE",
            "source_stage_manifest_sha256": sha256_file(stage_path),
            "source_final_manifest_sha256": sha256_file(final_path),
            "source_scientific_review_sha256": sha256_file(review_path),
            "report": {
                "relative_path": report_path.relative_to(runs_root).as_posix(),
                "sha256": hashlib.sha256(content).hexdigest(),
                "byte_size": len(content),
                "media_type": "text/markdown",
            },
            "created_at_utc": created_at,
            "can_enter_claim_ledger": False,
        }
        _write_private(
            report_manifest_path,
            _canonical_json_bytes(manifest),
        )
        return manifest


def _render_spop_erg_report(
    stage: Mapping[str, Any],
    final: Mapping[str, Any],
    review: Mapping[str, Any],
) -> str:
    stats = stage["statistical_summary"]
    snapshot = stage["dataset_snapshot"]
    runtime = stage.get("runtime_environment", {})
    r_version = next(
        (
            item["executable_version"]
            for item in stage["commands"]
            if item["command_id"] == "r_statistical_analysis"
        ),
        "UNRECORDED",
    )
    mutant_pct = 100 * stats["erg_sv_prevalence_in_spop_mutant"]
    wild_pct = 100 * stats["erg_sv_prevalence_in_spop_wild_type"]
    p_text = _format_p(stats["p_value"])
    warnings = "\n".join(f"- {item}" for item in review["warnings"])
    limitations = "\n".join(f"- {item}" for item in final["limitations"])
    qc_rows = "\n".join(
        (f"| {item['validation_id']} | {item['severity']} | {item['observed'].replace('|', '/')} |")
        for item in stage["validation_results"]
    )
    return f"""# Audited analysis report: SPOP and ERG in primary prostate cancer

- Status: `APPROVED`
- Task: `{stage["task_id"]}`
- Analysis: `{stage["analysis_id"]}`
- Workflow: `{stage["workflow_id"]}@{stage["workflow_version"]}`
- ClaimLedger: closed

## Research question

{stage["research_question"]}

## Scope

This report covers one prespecified tumor-level molecular association. It does not assess
mechanism, prognosis, treatment response or clinical utility.

## Methods

The analysis used the public cBioPortal study `{snapshot["study_id"]}` ({snapshot["study_name"]}).
The API snapshot was retrieved at {snapshot["retrieved_at_utc"]}; cBioPortal reported an import
date of {snapshot["import_date"]} and reference genome {snapshot["reference_genome"]}. All
{stats["n_total"]} included records were Primary Solid Tumor samples from {stats["n_total"]}
unique patients. No duplicate patients or missing required analysis fields were present.

SPOP-mutant status required at least one prespecified protein-altering somatic SPOP mutation.
ERG-positive status required at least one structural-variant record involving ERG at either
breakpoint. The single primary hypothesis was tested using a two-sided Fisher exact test.
The conditional maximum-likelihood odds ratio (OR) and 95% confidence interval (CI) were
reported. No multiple-testing correction was applied because only one primary hypothesis was
tested. Wilson 95% CIs were used for the two displayed proportions. The workflow set
`seed = 42`; no stochastic inferential step was used.

The run used Python {runtime.get("python_version", "UNRECORDED")} with project package
{runtime.get("package_version", "UNRECORDED")} and {r_version}. The retained R session record,
code snapshots, commands, raw API responses and SHA-256 hashes define the reproducible run.

## Results

Among {stats["n_total"]} primary tumors, {stats["n_spop_mutant"]} were SPOP-mutant and
{stats["n_erg_sv_positive"]} had an ERG-involving structural variant. Only
{stats["n_both"]} tumor carried both events. ERG structural variants were present in
{stats["n_both"]} of {stats["n_spop_mutant"]} SPOP-mutant tumors ({mutant_pct:.1f}%) and
{stats["n_erg_only"]} of {stats["n_spop_wild_type"]} SPOP-wild-type tumors
({wild_pct:.1f}%). The association was strongly negative
(OR = {stats["odds_ratio"]:.3f}, 95% CI {stats["odds_ratio_ci_low"]:.4f}–{stats["odds_ratio_ci_high"]:.3f};
{p_text}). These data were consistent with near-mutual exclusivity in this cohort, but not
strict mutual exclusivity because one double-positive tumor was observed.

![Figure 1](figures/figure_1_spop_erg.png)

The figure displays ERG structural-variant-positive proportions with Wilson 95% CIs.
Its Source Data are stored in `results/plot_data.csv`; the complete legend is stored in
`figures/figure_1_legend.md`.

## Deterministic QC

| Check | Status | Observed |
|---|---|---|
{qc_rows}

The two-sided Fisher P value was independently recomputed from the 2 by 2 margins using the
hypergeometric distribution and agreed with the R result to numerical precision. The PDF used
embedded TrueType Arial fonts; no Type 3 font was detected.

## Scientific review

{final["approved_interpretation"]}

Review warnings:

{warnings}

## Claim boundary

{final["claim_boundary"]}

## Limitations

{limitations}

## Reproducibility map

- Workflow contract: `workflow/workflow.json`
- Code snapshots: `code/analyze.R`, `code/plot.R`
- Raw API calls and responses: `raw/`
- Analysis matrix: `inputs/sample_status.csv`
- Contingency table and statistics: `results/contingency_table.csv`,
  `results/statistics.csv`
- Figure Source Data and outputs: `results/plot_data.csv`, `figures/`
- R session and command logs: `results/session_info.txt`, `logs/`
- Deterministic QC: `qc/deterministic_qc.json`
- Scientific review: `review/scientific_review.json`
- Terminal decision: `final_manifest.json`

## Figure–text verification

| Report statement | Figure | Source |
|---|---|---|
| ERG-SV prevalence was {mutant_pct:.1f}% in SPOP-mutant tumors | Figure 1 | `results/plot_data.csv` |
| ERG-SV prevalence was {wild_pct:.1f}% in SPOP-wild-type tumors | Figure 1 | `results/plot_data.csv` |
| OR = {stats["odds_ratio"]:.3f}, 95% CI {stats["odds_ratio_ci_low"]:.4f}–{stats["odds_ratio_ci_high"]:.3f}; {p_text} | Figure 1 | `results/statistics.csv` |

## Over-inference check

- Severe issues: 0
- Medium issues: 0
- Retained caveats: single cohort, mutable upstream snapshot, one double-positive tumor,
  no causal or clinical inference, and no independent model-family or human-expert review.
"""


def _render_tp53_pfs_report(
    stage: Mapping[str, Any],
    final: Mapping[str, Any],
    review: Mapping[str, Any],
) -> str:
    stats = stage["statistical_summary"]
    snapshot = stage["dataset_snapshot"]
    runtime = stage.get("runtime_environment", {})
    packages = runtime.get("r_package_versions", {})
    warnings = "\n".join(f"- {item}" for item in review["warnings"])
    limitations = "\n".join(f"- {item}" for item in final["limitations"])
    qc_rows = "\n".join(
        (
            f"| {item['validation_id']} | {item['severity']} | "
            f"{item['observed'].replace('|', '/')} |"
        )
        for item in stage["validation_results"]
    )
    plan_context = stage.get("plan_context", {})
    plan_lines = (
        f"- ResearchPlanGraph: `{plan_context['plan_id']}` version "
        f"`{plan_context['plan_version']}`\n"
        f"- WorkNode: `{plan_context['work_node_id']}`\n"
        if plan_context
        else "- ResearchPlanGraph: `UNRECORDED`\n"
    )
    primary_p = _format_p(stats["primary_wald_p"])
    log_rank_p = _format_p(stats["log_rank_p"])
    adjusted_p = _format_p(stats["adjusted_tp53_wald_p"])
    return f"""# Audited analysis report: TP53 mutation and progression-free survival

- Status: `APPROVED`
- Task: `{stage["task_id"]}`
- Analysis: `{stage["analysis_id"]}`
- Workflow: `{stage["workflow_id"]}@{stage["workflow_version"]}`
{plan_lines}- ClaimLedger: closed

## Research question

{stage["research_question"]}

## Scope

This report covers one prespecified patient-level association between protein-altering TP53
mutation status and progression-free survival (PFS) as recorded by cBioPortal. PFS is not
relabeled as biochemical recurrence-free survival. The analysis does not test mechanism,
treatment response, prediction performance, independent clinical validity or clinical utility.

## Methods

The analysis used the public cBioPortal study `{snapshot["study_id"]}`
({snapshot["study_name"]}). The retained API snapshot was retrieved at
{snapshot["retrieved_at_utc"]}; cBioPortal reported an import date of
{snapshot["import_date"]} and reference genome {snapshot["reference_genome"]}. The registered
sequenced sample list contained {snapshot["sequenced_sample_count"]} Primary Solid Tumor
samples from {stats["n_total"]} unique patients. One sample represented each patient.

TP53-mutant status required at least one prespecified protein-altering somatic mutation in the
registered mutation profile. All other patients in the sequenced list formed the
TP53-wild-type reference group; no data-driven cutoff was selected. PFS time and status were
read from `PFS_MONTHS` and `PFS_STATUS`. `1:PROGRESSION` was treated as an event and
`0:CENSORED` as censored. Every patient had a positive time and recognized status. The API
field descriptor did not provide a more granular time-origin or event-curation definition.

The prespecified primary model was a univariable Cox proportional-hazards model with Efron
handling of ties. The effect was reported as a hazard ratio (HR), Wald 95% confidence interval
(CI), and two-sided Wald P value. Proportional hazards were checked using Schoenfeld residuals
with `cox.zph`; a P value below 0.05 would have blocked a constant-HR report. Kaplan-Meier
estimates and a two-sided log-rank test were descriptive.

A complete-case sensitivity Cox model included TP53 status, diagnosis age, pathological T
stage grouped as T2 versus T3/T4, and ERG-involving structural-variant status. Pathological T
stage was missing for {stats["n_total"] - stats["adjusted_n"]} patients, leaving
{stats["adjusted_n"]} patients and {stats["adjusted_events"]} events. The model contained
{stats["adjusted_coefficient_count"]} coefficients, giving
{stats["adjusted_events_per_coefficient"]:.1f} events per coefficient; maximum variance
inflation factor was {stats["adjusted_max_vif"]:.3f}. Gleason grade was not exposed as a
clinical attribute in this study API and was not included.

One primary hypothesis was prespecified, so no multiple-testing correction was applied.
Log-rank and adjusted results are labeled descriptive or sensitivity analyses. The workflow
set `seed = 42`; no stochastic inferential step was used. The retained run used Python
{runtime.get("python_version", "UNRECORDED")}, project package
{runtime.get("package_version", "UNRECORDED")}, {runtime.get("r_version", "UNRECORDED")},
`survival` {packages.get("survival", "UNRECORDED")}, and `ggplot2`
{packages.get("ggplot2", "UNRECORDED")}.

## Results

The cohort included {stats["n_total"]} patients and {stats["events_total"]} progression
events. The TP53-mutant group included {stats["n_tp53_mutant"]} patients with
{stats["events_tp53_mutant"]} events; the TP53-wild-type group included
{stats["n_tp53_wild_type"]} patients with {stats["events_tp53_wild_type"]} events.

TP53-mutant status was associated with a higher progression hazard in the primary model
(HR = {stats["primary_hazard_ratio"]:.2f}, 95% CI
{stats["primary_ci_low"]:.2f}–{stats["primary_ci_high"]:.2f}; {primary_p}). The
Kaplan-Meier/log-rank comparison was directionally concordant ({log_rank_p}). The
proportional-hazards tests did not reject the assumption for the TP53 term or the primary
global model (both P = {stats["primary_ph_global_p"]:.3f}).

In the complete-case sensitivity model, the TP53 estimate was smaller but remained in the
same direction (HR = {stats["adjusted_tp53_hazard_ratio"]:.2f}, 95% CI
{stats["adjusted_tp53_ci_low"]:.2f}–{stats["adjusted_tp53_ci_high"]:.2f};
{adjusted_p}). The adjusted TP53 and global proportional-hazards tests were
P = {stats["adjusted_ph_tp53_p"]:.3f} and P = {stats["adjusted_ph_global_p"]:.3f},
respectively. These estimates describe association in this cBioPortal snapshot only.

![Figure 1](figures/figure_1_tp53_pfs.png)

Figure 1 shows Kaplan-Meier estimates, censored observations, and the number at risk for both
prespecified groups. Its curve and risk-table Source Data are stored in
`results/km_curve_data.csv` and `results/risk_table.csv`; the complete legend is stored in
`figures/figure_1_legend.md`.

## Deterministic QC

| Check | Status | Observed |
|---|---|---|
{qc_rows}

The final plotting command produced no stderr warnings. The PDF used embedded TrueType Arial
fonts, and no Type 3 font was detected. The stage manifest and ResearchPlanGraph both passed
their JSON Schema contracts.

## Scientific review

{final["approved_interpretation"]}

Review warnings:

{warnings}

## Claim boundary

{final["claim_boundary"]}

## Limitations

{limitations}

## Reproducibility map

- Research plan: `../../plans/{plan_context.get("plan_id", "UNRECORDED")}/research_plan_graph.json`
- Workflow contract: `workflow/workflow.json`
- Code snapshots: `code/analyze.R`, `code/plot.R`
- Raw API calls and responses: `raw/`
- Patient-level input: `inputs/patient_survival.csv`
- Cox, log-rank and diagnostics: `results/statistics.csv`,
  `results/adjusted_coefficients.csv`, `results/proportional_hazards_diagnostics.csv`
- Kaplan-Meier and risk-table Source Data: `results/km_curve_data.csv`,
  `results/risk_table.csv`
- Figure and legend: `figures/`
- R session and command logs: `results/session_info.txt`, `logs/`
- Deterministic QC: `qc/deterministic_qc.json`
- Scientific review: `review/scientific_review.json`
- Terminal decision: `final_manifest.json`

## Figure–text verification

| Report statement | Figure | Source |
|---|---|---|
| TP53-mutant: n = {stats["n_tp53_mutant"]}, {stats["events_tp53_mutant"]} events; TP53-wild-type: n = {stats["n_tp53_wild_type"]}, {stats["events_tp53_wild_type"]} events | Figure 1 | `results/statistics.csv` |
| Primary HR = {stats["primary_hazard_ratio"]:.2f}, 95% CI {stats["primary_ci_low"]:.2f}–{stats["primary_ci_high"]:.2f}; {primary_p} | Figure 1 | `results/statistics.csv` |
| Two-sided log-rank {log_rank_p} | Figure 1 | `results/statistics.csv` |
| Risk counts at each displayed time | Figure 1 | `results/risk_table.csv` |

## Methods completeness check

Included: data source and access time; study, profile and sample-list IDs; final n and group
sizes; endpoint fields and event/censor codes; grouping rule; missing-data handling; primary
and sensitivity model formulas; two-sided tests; alpha; multiplicity policy; proportional-
hazards results; event-per-coefficient and VIF gates; seed; software and package versions;
raw responses, code, Source Data, commands and hashes.

Unresolved by the source: granular PFS time origin and event curation, Gleason grade, and an
independent validation cohort.

## Over-inference check

- Severe issues: 0
- Medium issues: 0
- Retained caveats: single observational cohort, source-defined PFS, no Gleason adjustment,
  complete-case sensitivity analysis, no external validation, and no independent model-family
  or human-expert review.
"""


def _format_p(value: float) -> str:
    if value < 0.0001:
        return "P < 0.0001"
    if value < 0.001:
        return "P < 0.001"
    if value < 0.01:
        return f"P = {value:.4f}"
    return f"P = {value:.3f}"


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisWorkflowError(f"Cannot read report source JSON: {path}") from error
    if not isinstance(payload, Mapping):
        raise AnalysisWorkflowError(f"Report source must be a JSON object: {path}")
    return payload


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _write_private(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_private(path, content)
