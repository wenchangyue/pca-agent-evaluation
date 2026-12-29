"""Registered deterministic normalization profiles for ANALYSIS_RESULT records."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


class AnalysisResultProfileError(RuntimeError):
    """Raised when a source workflow cannot be normalized safely."""


@dataclass(frozen=True, slots=True)
class AnalysisResultProfile:
    workflow_id: str
    workflow_version: str
    profile_id: str
    profile_version: str
    analysis_kind: str
    normalizer: Callable[
        [Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]],
        dict[str, Any],
    ]


class AnalysisResultProfileRegistry:
    """Resolve one exact workflow version to one deterministic profile."""

    def __init__(self) -> None:
        self._profiles = (
            AnalysisResultProfile(
                workflow_id="pca.genomics.spop_erg_mutual_exclusivity",
                workflow_version="0.1.0",
                profile_id="pca.analysis_result.spop_erg_association",
                profile_version="0.1.0",
                analysis_kind="MOLECULAR_ASSOCIATION",
                normalizer=_normalize_spop_erg,
            ),
            AnalysisResultProfile(
                workflow_id="pca.survival.tp53_pfs",
                workflow_version="0.1.0",
                profile_id="pca.analysis_result.tp53_pfs_association",
                profile_version="0.1.0",
                analysis_kind="TIME_TO_EVENT_ASSOCIATION",
                normalizer=_normalize_tp53_pfs,
            ),
        )

    def profile(
        self,
        workflow_id: str,
        workflow_version: str,
    ) -> AnalysisResultProfile:
        matches = [
            item
            for item in self._profiles
            if item.workflow_id == workflow_id
            and item.workflow_version == workflow_version
        ]
        if len(matches) != 1:
            raise AnalysisResultProfileError(
                "No unique ANALYSIS_RESULT normalization profile for "
                f"{workflow_id}@{workflow_version}"
            )
        return matches[0]

    def normalize(
        self,
        *,
        stage: Mapping[str, Any],
        final: Mapping[str, Any],
        workflow_contract: Mapping[str, Any],
    ) -> dict[str, Any]:
        profile = self.profile(
            str(stage.get("workflow_id", "")),
            str(stage.get("workflow_version", "")),
        )
        if (
            final.get("workflow_id") != profile.workflow_id
            or final.get("workflow_version") != profile.workflow_version
            or workflow_contract.get("workflow_id") != profile.workflow_id
            or workflow_contract.get("version") != profile.workflow_version
        ):
            raise AnalysisResultProfileError(
                "Analysis workflow identities differ across the source bundle"
            )
        normalized = profile.normalizer(stage, final, workflow_contract)
        expected_identity = {
            "profile_id": profile.profile_id,
            "profile_version": profile.profile_version,
            "analysis_kind": profile.analysis_kind,
        }
        if normalized.get("normalization_profile") != expected_identity:
            raise AnalysisResultProfileError(
                "Normalizer returned an unexpected profile identity"
            )
        _validate_normalized_result(normalized)
        return normalized


def _normalize_spop_erg(
    stage: Mapping[str, Any],
    final: Mapping[str, Any],
    workflow: Mapping[str, Any],
) -> dict[str, Any]:
    stats = _mapping(stage, "statistical_summary")
    context = _mapping(workflow, "prostate_cancer_context")
    outcome = _mapping(workflow, "outcome_definition")
    return {
        "normalization_profile": {
            "profile_id": "pca.analysis_result.spop_erg_association",
            "profile_version": "0.1.0",
            "analysis_kind": "MOLECULAR_ASSOCIATION",
        },
        "statement": _required_text(final, "approved_interpretation"),
        "scope": _scope(stage, workflow, context),
        "cohort": {
            **_cohort(stage, n_total=_integer(stats, "n_total")),
            "group_counts": [
                {
                    "group_id": "SPOP_MUTANT",
                    "label": "SPOP-mutant",
                    "n": _integer(stats, "n_spop_mutant"),
                    "events": None,
                    "outcome_positive": _integer(stats, "n_both"),
                },
                {
                    "group_id": "SPOP_WILD_TYPE",
                    "label": "SPOP-wild-type",
                    "n": _integer(stats, "n_spop_wild_type"),
                    "events": None,
                    "outcome_positive": _integer(stats, "n_erg_only"),
                },
            ],
            "total_events": None,
            "missing_analysis_units": 0,
        },
        "endpoint_or_outcome": {
            "type": "BINARY_OUTCOME",
            "name": _required_text(outcome, "name"),
            "definition": _required_text(outcome, "rule"),
            "time_field": None,
            "status_field": None,
            "event_definition": None,
            "censor_definition": None,
            "boundary": (
                "ERG positivity is defined by the registered cBioPortal "
                "structural-variant rule and is not a universal clinical assay."
            ),
        },
        "primary_result": {
            "result_id": "PRIMARY_FISHER_ODDS_RATIO",
            "result_role": "PRIMARY",
            "estimand": (
                "Conditional odds ratio for ERG structural-variant positivity "
                "in SPOP-mutant versus SPOP-wild-type primary tumors"
            ),
            "method": _required_text(stats, "test"),
            "effect_measure": "ODDS_RATIO",
            "estimate": _number(stats, "odds_ratio"),
            "confidence_level": 0.95,
            "ci_lower": _number(stats, "odds_ratio_ci_low"),
            "ci_upper": _number(stats, "odds_ratio_ci_high"),
            "p_value": _probability(stats, "p_value"),
            "p_value_method": "Two-sided Fisher exact test",
            "direction": "NEGATIVE_ASSOCIATION",
            "n_total": _integer(stats, "n_total"),
            "event_count": None,
            "multiplicity_policy": _required_text(stats, "multiple_testing"),
        },
        "secondary_results": [],
        "qc_summary": _qc_summary(stage),
        "figures": _artifacts(stage, {"analysis_figure"}),
        "source_data": _artifacts(
            stage,
            {
                "analysis_contingency_table",
                "analysis_statistics",
                "figure_source_data",
            },
        ),
        "method_provenance": _method_provenance(stage),
        "limitations": _string_list(final, "limitations"),
        "claim_boundary": _required_text(final, "claim_boundary"),
    }


def _normalize_tp53_pfs(
    stage: Mapping[str, Any],
    final: Mapping[str, Any],
    workflow: Mapping[str, Any],
) -> dict[str, Any]:
    stats = _mapping(stage, "statistical_summary")
    context = _mapping(workflow, "prostate_cancer_context")
    endpoint = _mapping(workflow, "endpoint_definition")
    return {
        "normalization_profile": {
            "profile_id": "pca.analysis_result.tp53_pfs_association",
            "profile_version": "0.1.0",
            "analysis_kind": "TIME_TO_EVENT_ASSOCIATION",
        },
        "statement": _required_text(final, "approved_interpretation"),
        "scope": _scope(stage, workflow, context),
        "cohort": {
            **_cohort(stage, n_total=_integer(stats, "n_total")),
            "group_counts": [
                {
                    "group_id": "TP53_MUTANT",
                    "label": "TP53-mutant",
                    "n": _integer(stats, "n_tp53_mutant"),
                    "events": _integer(stats, "events_tp53_mutant"),
                    "outcome_positive": None,
                },
                {
                    "group_id": "TP53_WILD_TYPE",
                    "label": "TP53-wild-type",
                    "n": _integer(stats, "n_tp53_wild_type"),
                    "events": _integer(stats, "events_tp53_wild_type"),
                    "outcome_positive": None,
                },
            ],
            "total_events": _integer(stats, "events_total"),
            "missing_analysis_units": 0,
        },
        "endpoint_or_outcome": {
            "type": "TIME_TO_EVENT",
            "name": _required_text(endpoint, "name"),
            "definition": _required_text(stats, "endpoint"),
            "time_field": _required_text(endpoint, "time_field"),
            "status_field": _required_text(endpoint, "status_field"),
            "event_definition": _required_text(endpoint, "event_value"),
            "censor_definition": _required_text(endpoint, "censor_value"),
            "boundary": _required_text(endpoint, "important_boundary"),
        },
        "primary_result": {
            "result_id": "PRIMARY_UNIVARIABLE_COX_HR",
            "result_role": "PRIMARY",
            "estimand": (
                "Progression hazard ratio for TP53-mutant versus "
                "TP53-wild-type primary tumors"
            ),
            "method": _required_text(stats, "primary_model"),
            "effect_measure": "HAZARD_RATIO",
            "estimate": _number(stats, "primary_hazard_ratio"),
            "confidence_level": 0.95,
            "ci_lower": _number(stats, "primary_ci_low"),
            "ci_upper": _number(stats, "primary_ci_high"),
            "p_value": _probability(stats, "primary_wald_p"),
            "p_value_method": "Two-sided Wald test",
            "direction": "HIGHER_HAZARD_IN_TP53_MUTANT",
            "n_total": _integer(stats, "n_total"),
            "event_count": _integer(stats, "events_total"),
            "multiplicity_policy": _required_text(stats, "multiple_testing"),
        },
        "secondary_results": [
            {
                "result_id": "SENSITIVITY_ADJUSTED_COX_HR",
                "result_role": "SENSITIVITY",
                "method": _required_text(stats, "sensitivity_model"),
                "effect_measure": "HAZARD_RATIO",
                "estimate": _number(stats, "adjusted_tp53_hazard_ratio"),
                "confidence_level": 0.95,
                "ci_lower": _number(stats, "adjusted_tp53_ci_low"),
                "ci_upper": _number(stats, "adjusted_tp53_ci_high"),
                "p_value": _probability(stats, "adjusted_tp53_wald_p"),
                "p_value_method": "Two-sided Wald test",
                "n_total": _integer(stats, "adjusted_n"),
                "event_count": _integer(stats, "adjusted_events"),
            },
            {
                "result_id": "DESCRIPTIVE_LOG_RANK",
                "result_role": "DESCRIPTIVE",
                "method": "Two-sided log-rank test",
                "effect_measure": "LOG_RANK_CHI_SQUARE",
                "estimate": _number(stats, "log_rank_chisq"),
                "confidence_level": None,
                "ci_lower": None,
                "ci_upper": None,
                "p_value": _probability(stats, "log_rank_p"),
                "p_value_method": "Two-sided log-rank test",
                "n_total": _integer(stats, "n_total"),
                "event_count": _integer(stats, "events_total"),
            },
        ],
        "qc_summary": _qc_summary(stage),
        "figures": _artifacts(stage, {"analysis_figure"}),
        "source_data": _artifacts(
            stage,
            {
                "analysis_statistics",
                "adjusted_cox_coefficients",
                "cox_ph_diagnostics",
                "kaplan_meier_summary",
                "figure_source_data",
                "figure_at_risk_source_data",
            },
        ),
        "method_provenance": _method_provenance(stage),
        "limitations": _string_list(final, "limitations"),
        "claim_boundary": _required_text(final, "claim_boundary"),
    }


def _scope(
    stage: Mapping[str, Any],
    workflow: Mapping[str, Any],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    modalities = context.get("data_modality")
    if not _is_sequence(modalities) or not modalities:
        raise AnalysisResultProfileError(
            "Workflow prostate-cancer context lacks data modalities"
        )
    return {
        "research_question": _required_text(stage, "research_question"),
        "primary_hypothesis": _required_text(stage, "primary_hypothesis"),
        "disease": _required_text(context, "disease"),
        "disease_stage": _required_text(context, "disease_stage"),
        "specimen": _required_text(context, "specimen"),
        "treatment_context": _required_text(context, "treatment_context"),
        "analysis_unit": _required_text(stage, "analysis_unit"),
        "data_modalities": [str(item) for item in modalities],
        "research_subjects": _copy(workflow.get("research_subjects", [])),
    }


def _cohort(stage: Mapping[str, Any], *, n_total: int) -> dict[str, Any]:
    snapshot = _mapping(stage, "dataset_snapshot")
    return {
        "resource_id": _required_text(stage, "resource_id"),
        "study_id": _required_text(snapshot, "study_id"),
        "study_name": _required_text(snapshot, "study_name"),
        "retrieved_at_utc": _required_text(snapshot, "retrieved_at_utc"),
        "dataset_snapshot": _copy(snapshot),
        "analysis_unit": _required_text(stage, "analysis_unit"),
        "n_total": n_total,
    }


def _qc_summary(stage: Mapping[str, Any]) -> dict[str, Any]:
    checks = stage.get("validation_results")
    if not _is_sequence(checks) or not checks:
        raise AnalysisResultProfileError("Analysis stage lacks deterministic QC")
    normalized: list[dict[str, Any]] = []
    for item in checks:
        if not isinstance(item, Mapping):
            raise AnalysisResultProfileError("Analysis QC item must be an object")
        normalized.append(_copy(item))
    errors = sum(item.get("severity") == "ERROR" for item in normalized)
    warnings = sum(item.get("severity") == "WARNING" for item in normalized)
    if errors:
        raise AnalysisResultProfileError(
            "An approved analysis cannot contain ERROR-level deterministic QC"
        )
    return {
        "status": "PASS_WITH_WARNINGS" if warnings else "PASS",
        "check_count": len(normalized),
        "warning_count": warnings,
        "error_count": errors,
        "checks": normalized,
    }


def _method_provenance(stage: Mapping[str, Any]) -> dict[str, Any]:
    commands = stage.get("commands")
    runtime = stage.get("runtime_environment")
    if not _is_sequence(commands) or len(commands) < 2:
        raise AnalysisResultProfileError("Analysis stage lacks command provenance")
    if not isinstance(runtime, Mapping):
        raise AnalysisResultProfileError("Analysis stage lacks runtime provenance")
    workflow_refs = _artifacts(stage, {"analysis_workflow_contract"})
    code_refs = _artifacts(stage, {"analysis_code_snapshot"})
    if len(workflow_refs) != 1 or not code_refs:
        raise AnalysisResultProfileError(
            "Analysis stage lacks workflow or code provenance"
        )
    return {
        "workflow_contract": workflow_refs[0],
        "analysis_code": code_refs,
        "runtime_environment": _copy(runtime),
        "commands": _copy(commands),
        "seed": stage.get("seed"),
    }


def _artifacts(
    stage: Mapping[str, Any],
    allowed_types: set[str],
) -> list[dict[str, Any]]:
    artifacts = stage.get("artifacts")
    if not _is_sequence(artifacts):
        raise AnalysisResultProfileError("Analysis stage artifacts must be a list")
    result = [
        _copy(item)
        for item in artifacts
        if isinstance(item, Mapping)
        and str(item.get("artifact_type")) in allowed_types
    ]
    if not result:
        raise AnalysisResultProfileError(
            "Analysis stage lacks required Artifact types: "
            + ", ".join(sorted(allowed_types))
        )
    found_types = {str(item["artifact_type"]) for item in result}
    missing_types = allowed_types - found_types
    if missing_types:
        raise AnalysisResultProfileError(
            "Analysis stage lacks required Artifact types: "
            + ", ".join(sorted(missing_types))
        )
    return result


def _mapping(payload: Mapping[str, Any], field: str) -> Mapping[str, Any]:
    value = payload.get(field)
    if not isinstance(value, Mapping):
        raise AnalysisResultProfileError(f"{field} must be an object")
    return value


def _required_text(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise AnalysisResultProfileError(f"{field} must be a non-empty string")
    return value


def _integer(payload: Mapping[str, Any], field: str) -> int:
    value = payload.get(field)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AnalysisResultProfileError(f"{field} must be a non-negative integer")
    return value


def _number(payload: Mapping[str, Any], field: str) -> float:
    value = payload.get(field)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise AnalysisResultProfileError(f"{field} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise AnalysisResultProfileError(f"{field} must be finite")
    return result


def _probability(payload: Mapping[str, Any], field: str) -> float:
    value = _number(payload, field)
    if not 0 <= value <= 1:
        raise AnalysisResultProfileError(f"{field} must be between 0 and 1")
    return value


def _string_list(payload: Mapping[str, Any], field: str) -> list[str]:
    value = payload.get(field)
    if not _is_sequence(value) or not value:
        raise AnalysisResultProfileError(f"{field} must be a non-empty list")
    result = [str(item).strip() for item in value]
    if any(not item for item in result) or len(set(result)) != len(result):
        raise AnalysisResultProfileError(f"{field} contains empty or duplicate values")
    return result


def _validate_normalized_result(result: Mapping[str, Any]) -> None:
    cohort = _mapping(result, "cohort")
    primary = _mapping(result, "primary_result")
    groups = cohort.get("group_counts")
    secondary = result.get("secondary_results")
    n_total = _integer(cohort, "n_total")
    if n_total < 1 or not _is_sequence(groups) or len(groups) != 2:
        raise AnalysisResultProfileError(
            "Normalized cohort must contain two non-empty groups"
        )
    group_n = [_integer(item, "n") for item in groups if isinstance(item, Mapping)]
    if len(group_n) != 2 or sum(group_n) != n_total:
        raise AnalysisResultProfileError(
            "Normalized group sample sizes do not sum to n_total"
        )
    total_events = cohort.get("total_events")
    if total_events is not None:
        if not isinstance(total_events, int) or isinstance(total_events, bool):
            raise AnalysisResultProfileError("total_events must be an integer or null")
        group_events = [
            _integer(item, "events") for item in groups if isinstance(item, Mapping)
        ]
        if (
            len(group_events) != 2
            or sum(group_events) != total_events
            or total_events > n_total
            or any(events > n for events, n in zip(group_events, group_n, strict=True))
        ):
            raise AnalysisResultProfileError(
                "Normalized event counts are inconsistent with the cohort"
            )
    else:
        positives = [
            _integer(item, "outcome_positive")
            for item in groups
            if isinstance(item, Mapping)
        ]
        if len(positives) != 2 or any(
            positive > n for positive, n in zip(positives, group_n, strict=True)
        ):
            raise AnalysisResultProfileError(
                "Normalized binary outcome counts are inconsistent"
            )
    if (
        primary.get("result_role") != "PRIMARY"
        or primary.get("n_total") != n_total
        or primary.get("event_count") != total_events
    ):
        raise AnalysisResultProfileError(
            "Normalized primary result identity or counts are inconsistent"
        )
    _validate_ratio_effect(primary)
    if not _is_sequence(secondary):
        raise AnalysisResultProfileError("secondary_results must be a list")
    for item in secondary:
        if not isinstance(item, Mapping) or item.get("result_role") not in {
            "SENSITIVITY",
            "DESCRIPTIVE",
        }:
            raise AnalysisResultProfileError(
                "Secondary result roles must remain SENSITIVITY or DESCRIPTIVE"
            )
        if item.get("effect_measure") == "HAZARD_RATIO":
            _validate_ratio_effect(item)
        else:
            if _number(item, "estimate") < 0:
                raise AnalysisResultProfileError(
                    "Descriptive test statistic must be non-negative"
                )
        secondary_n = _integer(item, "n_total")
        secondary_events = _integer(item, "event_count")
        if secondary_n > n_total or secondary_events > secondary_n:
            raise AnalysisResultProfileError(
                "Secondary sample or event count exceeds the source cohort"
            )
    if result.get("scope", {}).get("analysis_unit") != cohort.get("analysis_unit"):
        raise AnalysisResultProfileError(
            "Normalized analysis-unit fields are inconsistent"
        )


def _validate_ratio_effect(result: Mapping[str, Any]) -> None:
    estimate = _number(result, "estimate")
    lower = _number(result, "ci_lower")
    upper = _number(result, "ci_upper")
    _probability(result, "p_value")
    if not 0 < lower <= estimate <= upper:
        raise AnalysisResultProfileError(
            "Ratio estimate and confidence interval are inconsistent"
        )


def _copy(value: Any) -> Any:
    return json.loads(json.dumps(value))


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )
