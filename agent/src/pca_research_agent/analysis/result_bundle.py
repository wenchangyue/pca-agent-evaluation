"""Fail-closed verification of an approved Analysis terminal bundle."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.result_profiles import (
    AnalysisResultProfileError,
    AnalysisResultProfileRegistry,
)
from pca_research_agent.analysis.review import _validate_review_payload
from pca_research_agent.analysis.spop_erg import AnalysisWorkflowError
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

_TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ANALYSIS_PATTERN = re.compile(r"^analysis_[0-9a-f]{16}$")
_SOURCE_ARTIFACT_TYPES = (
    "analysis_stage_manifest",
    "analysis_stage_artifact_index",
    "analysis_scientific_review",
    "analysis_final_manifest",
    "analysis_final_artifact_index",
    "analysis_report",
    "analysis_report_manifest",
)


class AnalysisResultBundleError(RuntimeError):
    """Raised when a source Analysis bundle cannot be trusted."""


def load_verified_analysis_result_bundle(
    *,
    runs_root: Path,
    task_id: str,
    analysis_id: str,
) -> dict[str, Any]:
    """Load and verify one approved, reported, registered analysis result."""

    root = runs_root.expanduser().resolve()
    if not _TASK_PATTERN.fullmatch(task_id) or ".." in task_id:
        raise AnalysisResultBundleError("Invalid analysis-result task identity")
    if not _ANALYSIS_PATTERN.fullmatch(analysis_id):
        raise AnalysisResultBundleError("Invalid source analysis identity")
    bundle = (root / task_id / "analyses" / analysis_id).resolve()
    if not bundle.is_relative_to(root) or not bundle.is_dir():
        raise AnalysisResultBundleError("Source analysis bundle is missing")

    stage_path = bundle / "stage_manifest.json"
    stage_index_path = bundle / "artifact_index.json"
    final_path = bundle / "final_manifest.json"
    final_index_path = bundle / "final_artifact_index.json"
    report_path = bundle / "report.md"
    report_manifest_path = bundle / "report_manifest.json"
    stage = _load_json(stage_path, "analysis_stage_manifest.schema.json")
    stage_index = _load_json(stage_index_path)
    final = _load_json(final_path, "analysis_final_manifest.schema.json")
    final_index = _load_json(final_index_path)
    report_manifest = _load_json(
        report_manifest_path,
        "analysis_report_manifest.schema.json",
    )
    _require_identity(stage, task_id=task_id, analysis_id=analysis_id)
    _require_identity(stage_index, task_id=task_id, analysis_id=analysis_id)
    _require_identity(final, task_id=task_id, analysis_id=analysis_id)
    _require_identity(final_index, task_id=task_id, analysis_id=analysis_id)
    _require_identity(report_manifest, task_id=task_id, analysis_id=analysis_id)
    _require_exact_keys(
        stage_index,
        {"schema_version", "task_id", "analysis_id", "created_at_utc", "files"},
        label="stage artifact index",
    )
    _require_exact_keys(
        final_index,
        {
            "schema_version",
            "task_id",
            "analysis_id",
            "created_at_utc",
            "stage_manifest_sha256",
            "files",
        },
        label="final artifact index",
    )
    if stage_index["schema_version"] != "1.0.0" or final_index["schema_version"] != "1.0.0":
        raise AnalysisResultBundleError("Analysis artifact index schema is unsupported")
    if final["status"] != "APPROVED" or not final["can_proceed_to_report"]:
        raise AnalysisResultBundleError("Only an approved analysis may be admitted")
    if report_manifest["status"] != "COMPLETE":
        raise AnalysisResultBundleError("Analysis report is not complete")

    stage_reference = _reference(
        stage_path,
        root=root,
        artifact_type="analysis_stage_manifest",
        media_type="application/json",
    )
    stage_index_reference = _reference(
        stage_index_path,
        root=root,
        artifact_type="analysis_stage_artifact_index",
        media_type="application/json",
    )
    final_reference = _reference(
        final_path,
        root=root,
        artifact_type="analysis_final_manifest",
        media_type="application/json",
    )
    final_index_reference = _reference(
        final_index_path,
        root=root,
        artifact_type="analysis_final_artifact_index",
        media_type="application/json",
    )
    report_reference = _reference(
        report_path,
        root=root,
        artifact_type="analysis_report",
        media_type="text/markdown",
    )
    report_manifest_reference = _reference(
        report_manifest_path,
        root=root,
        artifact_type="analysis_report_manifest",
        media_type="application/json",
    )

    stage_artifacts = _artifact_list(stage, "artifacts")
    indexed_stage_artifacts = _artifact_list(stage_index, "files")
    if indexed_stage_artifacts != [*stage_artifacts, stage_reference]:
        raise AnalysisResultBundleError(
            "Stage artifact index is not an exact stage-plus-manifest binding"
        )
    for raw in stage_artifacts:
        _verify_reference(raw, root=root, bundle=bundle)
    if (
        final["stage_manifest_relative_path"] != stage_reference["relative_path"]
        or final["stage_manifest_sha256"] != stage_reference["sha256"]
        or final_index.get("stage_manifest_sha256") != stage_reference["sha256"]
    ):
        raise AnalysisResultBundleError("Final decision is not bound to the stage")

    review_reference = _artifact_mapping(final, "scientific_review")
    _verify_reference(review_reference, root=root, bundle=bundle)
    if review_reference["artifact_type"] != "analysis_scientific_review":
        raise AnalysisResultBundleError("Scientific review Artifact type is invalid")
    review_path = _resolve_reference(review_reference, root=root, bundle=bundle)
    review = _load_json(review_path)
    _require_identity(review, task_id=task_id, analysis_id=analysis_id)
    try:
        normalized_review = _validate_review_payload(
            review,
            task_id=task_id,
            analysis_id=analysis_id,
            stage_sha256=stage_reference["sha256"],
        )
    except AnalysisWorkflowError as error:
        raise AnalysisResultBundleError(
            "Analysis scientific review failed semantic validation"
        ) from error
    if normalized_review != review or review.get("recommendation") != "APPROVE":
        raise AnalysisResultBundleError("Scientific review did not approve the analysis")
    if _artifact_list(final_index, "files") != [review_reference, final_reference]:
        raise AnalysisResultBundleError("Final artifact index is incomplete or reordered")

    if (
        report_manifest["source_stage_manifest_sha256"]
        != stage_reference["sha256"]
        or report_manifest["source_final_manifest_sha256"]
        != final_reference["sha256"]
        or report_manifest["source_scientific_review_sha256"]
        != review_reference["sha256"]
        or report_manifest["report"] != {
            key: report_reference[key]
            for key in ("relative_path", "sha256", "byte_size", "media_type")
        }
        or report_manifest["can_enter_claim_ledger"]
    ):
        raise AnalysisResultBundleError("Report manifest source binding is invalid")

    workflow_references = [
        item
        for item in stage_artifacts
        if item["artifact_type"] == "analysis_workflow_contract"
    ]
    if len(workflow_references) != 1:
        raise AnalysisResultBundleError("Analysis lacks one workflow contract")
    workflow_path = _resolve_reference(
        workflow_references[0],
        root=root,
        bundle=bundle,
    )
    workflow_contract = _load_json(workflow_path)
    try:
        normalized_result = AnalysisResultProfileRegistry().normalize(
            stage=stage,
            final=final,
            workflow_contract=workflow_contract,
        )
    except AnalysisResultProfileError as error:
        raise AnalysisResultBundleError(str(error)) from error
    source_artifacts = [
        stage_reference,
        stage_index_reference,
        dict(review_reference),
        final_reference,
        final_index_reference,
        report_reference,
        report_manifest_reference,
    ]
    if tuple(item["artifact_type"] for item in source_artifacts) != (
        _SOURCE_ARTIFACT_TYPES
    ):
        raise AnalysisResultBundleError("Analysis source Artifact order is invalid")
    return {
        "stage": stage,
        "stage_index": stage_index,
        "scientific_review": review,
        "final": final,
        "final_index": final_index,
        "report_manifest": report_manifest,
        "workflow_contract": workflow_contract,
        "normalized_result": normalized_result,
        "source_artifacts": source_artifacts,
    }


def verify_source_artifact_references(
    references: Sequence[Mapping[str, Any]],
    *,
    runs_root: Path,
    task_id: str,
    analysis_id: str,
) -> None:
    """Recompute and compare the seven terminal source references."""

    verified = load_verified_analysis_result_bundle(
        runs_root=runs_root,
        task_id=task_id,
        analysis_id=analysis_id,
    )
    if list(references) != verified["source_artifacts"]:
        raise AnalysisResultBundleError(
            "Analysis-result source references differ from the verified bundle"
        )


def _load_json(path: Path, schema_name: str | None = None) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisResultBundleError(f"Cannot read Analysis JSON: {path}") from error
    if not isinstance(payload, dict):
        raise AnalysisResultBundleError(f"Analysis JSON is not an object: {path}")
    if schema_name is not None:
        _validate_schema(payload, schema_name)
    return payload


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (project_root / "schemas" / schema_name).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise AnalysisResultBundleError(
            f"Analysis source failed {schema_name}"
        ) from error


def _require_identity(
    payload: Mapping[str, Any],
    *,
    task_id: str,
    analysis_id: str,
) -> None:
    if payload.get("task_id") != task_id or payload.get("analysis_id") != analysis_id:
        raise AnalysisResultBundleError("Analysis source identity differs from its path")


def _require_exact_keys(
    payload: Mapping[str, Any],
    expected: set[str],
    *,
    label: str,
) -> None:
    if set(payload) != expected:
        raise AnalysisResultBundleError(f"Analysis {label} fields are invalid")


def _artifact_list(payload: Mapping[str, Any], field: str) -> list[dict[str, Any]]:
    value = payload.get(field)
    if not isinstance(value, list) or not value:
        raise AnalysisResultBundleError(f"Analysis {field} must be a non-empty list")
    if not all(isinstance(item, dict) for item in value):
        raise AnalysisResultBundleError(f"Analysis {field} contains a non-object")
    return [dict(item) for item in value]


def _artifact_mapping(payload: Mapping[str, Any], field: str) -> dict[str, Any]:
    value = payload.get(field)
    if not isinstance(value, dict):
        raise AnalysisResultBundleError(f"Analysis {field} must be an Artifact")
    return dict(value)


def _reference(
    path: Path,
    *,
    root: Path,
    artifact_type: str,
    media_type: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise AnalysisResultBundleError(f"Analysis source Artifact is missing: {path}")
    content = path.read_bytes()
    if not content:
        raise AnalysisResultBundleError(f"Analysis source Artifact is empty: {path}")
    return {
        "artifact_type": artifact_type,
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": media_type,
    }


def _resolve_reference(
    reference: Mapping[str, Any],
    *,
    root: Path,
    bundle: Path,
) -> Path:
    relative_path = reference.get("relative_path")
    if not isinstance(relative_path, str) or not relative_path:
        raise AnalysisResultBundleError("Analysis Artifact path is invalid")
    candidate = Path(relative_path)
    if candidate.is_absolute():
        raise AnalysisResultBundleError("Analysis Artifact path must be relative")
    path = (root / candidate).resolve()
    if not path.is_relative_to(bundle):
        raise AnalysisResultBundleError("Analysis Artifact escapes its source bundle")
    return path


def _verify_reference(
    reference: Mapping[str, Any],
    *,
    root: Path,
    bundle: Path,
) -> None:
    required = {"artifact_type", "relative_path", "sha256", "byte_size", "media_type"}
    if set(reference) != required:
        raise AnalysisResultBundleError("Analysis Artifact reference structure is invalid")
    path = _resolve_reference(reference, root=root, bundle=bundle)
    if not path.is_file():
        raise AnalysisResultBundleError("Analysis Artifact is missing")
    content = path.read_bytes()
    if (
        len(content) != reference["byte_size"]
        or hashlib.sha256(content).hexdigest() != reference["sha256"]
    ):
        raise AnalysisResultBundleError("Analysis Artifact integrity failed")
