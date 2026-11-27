"""Fail-closed scientific review for completed analysis artifacts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.models import AnalysisStageStatus
from pca_research_agent.analysis.spop_erg import (
    ANALYSIS_ID_PATTERN,
    AnalysisWorkflowError,
    _validate_task_id,
)
from pca_research_agent.runtime.store_primitives import write_private

REVIEW_DIMENSIONS = (
    "COHORT_IDENTITY",
    "METHOD_APPLICABILITY",
    "STATISTICAL_VALIDITY",
    "BIOLOGICAL_PLAUSIBILITY",
    "ARTIFACT_INTEGRITY",
    "CLAIM_BOUNDARY",
    "REPRODUCIBILITY",
)
RECOMMENDATIONS = frozenset({"APPROVE", "REQUEST_REVISION", "BLOCK"})
VERDICTS = frozenset({"PASS", "WARNING", "FAIL"})


class AnalysisReviewService:
    def finalize(
        self,
        *,
        runs_root: Path,
        task_id: str,
        analysis_id: str,
        review_payload: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        _validate_task_id(task_id)
        if not ANALYSIS_ID_PATTERN.fullmatch(analysis_id):
            raise AnalysisWorkflowError("Invalid analysis_id")
        runs_root = runs_root.expanduser().resolve()
        bundle = (runs_root / task_id / "analyses" / analysis_id).resolve()
        try:
            bundle.relative_to(runs_root)
        except ValueError as error:
            raise AnalysisWorkflowError("Analysis bundle escapes runs root") from error
        stage_path = bundle / "stage_manifest.json"
        if not stage_path.is_file():
            raise AnalysisWorkflowError("Analysis stage manifest does not exist")
        stage = _load_json_object(stage_path)
        if (
            stage.get("task_id") != task_id
            or stage.get("analysis_id") != analysis_id
            or stage.get("status") != AnalysisStageStatus.SCIENTIFIC_REVIEW_REQUIRED.value
        ):
            raise AnalysisWorkflowError("Analysis stage identity or status is invalid")
        _verify_stage_artifacts(stage, runs_root)
        stage_sha256 = sha256_file(stage_path)
        normalized = _validate_review_payload(
            review_payload,
            task_id=task_id,
            analysis_id=analysis_id,
            stage_sha256=stage_sha256,
        )
        review_content = _canonical_json_bytes(normalized)
        review_path = bundle / "review" / "scientific_review.json"
        final_path = bundle / "final_manifest.json"
        if final_path.exists() and not review_path.is_file():
            raise AnalysisWorkflowError(
                "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE: finalized review Artifact is missing"
            )
        _write_or_verify_identical(
            review_path,
            review_content,
            mismatch_message=(
                "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE"
                if final_path.exists()
                else "PARTIAL_ANALYSIS_REVIEW_BUNDLE"
            ),
        )
        review_reference = {
            "artifact_type": "analysis_scientific_review",
            "relative_path": review_path.relative_to(runs_root).as_posix(),
            "sha256": hashlib.sha256(review_content).hexdigest(),
            "byte_size": len(review_content),
            "media_type": "application/json",
        }
        status = {
            "APPROVE": AnalysisStageStatus.APPROVED.value,
            "REQUEST_REVISION": AnalysisStageStatus.REVISION_REQUIRED.value,
            "BLOCK": AnalysisStageStatus.BLOCKED.value,
        }[normalized["recommendation"]]
        if final_path.exists():
            final = dict(_load_json_object(final_path))
            _verify_existing_final(
                final,
                task_id=task_id,
                analysis_id=analysis_id,
                stage=stage,
                stage_path=stage_path,
                stage_sha256=stage_sha256,
                review_reference=review_reference,
                normalized_review=normalized,
                expected_status=status,
                runs_root=runs_root,
            )
            final_content = _canonical_json_bytes(final)
            if final_path.read_bytes() != final_content:
                raise AnalysisWorkflowError(
                    "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE: final manifest is not canonical"
                )
            final_reference = {
                "artifact_type": "analysis_final_manifest",
                "relative_path": final_path.relative_to(runs_root).as_posix(),
                "sha256": hashlib.sha256(final_content).hexdigest(),
                "byte_size": len(final_content),
                "media_type": "application/json",
            }
            _write_or_verify_final_index(
                bundle=bundle,
                task_id=task_id,
                analysis_id=analysis_id,
                created_at_utc=str(final["finalized_at_utc"]),
                stage_sha256=stage_sha256,
                review_reference=review_reference,
                final_reference=final_reference,
            )
            return final

        finalized_at = datetime.now(UTC).isoformat()
        final = {
            "schema_version": "1.0.0",
            "task_id": task_id,
            "analysis_id": analysis_id,
            "workflow_id": stage["workflow_id"],
            "workflow_version": stage["workflow_version"],
            "status": status,
            "stage_manifest_relative_path": stage_path.relative_to(runs_root).as_posix(),
            "stage_manifest_sha256": stage_sha256,
            "scientific_review": review_reference,
            "approved_interpretation": normalized["approved_interpretation"],
            "claim_boundary": normalized["claim_boundary"],
            "limitations": normalized["limitations"],
            "finalized_at_utc": finalized_at,
            "can_proceed_to_report": status == AnalysisStageStatus.APPROVED.value,
            "can_enter_claim_ledger": False,
        }
        final_content = _canonical_json_bytes(final)
        _write_private(final_path, final_content)
        final_reference = {
            "artifact_type": "analysis_final_manifest",
            "relative_path": final_path.relative_to(runs_root).as_posix(),
            "sha256": hashlib.sha256(final_content).hexdigest(),
            "byte_size": len(final_content),
            "media_type": "application/json",
        }
        _write_or_verify_final_index(
            bundle=bundle,
            task_id=task_id,
            analysis_id=analysis_id,
            created_at_utc=finalized_at,
            stage_sha256=stage_sha256,
            review_reference=review_reference,
            final_reference=final_reference,
        )
        return final


def normalize_analysis_review_payload(
    payload: Mapping[str, Any],
    *,
    task_id: str,
    analysis_id: str,
    stage_sha256: str,
) -> dict[str, Any]:
    """Return the exact canonical review object used by finalization."""

    return _validate_review_payload(
        payload,
        task_id=task_id,
        analysis_id=analysis_id,
        stage_sha256=stage_sha256,
    )


def _verify_existing_final(
    final: Mapping[str, Any],
    *,
    task_id: str,
    analysis_id: str,
    stage: Mapping[str, Any],
    stage_path: Path,
    stage_sha256: str,
    review_reference: Mapping[str, Any],
    normalized_review: Mapping[str, Any],
    expected_status: str,
    runs_root: Path,
) -> None:
    expected = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "workflow_id": stage["workflow_id"],
        "workflow_version": stage["workflow_version"],
        "status": expected_status,
        "stage_manifest_relative_path": stage_path.relative_to(runs_root).as_posix(),
        "stage_manifest_sha256": stage_sha256,
        "scientific_review": dict(review_reference),
        "approved_interpretation": normalized_review["approved_interpretation"],
        "claim_boundary": normalized_review["claim_boundary"],
        "limitations": normalized_review["limitations"],
        "can_proceed_to_report": expected_status == AnalysisStageStatus.APPROVED.value,
        "can_enter_claim_ledger": False,
    }
    if set(final) != {*expected, "finalized_at_utc"} or any(
        final.get(key) != value for key, value in expected.items()
    ):
        raise AnalysisWorkflowError(
            "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE: final review differs from the bound payload"
        )
    finalized_at = final.get("finalized_at_utc")
    if not isinstance(finalized_at, str) or not finalized_at:
        raise AnalysisWorkflowError(
            "EXTERNAL_REVIEW_NOT_ATTRIBUTABLE: finalized_at_utc is invalid"
        )


def _write_or_verify_final_index(
    *,
    bundle: Path,
    task_id: str,
    analysis_id: str,
    created_at_utc: str,
    stage_sha256: str,
    review_reference: Mapping[str, Any],
    final_reference: Mapping[str, Any],
) -> None:
    final_index = {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "created_at_utc": created_at_utc,
        "stage_manifest_sha256": stage_sha256,
        "files": [dict(review_reference), dict(final_reference)],
    }
    _write_or_verify_identical(
        bundle / "final_artifact_index.json",
        _canonical_json_bytes(final_index),
        mismatch_message="EXTERNAL_REVIEW_NOT_ATTRIBUTABLE",
    )


def _validate_review_payload(
    payload: Mapping[str, Any],
    *,
    task_id: str,
    analysis_id: str,
    stage_sha256: str,
) -> dict[str, Any]:
    if payload.get("schema_version") != "1.0.0":
        raise AnalysisWorkflowError("Unsupported analysis review schema")
    for field, expected in (
        ("task_id", task_id),
        ("analysis_id", analysis_id),
        ("stage_manifest_sha256", stage_sha256),
    ):
        if payload.get(field) != expected:
            raise AnalysisWorkflowError(f"Review {field} does not match analysis stage")
    recommendation = payload.get("recommendation")
    if recommendation not in RECOMMENDATIONS:
        raise AnalysisWorkflowError("Invalid analysis review recommendation")
    model = payload.get("model_provenance")
    if not isinstance(model, Mapping):
        raise AnalysisWorkflowError("Review requires model_provenance")
    for field in ("provider", "model", "host", "prompt_version", "role"):
        if not isinstance(model.get(field), str) or not model[field].strip():
            raise AnalysisWorkflowError(f"model_provenance.{field} is required")
    dimensions = payload.get("dimensions")
    if not _is_sequence(dimensions):
        raise AnalysisWorkflowError("Review dimensions must be a list")
    by_name: dict[str, Mapping[str, Any]] = {}
    for item in dimensions:
        if not isinstance(item, Mapping):
            raise AnalysisWorkflowError("Each review dimension must be an object")
        dimension = item.get("dimension")
        if dimension in by_name:
            raise AnalysisWorkflowError(f"Duplicate review dimension: {dimension}")
        if dimension not in REVIEW_DIMENSIONS:
            raise AnalysisWorkflowError(f"Unknown review dimension: {dimension}")
        if item.get("verdict") not in VERDICTS:
            raise AnalysisWorkflowError(f"Invalid verdict for {dimension}")
        if not isinstance(item.get("rationale"), str) or not item["rationale"].strip():
            raise AnalysisWorkflowError(f"Review rationale is required for {dimension}")
        by_name[str(dimension)] = item
    if set(by_name) != set(REVIEW_DIMENSIONS):
        raise AnalysisWorkflowError("Review must cover every required dimension")

    critical_issues = _string_list(payload.get("critical_issues"), "critical_issues")
    warnings = _string_list(payload.get("warnings"), "warnings")
    limitations = _string_list(payload.get("limitations"), "limitations")
    approved_interpretation = _required_string(
        payload,
        "approved_interpretation",
    )
    claim_boundary = _required_string(payload, "claim_boundary")
    summary = _required_string(payload, "summary")
    has_failure = any(item["verdict"] == "FAIL" for item in by_name.values())
    if recommendation == "APPROVE" and (has_failure or critical_issues):
        raise AnalysisWorkflowError("APPROVE cannot contain FAIL dimensions or critical issues")
    if recommendation != "APPROVE" and not (has_failure or critical_issues):
        raise AnalysisWorkflowError(
            "Revision or block decisions require a FAIL dimension or critical issue"
        )
    if not limitations:
        raise AnalysisWorkflowError("Scientific review must state limitations")
    return {
        "schema_version": "1.0.0",
        "task_id": task_id,
        "analysis_id": analysis_id,
        "stage_manifest_sha256": stage_sha256,
        "model_provenance": {
            field: str(model[field])
            for field in (
                "provider",
                "model",
                "host",
                "prompt_version",
                "role",
            )
        },
        "recommendation": recommendation,
        "dimensions": [
            {
                "dimension": name,
                "verdict": by_name[name]["verdict"],
                "rationale": str(by_name[name]["rationale"]),
            }
            for name in REVIEW_DIMENSIONS
        ],
        "critical_issues": critical_issues,
        "warnings": warnings,
        "approved_interpretation": approved_interpretation,
        "claim_boundary": claim_boundary,
        "limitations": limitations,
        "summary": summary,
    }


def _verify_stage_artifacts(stage: Mapping[str, Any], runs_root: Path) -> None:
    artifacts = stage.get("artifacts")
    if not _is_sequence(artifacts):
        raise AnalysisWorkflowError("Stage manifest artifacts must be a list")
    for item in artifacts:
        if not isinstance(item, Mapping):
            raise AnalysisWorkflowError("Stage artifact reference must be an object")
        path = (runs_root / str(item.get("relative_path", ""))).resolve()
        try:
            path.relative_to(runs_root)
        except ValueError as error:
            raise AnalysisWorkflowError("Stage Artifact escapes runs root") from error
        if not path.is_file():
            raise AnalysisWorkflowError(f"Missing stage Artifact: {path}")
        if path.stat().st_size != item.get("byte_size"):
            raise AnalysisWorkflowError(f"Stage Artifact size changed: {path}")
        if sha256_file(path) != item.get("sha256"):
            raise AnalysisWorkflowError(f"Stage Artifact hash changed: {path}")


def _load_json_object(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AnalysisWorkflowError(f"Cannot read JSON object: {path}") from error
    if not isinstance(payload, Mapping):
        raise AnalysisWorkflowError(f"JSON file must contain an object: {path}")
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


def _write_or_verify_identical(
    path: Path,
    content: bytes,
    *,
    mismatch_message: str,
) -> None:
    if path.exists():
        try:
            existing = path.read_bytes()
        except OSError as error:
            raise AnalysisWorkflowError(
                f"{mismatch_message}: cannot read existing Artifact"
            ) from error
        if existing != content:
            raise AnalysisWorkflowError(
                f"{mismatch_message}: existing Artifact bytes differ"
            )
        return
    try:
        _write_private(path, content)
    except FileExistsError:
        try:
            existing = path.read_bytes()
        except OSError as error:
            raise AnalysisWorkflowError(
                f"{mismatch_message}: cannot verify concurrent Artifact"
            ) from error
        if existing != content:
            raise AnalysisWorkflowError(
                f"{mismatch_message}: concurrent Artifact bytes differ"
            )


def _required_string(payload: Mapping[str, Any], field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str) or not value.strip():
        raise AnalysisWorkflowError(f"Review {field} is required")
    return value.strip()


def _string_list(value: Any, field: str) -> list[str]:
    if not _is_sequence(value):
        raise AnalysisWorkflowError(f"Review {field} must be a list")
    result = [str(item).strip() for item in value]
    if any(not item for item in result):
        raise AnalysisWorkflowError(f"Review {field} contains an empty item")
    return result


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
