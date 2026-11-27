"""Versioned boundary for E2k cross-source inference admission."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema


class CrossSourceInferenceContractError(RuntimeError):
    """Raised when the E2k contract cannot be trusted."""


@dataclass(frozen=True)
class CrossSourceInferenceContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class CrossSourceInferenceContractRegistry:
    """Load the immutable metadata-only E2k contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "inference"
        )

    def contract(self) -> CrossSourceInferenceContract:
        path = self._root / "cross_source_inference_admission_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise CrossSourceInferenceContractError(
                "Cross-source inference contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return CrossSourceInferenceContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: CrossSourceInferenceContract,
    ) -> dict[str, Any]:
        payload = json.loads(json.dumps(contract.payload))
        return {
            "schema_version": "1.0.0",
            "contract_id": contract.contract_id,
            "contract_version": contract.version,
            "contract_sha256": contract.sha256,
            "contract": payload,
            "snapshot_sha256": _snapshot_sha256(
                contract_id=contract.contract_id,
                contract_version=contract.version,
                contract_sha256=contract.sha256,
                payload=payload,
            ),
        }


def validate_cross_source_inference_contract_snapshot(
    snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    required = {
        "schema_version",
        "contract_id",
        "contract_version",
        "contract_sha256",
        "contract",
        "snapshot_sha256",
    }
    if set(snapshot) != required or snapshot["schema_version"] != "1.0.0":
        raise CrossSourceInferenceContractError(
            "Cross-source inference contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise CrossSourceInferenceContractError(
            "Cross-source inference contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
        or snapshot["snapshot_sha256"]
        != _snapshot_sha256(
            contract_id=str(snapshot["contract_id"]),
            contract_version=str(snapshot["contract_version"]),
            contract_sha256=str(snapshot["contract_sha256"]),
            payload=payload,
        )
    ):
        raise CrossSourceInferenceContractError(
            "Cross-source inference contract snapshot identity or SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root / "schemas" / "cross_source_inference_admission_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise CrossSourceInferenceContractError(
            "Cross-source inference contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    expected_dimensions = [
        "SOURCE_TERMINAL_AND_LATEST_LEDGER_INTEGRITY",
        "CONTENT_UNIT_IDENTITY_AND_TYPE",
        "CROSS_SOURCE_SUPPORT",
        "SCOPE_NON_EXPANSION",
        "CONFLICT_VISIBILITY",
        "LIMITATION_AND_BOUNDARY_COMPLETENESS",
        "INFERENCE_SUPPORT_AND_UNCERTAINTY",
        "HYPOTHESIS_DISTINCTION_AND_TESTABILITY",
        "FALSIFICATION_AND_VALIDATION_PLAN",
        "ASSOCIATION_ONLY_NO_CAUSAL_UPGRADE",
        "NO_CLINICAL_ABSTRACT_OR_TASK_COMPLETION",
        "ADMISSION_RELEASE_READINESS",
    ]
    if (
        payload["source_capability_id"] != "pca.reporting.combined_research_report_assembly"
        or payload["source_capability_version"] != "0.1.0"
        or payload["admitted_record_types"] != ["INFERENCE", "HYPOTHESIS"]
        or payload["source_object_types"]
        != [
            "SOURCE_REPORTED_STATEMENT",
            "AGENT_DERIVED_INFERENCE",
            "TESTABLE_HYPOTHESIS",
        ]
        or payload["review_dimensions"] != expected_dimensions
    ):
        raise CrossSourceInferenceContractError(
            "Cross-source inference object or review policy has drifted"
        )
    selection = payload["selection_policy"]
    safety = payload["project_safety_policy"]
    if (
        not selection["approved_e2j_terminal_required"]
        or not selection["latest_ledger_snapshot_required"]
        or selection["minimum_evidence_statement_units"] != 1
        or selection["minimum_analysis_statement_units"] != 1
        or not selection["exact_source_scope_units_required"]
        or not selection["all_selected_block_limitations_required"]
        or not selection["all_selected_analysis_boundaries_required"]
        or safety["causal_upgrade_allowed"]
        or safety["clinical_utility_claim_allowed"]
        or safety["clinical_recommendation_allowed"]
        or safety["abstract_or_conclusion_allowed"]
        or safety["research_task_completion_allowed"]
        or safety["automatic_researcher_approval_allowed"]
        or not safety["independent_review_required"]
        or not safety["explicit_researcher_confirmation_required"]
        or not safety["atomic_pair_admission_required"]
    ):
        raise CrossSourceInferenceContractError("Cross-source inference safety policy is invalid")


def _snapshot_sha256(
    *,
    contract_id: str,
    contract_version: str,
    contract_sha256: str,
    payload: Mapping[str, Any],
) -> str:
    content = json.dumps(
        {
            "contract_id": contract_id,
            "contract_version": contract_version,
            "contract_sha256": contract_sha256,
            "contract": payload,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(content).hexdigest()


__all__ = [
    "CrossSourceInferenceContract",
    "CrossSourceInferenceContractError",
    "CrossSourceInferenceContractRegistry",
    "validate_cross_source_inference_contract_snapshot",
]
