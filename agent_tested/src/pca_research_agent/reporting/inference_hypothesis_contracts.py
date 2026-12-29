"""Versioned boundary for E2l INFERENCE_HYPOTHESIS report consumption."""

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


class InferenceHypothesisReportContractError(RuntimeError):
    """Raised when the E2l contract or its snapshot is untrusted."""


@dataclass(frozen=True)
class InferenceHypothesisReportContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class InferenceHypothesisReportContractRegistry:
    """Load the immutable metadata-only E2l contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "reporting"
        )

    def contract(
        self,
        source_capability_id: str = "pca.claim_ledger.cross_source_inference_admission",
        source_capability_version: str = "0.1.0",
    ) -> InferenceHypothesisReportContract:
        if (
            source_capability_id != "pca.claim_ledger.cross_source_inference_admission"
            or source_capability_version != "0.1.0"
        ):
            raise InferenceHypothesisReportContractError(
                "No E2l contract matches the source capability"
            )
        path = self._root / "inference_hypothesis_consumption_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise InferenceHypothesisReportContractError("E2l contract cannot be loaded") from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return InferenceHypothesisReportContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: InferenceHypothesisReportContract,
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


def validate_inference_hypothesis_report_contract_snapshot(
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
        raise InferenceHypothesisReportContractError("E2l contract snapshot structure is invalid")
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise InferenceHypothesisReportContractError("E2l contract snapshot payload is invalid")
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
    ):
        raise InferenceHypothesisReportContractError(
            "E2l contract snapshot identity differs from payload"
        )
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if snapshot["snapshot_sha256"] != expected:
        raise InferenceHypothesisReportContractError("E2l contract snapshot SHA-256 is invalid")
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "inference_hypothesis_report_consumption_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise InferenceHypothesisReportContractError(
            "E2l contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    expected_placement = {
        "SOURCE_BOUND_INFERENCE_AND_HYPOTHESIS": {
            "block_kind": "REVIEWED_INFERENCE_AND_HYPOTHESIS",
            "target_section": "INFERENCE_AND_HYPOTHESIS",
        }
    }
    expected_disclosures = [
        "INFERENCE_STATEMENT",
        "HYPOTHESIS_STATEMENT",
        "SHARED_SOURCE_BOUND_SCOPE",
        "SOURCE_REPORTED_STATEMENTS",
        "SOURCE_CONFLICT_CONTEXT",
        "CONFLICT_ASSESSMENT",
        "LIMITATIONS_AND_BOUNDARIES",
        "FALSIFICATION_CONDITIONS",
        "UNCERTAINTY_STATEMENT",
        "TESTABLE_PREDICTION",
        "VALIDATION_PLAN",
        "E2K_AND_CLAIM_LEDGER_PROVENANCE",
        "ASSOCIATION_ONLY_AND_UNTESTED_STATUS",
    ]
    if (
        payload["allowed_record_types"] != ["INFERENCE", "HYPOTHESIS"]
        or payload["placement_policy"] != expected_placement
        or payload["required_disclosures"] != expected_disclosures
        or len(payload["review_dimensions"]) != 10
    ):
        raise InferenceHypothesisReportContractError(
            "E2l record, placement, disclosure, or review policy changed"
        )
    safety = payload["project_safety_policy"]
    required_true = (
        "latest_ledger_snapshot_required",
        "unique_verified_e2k_manifest_required",
        "exact_inference_hypothesis_pair_required",
    )
    if not all(safety[field] for field in required_true) or any(
        value for key, value in safety.items() if key not in required_true
    ):
        raise InferenceHypothesisReportContractError("E2l safety policy is invalid")
    if (
        "ABSTRACT_CONCLUSION" not in payload["prohibited_sections"]
        or "CLINICAL_RECOMMENDATIONS" not in payload["prohibited_sections"]
    ):
        raise InferenceHypothesisReportContractError(
            "E2l prohibited report sections are incomplete"
        )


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
    "InferenceHypothesisReportContract",
    "InferenceHypothesisReportContractError",
    "InferenceHypothesisReportContractRegistry",
    "validate_inference_hypothesis_report_contract_snapshot",
]
