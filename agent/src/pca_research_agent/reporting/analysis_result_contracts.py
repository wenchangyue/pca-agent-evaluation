"""Versioned boundary for E2i ANALYSIS_RESULT report consumption."""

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


class AnalysisResultReportContractError(RuntimeError):
    """Raised when the E2i contract or its snapshot is untrusted."""


@dataclass(frozen=True)
class AnalysisResultReportContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class AnalysisResultReportContractRegistry:
    """Load the immutable metadata-only E2i contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "reporting"
        )

    def contract(
        self,
        source_capability_id: str = "pca.claim_ledger.analysis_result_admission",
        source_capability_version: str = "0.1.0",
    ) -> AnalysisResultReportContract:
        if (
            source_capability_id != "pca.claim_ledger.analysis_result_admission"
            or source_capability_version != "0.1.0"
        ):
            raise AnalysisResultReportContractError(
                "No E2i contract matches the source capability"
            )
        path = self._root / "analysis_result_consumption_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise AnalysisResultReportContractError(
                "E2i contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return AnalysisResultReportContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: AnalysisResultReportContract,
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


def validate_analysis_result_report_contract_snapshot(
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
        raise AnalysisResultReportContractError(
            "E2i contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise AnalysisResultReportContractError(
            "E2i contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
    ):
        raise AnalysisResultReportContractError(
            "E2i contract snapshot identity differs from payload"
        )
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if snapshot["snapshot_sha256"] != expected:
        raise AnalysisResultReportContractError(
            "E2i contract snapshot SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "analysis_result_report_consumption_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise AnalysisResultReportContractError(
            "E2i contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    expected_placement = {
        "ANALYSIS_RESULT_WITH_LIMITATIONS": {
            "block_kind": "REVIEWED_ANALYSIS_RESULT",
            "target_section": "ANALYSIS_RESULTS",
        }
    }
    expected_disclosures = [
        "ANALYSIS_KIND",
        "COHORT_AND_ANALYSIS_UNIT",
        "ENDPOINT_OR_OUTCOME",
        "PRIMARY_RESULT_AND_ROLE",
        "ACTUAL_SAMPLE_AND_EVENT_COUNTS",
        "SECONDARY_RESULT_ROLES",
        "QC_SUMMARY",
        "FIGURES_AND_SOURCE_DATA",
        "METHOD_PROVENANCE",
        "LIMITATIONS",
        "CLAIM_BOUNDARY",
        "CLAIM_LEDGER_PROVENANCE",
        "ASSOCIATION_ONLY",
    ]
    if (
        payload["allowed_record_type"] != "ANALYSIS_RESULT"
        or payload["placement_policy"] != expected_placement
        or payload["required_disclosures"] != expected_disclosures
        or len(payload["review_dimensions"]) != 10
    ):
        raise AnalysisResultReportContractError(
            "E2i record, placement, disclosure, or review policy changed"
        )
    safety = payload["project_safety_policy"]
    required_true = (
        "latest_ledger_snapshot_required",
        "unique_verified_e2h_manifest_required",
    )
    if not all(safety[field] for field in required_true) or any(
        value for key, value in safety.items() if key not in required_true
    ):
        raise AnalysisResultReportContractError(
            "E2i safety policy is invalid"
        )
    if (
        "ABSTRACT_CONCLUSION" not in payload["prohibited_sections"]
        or "CLINICAL_RECOMMENDATIONS" not in payload["prohibited_sections"]
    ):
        raise AnalysisResultReportContractError(
            "E2i prohibited report sections are incomplete"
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
    "AnalysisResultReportContract",
    "AnalysisResultReportContractError",
    "AnalysisResultReportContractRegistry",
    "validate_analysis_result_report_contract_snapshot",
]
