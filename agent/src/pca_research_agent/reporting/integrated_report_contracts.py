"""Versioned boundary for E2m integrated ResearchReport assembly."""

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


class IntegratedResearchReportAssemblyContractError(RuntimeError):
    """Raised when the E2m contract is untrusted."""


@dataclass(frozen=True)
class IntegratedResearchReportAssemblyContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class IntegratedResearchReportAssemblyContractRegistry:
    """Load the immutable metadata-only E2m contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "reporting"
        )

    def contract(
        self,
        combined_report_capability_id: str = (
            "pca.reporting.combined_research_report_assembly"
        ),
        combined_report_capability_version: str = "0.1.0",
        pair_consumption_capability_id: str = (
            "pca.reporting.claim_ledger_inference_hypothesis_consumption"
        ),
        pair_consumption_capability_version: str = "0.1.0",
    ) -> IntegratedResearchReportAssemblyContract:
        if (
            combined_report_capability_id
            != "pca.reporting.combined_research_report_assembly"
            or combined_report_capability_version != "0.1.0"
            or pair_consumption_capability_id
            != "pca.reporting.claim_ledger_inference_hypothesis_consumption"
            or pair_consumption_capability_version != "0.1.0"
        ):
            raise IntegratedResearchReportAssemblyContractError(
                "No E2m contract matches both source capabilities"
            )
        path = self._root / "integrated_research_report_assembly_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise IntegratedResearchReportAssemblyContractError(
                "E2m contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return IntegratedResearchReportAssemblyContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: IntegratedResearchReportAssemblyContract,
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


def validate_integrated_research_report_assembly_contract_snapshot(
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
    if set(snapshot) != required or snapshot.get("schema_version") != "1.0.0":
        raise IntegratedResearchReportAssemblyContractError(
            "E2m contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise IntegratedResearchReportAssemblyContractError(
            "E2m contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
        or snapshot["snapshot_sha256"] != expected
    ):
        raise IntegratedResearchReportAssemblyContractError(
            "E2m contract snapshot identity or SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "integrated_research_report_assembly_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise IntegratedResearchReportAssemblyContractError(
            "E2m contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    if (
        payload["source_capabilities"]
        != [
            {
                "capability_id": "pca.reporting.combined_research_report_assembly",
                "capability_version": "0.1.0",
            },
            {
                "capability_id": (
                    "pca.reporting.claim_ledger_inference_hypothesis_consumption"
                ),
                "capability_version": "0.1.0",
            },
        ]
        or
        payload["report_kind"]
        != "INTEGRATED_EVIDENCE_ANALYSIS_INFERENCE_HYPOTHESIS_RESEARCH_REPORT"
        or payload["report_status"] != "PARTIAL"
        or payload["required_sections"]
        != [
            "EVIDENCE_AND_ANALYSIS_BACKBONE",
            "INFERENCE_AND_HYPOTHESIS",
            "UNCOMPLETED_BRANCHES",
            "PROVENANCE",
        ]
        or payload["required_uncompleted_branches"]
        != [
            "RESEARCH_PLAN_EXECUTION_ALIGNMENT",
            "ABSTRACT_DISCUSSION_CONCLUSION",
            "CAUSAL_INFERENCE",
            "CLINICAL_UTILITY_AND_RECOMMENDATION",
            "RESEARCH_TASK_COMPLETION_GATE",
        ]
        or payload["review_dimensions"]
        != [
            "LATEST_LEDGER_AND_HASH_CHAIN",
            "E2J_TERMINAL_AND_REPORT_INTEGRITY",
            "E2L_TERMINAL_AND_PAIR_BLOCK_INTEGRITY",
            "E2K_ADJACENT_LEDGER_LINEAGE",
            "ALL_ACTIVE_RECORD_COVERAGE",
            "EXACT_EVIDENCE_ANALYSIS_BACKBONE",
            "EXACT_INFERENCE_HYPOTHESIS_PAIR",
            "SCOPE_CONFLICT_LIMITATION_AND_VALIDATION_PRESERVATION",
            "SECTION_ORDER_AND_RENDERING",
            "PROVENANCE_COMPLETENESS",
            "NO_CAUSAL_OR_CLINICAL_UPGRADE",
            "PARTIAL_STATUS_AND_TASK_COMPLETION_BOUNDARY",
        ]
    ):
        raise IntegratedResearchReportAssemblyContractError(
            "E2m report, section, or review policy changed"
        )
    safety = payload["project_safety_policy"]
    required_true = (
        "partial_integrated_report_generation_allowed",
        "exact_e2j_backbone_required",
        "exact_e2l_pair_block_required",
        "e2k_adjacent_ledger_lineage_required",
        "independent_review_required",
        "explicit_researcher_confirmation_required",
    )
    if not all(safety[field] for field in required_true) or any(
        value for key, value in safety.items() if key not in required_true
    ):
        raise IntegratedResearchReportAssemblyContractError(
            "E2m safety policy is invalid"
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
    "IntegratedResearchReportAssemblyContract",
    "IntegratedResearchReportAssemblyContractError",
    "IntegratedResearchReportAssemblyContractRegistry",
    "validate_integrated_research_report_assembly_contract_snapshot",
]
