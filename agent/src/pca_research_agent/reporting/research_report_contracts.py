"""Versioned boundary for E2g evidence-only ResearchReport assembly."""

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


class ResearchReportAssemblyContractError(RuntimeError):
    """Raised when the E2g report-assembly contract is untrusted."""


@dataclass(frozen=True)
class ResearchReportAssemblyContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class ResearchReportAssemblyContractRegistry:
    """Load the immutable metadata-only E2g contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "reporting"
        )

    def contract(
        self,
        source_capability_id: str,
        source_capability_version: str,
    ) -> ResearchReportAssemblyContract:
        if (
            source_capability_id
            != "pca.reporting.claim_ledger_evidence_consumption"
            or source_capability_version != "0.1.0"
        ):
            raise ResearchReportAssemblyContractError(
                "No ResearchReport assembly contract matches the source"
            )
        path = self._root / "research_report_assembly_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise ResearchReportAssemblyContractError(
                "ResearchReport assembly contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return ResearchReportAssemblyContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: ResearchReportAssemblyContract,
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


def validate_research_report_assembly_contract_snapshot(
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
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
    ):
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly contract identity differs from payload"
        )
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if snapshot["snapshot_sha256"] != expected:
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly contract snapshot SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "research_report_assembly_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    expected_sections = [
        "REPORT_SCOPE",
        "EVIDENCE_SYNTHESIS",
        "EVIDENCE_GAPS_AND_LIMITATIONS",
        "UNCOMPLETED_BRANCHES",
        "PROVENANCE",
    ]
    expected_branches = [
        "ANALYSIS_RESULT_ADMISSION",
        "INFERENCE_ADMISSION",
        "HYPOTHESIS_ADMISSION",
        "RESEARCH_PLAN_EXECUTION_ALIGNMENT",
        "FIGURE_AND_NUMERIC_RESULT_INTEGRATION",
    ]
    expected_dimensions = [
        "SOURCE_MANIFEST_INTEGRITY",
        "LATEST_LEDGER_COMPLETENESS",
        "EXACT_BLOCK_PRESERVATION",
        "SECTION_AND_ORDER",
        "SENTENCE_PROVENANCE_COMPLETENESS",
        "CITATION_AND_NUMERIC_TRACEABILITY",
        "LIMITATION_AND_CONFLICT_VISIBILITY",
        "UNCOMPLETED_BRANCH_DISCLOSURE",
        "CAUSAL_AND_CLINICAL_BOUNDARY",
        "PARTIAL_STATUS_AND_RELEASE_READINESS",
    ]
    if (
        payload["report_kind"] != "EVIDENCE_ONLY_RESEARCH_REPORT"
        or payload["report_status"] != "PARTIAL"
        or payload["required_sections"] != expected_sections
        or payload["required_uncompleted_branches"] != expected_branches
        or payload["review_dimensions"] != expected_dimensions
    ):
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly scope or ordering policy has drifted"
        )
    selection = payload["selection_policy"]
    if (
        selection["minimum_approved_blocks"] != 1
        or not selection["latest_ledger_snapshot_required"]
        or not selection["same_ledger_snapshot_required"]
        or not selection["all_active_eligible_records_required"]
        or not selection["one_block_per_record_required"]
        or selection["duplicate_statement_and_scope_allowed"]
        or not selection["deterministic_order_required"]
    ):
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly selection policy is unsafe"
        )
    content = payload["content_policy"]
    if (
        not content["exact_report_blocks_required"]
        or content["source_statement_rewrite_allowed"]
        or content["source_scope_rewrite_allowed"]
        or content["certainty_regrading_allowed"]
        or content["citation_omission_allowed"]
        or content["limitation_omission_allowed"]
        or not content["per_sentence_provenance_required"]
        or not content["deterministic_scope_disclosures_only"]
        or content["cross_claim_narrative_generation_allowed"]
    ):
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly content policy is unsafe"
        )
    safety = payload["project_safety_policy"]
    if (
        not safety["evidence_only_report_generation_allowed"]
        or safety["complete_research_report_generation_allowed"]
        or safety["research_task_completion_allowed"]
        or safety["abstract_conclusion_allowed"]
        or safety["causal_conclusion_allowed"]
        or safety["clinical_utility_claim_allowed"]
        or safety["clinical_recommendation_allowed"]
        or safety["automatic_researcher_approval_allowed"]
        or not safety["independent_review_required"]
        or not safety["explicit_researcher_confirmation_required"]
        or "ABSTRACT" not in payload["prohibited_sections"]
        or "CLINICAL_RECOMMENDATIONS" not in payload["prohibited_sections"]
    ):
        raise ResearchReportAssemblyContractError(
            "ResearchReport assembly safety policy is invalid"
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
