"""Versioned boundary for E2f ClaimLedger report consumption."""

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


class ClaimLedgerReportContractError(RuntimeError):
    """Raised when the E2f report-consumption contract is untrusted."""


@dataclass(frozen=True)
class ClaimLedgerReportContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class ClaimLedgerReportContractRegistry:
    """Load the immutable metadata-only E2f contract."""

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
    ) -> ClaimLedgerReportContract:
        if (
            source_capability_id
            != "pca.claim_ledger.evidence_admission"
            or source_capability_version != "0.1.0"
        ):
            raise ClaimLedgerReportContractError(
                "No report-consumption contract matches the source"
            )
        path = self._root / "claim_ledger_consumption_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise ClaimLedgerReportContractError(
                "Report-consumption contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return ClaimLedgerReportContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: ClaimLedgerReportContract,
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


def validate_claim_ledger_report_contract_snapshot(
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
        raise ClaimLedgerReportContractError(
            "Report-consumption contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise ClaimLedgerReportContractError(
            "Report-consumption contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
    ):
        raise ClaimLedgerReportContractError(
            "Report-consumption contract identity differs from payload"
        )
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if snapshot["snapshot_sha256"] != expected:
        raise ClaimLedgerReportContractError(
            "Report-consumption contract snapshot SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "claim_ledger_report_consumption_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ClaimLedgerReportContractError(
            "Report-consumption contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    expected_placement_policy = {
        "SOURCE_EVIDENCE": {
            "EVIDENCE_STATEMENT_WITH_CERTAINTY": {
                "block_kind": "REVIEWED_EVIDENCE",
                "target_section": "EVIDENCE_SYNTHESIS",
            },
            "UNCERTAINTY_STATEMENT_ONLY": {
                "block_kind": "EVIDENCE_GAP",
                "target_section": "EVIDENCE_GAPS_AND_LIMITATIONS",
            },
        },
        "UNANSWERED": {
            "UNCERTAINTY_STATEMENT_ONLY": {
                "block_kind": "EVIDENCE_GAP",
                "target_section": "EVIDENCE_GAPS_AND_LIMITATIONS",
            }
        },
    }
    if payload["allowed_record_types"] != [
        "SOURCE_EVIDENCE",
        "UNANSWERED",
    ]:
        raise ClaimLedgerReportContractError(
            "Report-consumption record types must remain fixed"
        )
    if len(payload["review_dimensions"]) != 8:
        raise ClaimLedgerReportContractError(
            "Report-consumption review dimensions must remain fixed"
        )
    if payload["placement_policy"] != expected_placement_policy:
        raise ClaimLedgerReportContractError(
            "Report-consumption placement policy must remain fixed"
        )
    policy = payload["project_safety_policy"]
    false_controls = (
        "source_statement_rewrite_allowed",
        "scope_broadening_allowed",
        "certainty_regrading_allowed",
        "limitation_omission_allowed",
        "citation_omission_allowed",
        "abstract_or_conclusion_placement_allowed",
        "causal_conclusion_allowed",
        "clinical_utility_claim_allowed",
        "clinical_recommendation_allowed",
        "whole_report_generation_allowed",
        "automatic_researcher_approval_allowed",
    )
    if (
        any(policy[field] for field in false_controls)
        or not policy["latest_ledger_snapshot_required"]
        or "ABSTRACT_CONCLUSION" not in payload["prohibited_sections"]
        or "CLINICAL_RECOMMENDATIONS" not in payload["prohibited_sections"]
    ):
        raise ClaimLedgerReportContractError(
            "Report-consumption safety policy is invalid"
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
