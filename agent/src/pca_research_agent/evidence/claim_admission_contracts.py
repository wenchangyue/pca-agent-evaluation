"""Versioned boundary for E2e ClaimLedger evidence admission."""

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


class ClaimAdmissionContractError(RuntimeError):
    """Raised when the E2e contract cannot be trusted."""


@dataclass(frozen=True)
class ClaimAdmissionContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class ClaimAdmissionContractRegistry:
    """Load the immutable metadata-only E2e contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "claim_ledger"
        )

    def contract(
        self,
        source_capability_id: str,
        source_capability_version: str,
    ) -> ClaimAdmissionContract:
        if (
            source_capability_id
            != "pca.evidence.grade_certainty_assessment"
            or source_capability_version != "0.1.0"
        ):
            raise ClaimAdmissionContractError(
                "No ClaimLedger admission contract matches the source"
            )
        path = self._root / "admission_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise ClaimAdmissionContractError(
                "ClaimLedger admission contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return ClaimAdmissionContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: ClaimAdmissionContract,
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


def validate_claim_admission_contract_snapshot(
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
        raise ClaimAdmissionContractError(
            "Claim admission contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise ClaimAdmissionContractError(
            "Claim admission contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
    ):
        raise ClaimAdmissionContractError(
            "Claim admission contract snapshot identity differs from payload"
        )
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if snapshot["snapshot_sha256"] != expected:
        raise ClaimAdmissionContractError(
            "Claim admission contract snapshot SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "claim_admission_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ClaimAdmissionContractError(
            "Claim admission contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    if payload["certainty_levels"] != [
        "HIGH",
        "MODERATE",
        "LOW",
        "VERY_LOW",
    ]:
        raise ClaimAdmissionContractError(
            "Claim admission certainty levels must remain fixed"
        )
    if payload["allowed_record_evidence_classes"] != [
        "CONCORDANT",
        "DISCORDANT",
        "UNRESOLVED",
    ]:
        raise ClaimAdmissionContractError(
            "Claim evidence classes must remain fixed and ordered"
        )
    policy = payload["project_safety_policy"]
    if (
        len(payload["review_dimensions"]) != 10
        or policy["source_statement_rewrite_allowed"]
        or policy["inference_or_hypothesis_admission_allowed"]
        or policy["analysis_result_admission_allowed"]
        or policy["causal_conclusion_allowed"]
        or policy["clinical_recommendation_allowed"]
        or policy["clinical_utility_claim_allowed"]
        or policy["automatic_researcher_approval_allowed"]
        or not policy["ledger_versions_are_immutable"]
    ):
        raise ClaimAdmissionContractError(
            "Claim admission safety policy is invalid"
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
