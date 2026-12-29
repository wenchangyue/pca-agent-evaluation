"""Versioned boundary for E2h ANALYSIS_RESULT admission."""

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


class AnalysisResultAdmissionContractError(RuntimeError):
    """Raised when the E2h contract cannot be trusted."""


@dataclass(frozen=True)
class AnalysisResultAdmissionContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class AnalysisResultAdmissionContractRegistry:
    """Load the immutable metadata-only E2h contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "claim_ledger"
        )

    def contract(self) -> AnalysisResultAdmissionContract:
        path = self._root / "analysis_result_admission_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise AnalysisResultAdmissionContractError(
                "Analysis-result admission contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return AnalysisResultAdmissionContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: AnalysisResultAdmissionContract,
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


def validate_analysis_result_admission_contract_snapshot(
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
        raise AnalysisResultAdmissionContractError(
            "Analysis-result admission contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise AnalysisResultAdmissionContractError(
            "Analysis-result admission contract snapshot payload is invalid"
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
        raise AnalysisResultAdmissionContractError(
            "Analysis-result admission contract snapshot identity is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "analysis_result_admission_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise AnalysisResultAdmissionContractError(
            "Analysis-result admission contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    expected_profiles = [
        (
            "pca.genomics.spop_erg_mutual_exclusivity",
            "0.1.0",
            "pca.analysis_result.spop_erg_association",
            "0.1.0",
            "MOLECULAR_ASSOCIATION",
        ),
        (
            "pca.survival.tp53_pfs",
            "0.1.0",
            "pca.analysis_result.tp53_pfs_association",
            "0.1.0",
            "TIME_TO_EVENT_ASSOCIATION",
        ),
    ]
    observed_profiles = [
        (
            item["workflow_id"],
            item["workflow_version"],
            item["profile_id"],
            item["profile_version"],
            item["analysis_kind"],
        )
        for item in payload["supported_source_profiles"]
    ]
    expected_artifacts = [
        "analysis_stage_manifest",
        "analysis_stage_artifact_index",
        "analysis_scientific_review",
        "analysis_final_manifest",
        "analysis_final_artifact_index",
        "analysis_report",
        "analysis_report_manifest",
    ]
    policy = payload["project_safety_policy"]
    if (
        observed_profiles != expected_profiles
        or payload["required_source_bundle_artifacts"] != expected_artifacts
        or len(payload["required_result_components"]) != 11
        or len(payload["review_dimensions"]) != 10
        or not policy["approved_terminal_analysis_only"]
        or not policy["registered_normalization_profile_required"]
        or policy["source_statement_rewrite_allowed"]
        or policy["secondary_result_promotion_allowed"]
        or policy["inference_or_hypothesis_admission_allowed"]
        or policy["causal_conclusion_allowed"]
        or policy["clinical_utility_claim_allowed"]
        or policy["clinical_recommendation_allowed"]
        or policy["automatic_researcher_approval_allowed"]
        or not policy["ledger_versions_are_immutable"]
    ):
        raise AnalysisResultAdmissionContractError(
            "Analysis-result admission safety semantics are invalid"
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
