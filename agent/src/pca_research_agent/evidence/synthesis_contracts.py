"""Versioned method boundary for body-of-evidence synthesis execution."""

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


class EvidenceSynthesisContractError(RuntimeError):
    """Raised when the E2d1 contract cannot be trusted."""


@dataclass(frozen=True)
class EvidenceSynthesisContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class EvidenceSynthesisContractRegistry:
    """Load the immutable metadata-only E2d1 contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "evidence_synthesis"
        )

    def contract(
        self,
        source_capability_id: str,
        source_capability_version: str,
    ) -> EvidenceSynthesisContract:
        if (
            source_capability_id
            != "pca.evidence.body_of_evidence_assembly"
            or source_capability_version != "0.1.0"
        ):
            raise EvidenceSynthesisContractError(
                "No synthesis execution contract matches the source"
            )
        path = self._root / "execution_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise EvidenceSynthesisContractError(
                "Synthesis execution contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return EvidenceSynthesisContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: EvidenceSynthesisContract,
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


def validate_contract_snapshot(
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
        raise EvidenceSynthesisContractError(
            "Synthesis contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise EvidenceSynthesisContractError(
            "Synthesis contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
    ):
        raise EvidenceSynthesisContractError(
            "Synthesis contract snapshot identity differs from payload"
        )
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if snapshot["snapshot_sha256"] != expected:
        raise EvidenceSynthesisContractError(
            "Synthesis contract snapshot SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "evidence_synthesis_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise EvidenceSynthesisContractError(
            "Synthesis execution contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    meta = payload["meta_analysis"]
    if payload["supported_modes"] != [
        "META_ANALYSIS_CANDIDATE",
        "STRUCTURED_TABULATION",
    ]:
        raise EvidenceSynthesisContractError(
            "Synthesis modes must remain fixed and ordered"
        )
    if meta["reported_models"] != [
        "COMMON_EFFECT_INVERSE_VARIANCE",
        "RANDOM_EFFECTS_REML_KNHA",
    ]:
        raise EvidenceSynthesisContractError(
            "Paired meta-analysis models must remain fixed and ordered"
        )
    if (
        meta["primary_model_automatically_selected"]
        or meta["model_choice_based_on_heterogeneity_test"]
        or payload["structured_tabulation"][
            "significance_vote_counting_allowed"
        ]
    ):
        raise EvidenceSynthesisContractError(
            "Unsafe automatic model selection or vote counting is forbidden"
        )
    if len(payload["review_dimensions"]) != 10:
        raise EvidenceSynthesisContractError(
            "All synthesis review dimensions are required"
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
