"""Versioned method boundary for E2d2 GRADE certainty assessment."""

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


class EvidenceCertaintyContractError(RuntimeError):
    """Raised when the E2d2 contract cannot be trusted."""


@dataclass(frozen=True)
class EvidenceCertaintyContract:
    contract_id: str
    version: str
    payload: dict[str, Any]
    sha256: str


class EvidenceCertaintyContractRegistry:
    """Load the immutable metadata-only E2d2 contract."""

    def __init__(self, root: Path | None = None) -> None:
        project_root = resource_root()
        self._root = (
            root.expanduser().resolve()
            if root is not None
            else project_root / "registry" / "evidence_certainty"
        )

    def contract(
        self,
        source_capability_id: str,
        source_capability_version: str,
    ) -> EvidenceCertaintyContract:
        if (
            source_capability_id != "pca.evidence.synthesis_execution"
            or source_capability_version != "0.1.0"
        ):
            raise EvidenceCertaintyContractError(
                "No certainty contract matches the synthesis source"
            )
        path = self._root / "grade_v1.json"
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise EvidenceCertaintyContractError(
                "Certainty contract cannot be loaded"
            ) from error
        _validate_schema(payload)
        _validate_semantics(payload)
        return EvidenceCertaintyContract(
            contract_id=str(payload["contract_id"]),
            version=str(payload["version"]),
            payload=payload,
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def snapshot_payload(
        contract: EvidenceCertaintyContract,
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


def validate_certainty_contract_snapshot(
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
        raise EvidenceCertaintyContractError(
            "Certainty contract snapshot structure is invalid"
        )
    payload = snapshot["contract"]
    if not isinstance(payload, dict):
        raise EvidenceCertaintyContractError(
            "Certainty contract snapshot payload is invalid"
        )
    _validate_schema(payload)
    _validate_semantics(payload)
    if (
        snapshot["contract_id"] != payload["contract_id"]
        or snapshot["contract_version"] != payload["version"]
    ):
        raise EvidenceCertaintyContractError(
            "Certainty contract snapshot identity differs from payload"
        )
    expected = _snapshot_sha256(
        contract_id=str(snapshot["contract_id"]),
        contract_version=str(snapshot["contract_version"]),
        contract_sha256=str(snapshot["contract_sha256"]),
        payload=payload,
    )
    if snapshot["snapshot_sha256"] != expected:
        raise EvidenceCertaintyContractError(
            "Certainty contract snapshot SHA-256 is invalid"
        )
    return payload


def _validate_schema(payload: Mapping[str, Any]) -> None:
    project_root = resource_root()
    try:
        schema = json.loads(
            (
                project_root
                / "schemas"
                / "evidence_certainty_contract.schema.json"
            ).read_text(encoding="utf-8")
        )
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise EvidenceCertaintyContractError(
            "Certainty contract failed schema validation"
        ) from error


def _validate_semantics(payload: Mapping[str, Any]) -> None:
    if payload["certainty_levels"] != [
        "HIGH",
        "MODERATE",
        "LOW",
        "VERY_LOW",
    ]:
        raise EvidenceCertaintyContractError(
            "Certainty levels must remain fixed and ordered"
        )
    if payload["downgrade_domains"] != [
        "RISK_OF_BIAS",
        "INCONSISTENCY",
        "INDIRECTNESS",
        "IMPRECISION",
        "PUBLICATION_BIAS",
    ]:
        raise EvidenceCertaintyContractError(
            "GRADE downgrade domains must remain fixed and ordered"
        )
    if payload["upgrade_factors"] != [
        "LARGE_EFFECT",
        "DOSE_RESPONSE",
        "OPPOSING_PLAUSIBLE_CONFOUNDING",
    ]:
        raise EvidenceCertaintyContractError(
            "GRADE upgrade factors must remain fixed and ordered"
        )
    if (
        payload["downgrade_values"]
        != {"NOT_SERIOUS": 0, "SERIOUS": 1, "VERY_SERIOUS": 2}
        or payload["upgrade_values"]
        != {"NO_UPGRADE": 0, "UPGRADE_ONE": 1, "UPGRADE_TWO": 2}
        or len(payload["review_dimensions"]) != 10
        or payload["project_safety_policy"][
            "automatic_domain_judgement_allowed"
        ]
        or payload["project_safety_policy"][
            "participant_counts_may_be_summed_without_overlap_resolution"
        ]
    ):
        raise EvidenceCertaintyContractError(
            "Certainty arithmetic or safety policy is invalid"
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
