"""Versioned metadata-only contracts for ROBINS-E researcher adjudication."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

_SCOPE_IDS = tuple(
    [f"ROBINS_E_D{number}" for number in range(1, 8)]
    + ["ROBINS_E_OVERALL"]
)


class DomainAdjudicationContractError(RuntimeError):
    """Raised when an adjudication contract is absent or inconsistent."""


@dataclass(frozen=True, slots=True)
class DomainAdjudicationContract:
    contract_id: str
    version: str
    method_id: str
    method_version: str
    supported_material_sha256: str
    payload: dict[str, Any]
    source_sha256: str


class DomainAdjudicationContractRegistry:
    """Load E2c3 contracts without bundling licensed method content."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = (
            directory or locate_default_domain_adjudication_registry()
        ).expanduser().resolve()
        if not self._directory.is_dir():
            raise DomainAdjudicationContractError(
                "Domain-adjudication contract directory does not exist"
            )
        contracts: dict[tuple[str, str], DomainAdjudicationContract] = {}
        for path in sorted(self._directory.glob("*.json")):
            content = path.read_bytes()
            if not content:
                raise DomainAdjudicationContractError(
                    f"Domain-adjudication contract is empty: {path.name}"
                )
            payload = _read_json_object(path)
            _validate_schema(
                payload,
                "robins_e_adjudication_contract.schema.json",
            )
            contract = _parse_contract(payload, _sha256(content))
            key = (contract.method_id, contract.method_version)
            if key in contracts:
                raise DomainAdjudicationContractError(
                    f"Duplicate domain-adjudication contract: {key[0]}@{key[1]}"
                )
            contracts[key] = contract
        if not contracts:
            raise DomainAdjudicationContractError(
                "Domain-adjudication contract registry is empty"
            )
        self._contracts = contracts

    def contract(
        self,
        method_id: str,
        method_version: str,
        material_sha256: str,
    ) -> DomainAdjudicationContract:
        try:
            contract = self._contracts[(method_id, method_version)]
        except KeyError as error:
            raise DomainAdjudicationContractError(
                f"No domain-adjudication contract for "
                f"{method_id}@{method_version}"
            ) from error
        if contract.supported_material_sha256 != material_sha256:
            raise DomainAdjudicationContractError(
                "Official method material SHA-256 differs from the verified "
                "domain-adjudication contract"
            )
        return contract

    @staticmethod
    def snapshot_payload(
        contracts: tuple[DomainAdjudicationContract, ...],
    ) -> dict[str, Any]:
        unique = {
            (item.method_id, item.method_version): item for item in contracts
        }
        if len(unique) != len(contracts):
            raise DomainAdjudicationContractError(
                "Domain-adjudication snapshot contains duplicate methods"
            )
        entries = [
            {
                "contract_sha256": item.source_sha256,
                "contract": item.payload,
            }
            for item in sorted(
                contracts,
                key=lambda value: (
                    value.method_id,
                    value.method_version,
                ),
            )
        ]
        return {
            "schema_version": "1.0.0",
            "snapshot_sha256": _sha256(_canonical_json_bytes(entries)),
            "contracts": entries,
        }


def locate_default_domain_adjudication_registry() -> Path:
    candidates = [Path.cwd() / "registry" / "domain_adjudication"]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "registry" / "domain_adjudication"
        for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    candidate = resource_root() / "registry" / "domain_adjudication"
    if candidate.is_dir():
        return candidate
    raise DomainAdjudicationContractError(
        "Could not locate registry/domain_adjudication"
    )


def _parse_contract(
    payload: Mapping[str, Any],
    source_sha256: str,
) -> DomainAdjudicationContract:
    scopes = payload["method_scopes"]
    if [item["scope_id"] for item in scopes] != list(_SCOPE_IDS):
        raise DomainAdjudicationContractError(
            "ROBINS-E adjudication scopes must contain D1-D7 and OVERALL in order"
        )
    page_ranges = [
        (int(item["page_start"]), int(item["page_end"])) for item in scopes
    ]
    if any(start > end for start, end in page_ranges):
        raise DomainAdjudicationContractError(
            "ROBINS-E adjudication scope has an invalid page range"
        )
    # Page ranges are inclusive, so equality also means overlap.
    if page_ranges != sorted(page_ranges) or any(
        left[1] >= right[0] for left, right in pairwise(page_ranges)
    ):
        raise DomainAdjudicationContractError(
            "ROBINS-E adjudication page ranges overlap or are out of order"
        )
    return DomainAdjudicationContract(
        contract_id=str(payload["contract_id"]),
        version=str(payload["version"]),
        method_id=str(payload["method_id"]),
        method_version=str(payload["method_version"]),
        supported_material_sha256=str(
            payload["supported_material_sha256"]
        ),
        payload=dict(payload),
        source_sha256=source_sha256,
    )


def _validate_schema(payload: Any, schema_name: str) -> None:
    schema = _read_json_object(_locate_schema(schema_name))
    try:
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (SchemaError, ValidationError) as error:
        raise DomainAdjudicationContractError(
            f"Domain-adjudication contract failed {schema_name}: "
            f"{error.message}"
        ) from error


def _locate_schema(schema_name: str) -> Path:
    candidates = [Path.cwd() / "schemas" / schema_name]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "schemas" / schema_name for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "schemas" / schema_name
    if candidate.is_file():
        return candidate
    raise DomainAdjudicationContractError(
        f"Could not locate schema {schema_name}"
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DomainAdjudicationContractError(
            f"Could not read JSON object: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise DomainAdjudicationContractError(
            f"Expected JSON object: {path}"
        )
    return payload


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode()


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
