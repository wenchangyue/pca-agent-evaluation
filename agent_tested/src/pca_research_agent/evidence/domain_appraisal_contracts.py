"""Versioned, metadata-only contracts for method-specific domain appraisal."""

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


class DomainAppraisalContractError(RuntimeError):
    """Raised when a domain-appraisal contract is absent or inconsistent."""


@dataclass(frozen=True, slots=True)
class DomainAppraisalContract:
    contract_id: str
    version: str
    method_id: str
    method_version: str
    supported_material_sha256: str
    payload: dict[str, Any]
    source_sha256: str


class DomainAppraisalContractRegistry:
    """Load metadata-only domain contracts without bundling method content."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = (
            (directory or locate_default_domain_appraisal_registry()).expanduser().resolve()
        )
        if not self._directory.is_dir():
            raise DomainAppraisalContractError("Domain-appraisal contract directory does not exist")
        contracts: dict[tuple[str, str], DomainAppraisalContract] = {}
        for path in sorted(self._directory.glob("*.json")):
            content = path.read_bytes()
            if not content:
                raise DomainAppraisalContractError(
                    f"Domain-appraisal contract is empty: {path.name}"
                )
            payload = _read_json_object(path)
            _validate_schema(payload, "robins_e_domain_contract.schema.json")
            contract = _parse_contract(payload, _sha256(content))
            key = (contract.method_id, contract.method_version)
            if key in contracts:
                raise DomainAppraisalContractError(
                    f"Duplicate domain-appraisal contract: {key[0]}@{key[1]}"
                )
            contracts[key] = contract
        if not contracts:
            raise DomainAppraisalContractError("Domain-appraisal contract registry is empty")
        self._contracts = contracts

    def contract(
        self,
        method_id: str,
        method_version: str,
        material_sha256: str,
    ) -> DomainAppraisalContract:
        try:
            contract = self._contracts[(method_id, method_version)]
        except KeyError as error:
            raise DomainAppraisalContractError(
                f"No domain-appraisal contract for {method_id}@{method_version}"
            ) from error
        if contract.supported_material_sha256 != material_sha256:
            raise DomainAppraisalContractError(
                "Official method material SHA-256 differs from the verified "
                "domain-appraisal contract"
            )
        return contract

    @staticmethod
    def snapshot_payload(
        contracts: tuple[DomainAppraisalContract, ...],
    ) -> dict[str, Any]:
        unique = {(item.method_id, item.method_version): item for item in contracts}
        if len(unique) != len(contracts):
            raise DomainAppraisalContractError(
                "Domain-appraisal snapshot contains duplicate methods"
            )
        entries = [
            {
                "contract_sha256": item.source_sha256,
                "contract": item.payload,
            }
            for item in sorted(
                contracts,
                key=lambda value: (value.method_id, value.method_version),
            )
        ]
        snapshot_sha256 = _sha256(_canonical_json_bytes(entries))
        return {
            "schema_version": "1.0.0",
            "snapshot_sha256": snapshot_sha256,
            "contracts": entries,
        }


def locate_default_domain_appraisal_registry() -> Path:
    candidates = [Path.cwd() / "registry" / "domain_appraisal"]
    module_path = Path(__file__).resolve()
    candidates.extend(parent / "registry" / "domain_appraisal" for parent in module_path.parents)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    candidate = resource_root() / "registry" / "domain_appraisal"
    if candidate.is_dir():
        return candidate
    raise DomainAppraisalContractError("Could not locate registry/domain_appraisal")


def _parse_contract(
    payload: Mapping[str, Any],
    source_sha256: str,
) -> DomainAppraisalContract:
    domains = payload["domains"]
    expected_domain_ids = [f"ROBINS_E_D{number}" for number in range(1, 8)]
    actual_domain_ids = [item["domain_id"] for item in domains]
    if actual_domain_ids != expected_domain_ids:
        raise DomainAppraisalContractError("ROBINS-E domain contracts must contain D1-D7 in order")
    page_ranges: list[tuple[int, int]] = []
    for domain in domains:
        start = int(domain["page_start"])
        end = int(domain["page_end"])
        if start > end:
            raise DomainAppraisalContractError(f"Invalid page range for {domain['domain_id']}")
        page_ranges.append((start, end))
        variant_ids = [item["variant_id"] for item in domain["variants"]]
        if len(variant_ids) != len(set(variant_ids)):
            raise DomainAppraisalContractError(f"Duplicate variant in {domain['domain_id']}")
        expected_prefix = domain["domain_id"][-1] + "."
        for variant in domain["variants"]:
            question_ids = variant["signalling_question_ids"]
            if any(not question_id.startswith(expected_prefix) for question_id in question_ids):
                raise DomainAppraisalContractError(
                    f"Question identity differs from {domain['domain_id']}"
                )
    if page_ranges != sorted(page_ranges) or any(
        left[1] >= right[0] for left, right in pairwise(page_ranges)
    ):
        raise DomainAppraisalContractError(
            "ROBINS-E domain page ranges overlap or are out of order"
        )
    return DomainAppraisalContract(
        contract_id=str(payload["contract_id"]),
        version=str(payload["version"]),
        method_id=str(payload["method_id"]),
        method_version=str(payload["method_version"]),
        supported_material_sha256=str(payload["supported_material_sha256"]),
        payload=dict(payload),
        source_sha256=source_sha256,
    )


def _validate_schema(payload: Any, schema_name: str) -> None:
    schema_path = _locate_schema(schema_name)
    schema = _read_json_object(schema_path)
    try:
        check_schema(schema)
        Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER).validate(payload)
    except (SchemaError, ValidationError) as error:
        raise DomainAppraisalContractError(
            f"Domain-appraisal contract failed {schema_name}: {error.message}"
        ) from error


def _locate_schema(schema_name: str) -> Path:
    candidates = [Path.cwd() / "schemas" / schema_name]
    module_path = Path(__file__).resolve()
    candidates.extend(parent / "schemas" / schema_name for parent in module_path.parents)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "schemas" / schema_name
    if candidate.is_file():
        return candidate
    raise DomainAppraisalContractError(f"Could not locate schema {schema_name}")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DomainAppraisalContractError(f"Could not read JSON object: {path}") from error
    if not isinstance(payload, dict):
        raise DomainAppraisalContractError(f"Expected JSON object: {path}")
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
