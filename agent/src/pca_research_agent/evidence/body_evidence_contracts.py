"""Versioned contracts for body-of-evidence assembly (E2d0)."""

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

_TARGET_FIELDS = (
    "target_population",
    "exposure",
    "comparator",
    "outcome",
    "time_horizon",
    "effect_interpretation_threshold",
)
_APPLICABILITY_DIMENSIONS = (
    "POPULATION",
    "EXPOSURE",
    "COMPARATOR",
    "OUTCOME",
    "TIME_HORIZON",
    "EFFECT_MEASURE",
)
_SYNTHESIS_MODES = (
    "META_ANALYSIS_CANDIDATE",
    "STRUCTURED_TABULATION",
    "NO_SYNTHESIS",
)
_REVIEW_DIMENSIONS = (
    "SOURCE_BATCH_COMPLETENESS",
    "SYNTHESIS_TARGET_ALIGNMENT",
    "EFFECT_EXTRACTION_ACCURACY",
    "NUMERIC_COHERENCE",
    "APPLICABILITY_MAPPING",
    "SYNTHESIS_METHOD_SUITABILITY",
    "NO_SIGNIFICANCE_VOTE_COUNTING",
    "CONCLUSION_BOUNDARY",
)


class BodyEvidenceContractError(RuntimeError):
    """Raised when an E2d0 contract is absent or inconsistent."""


@dataclass(frozen=True, slots=True)
class BodyEvidenceAssemblyContract:
    contract_id: str
    version: str
    source_capability_id: str
    source_capability_version: str
    payload: dict[str, Any]
    source_sha256: str


class BodyEvidenceContractRegistry:
    """Load metadata-only E2d0 assembly contracts."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = (
            directory or locate_default_body_evidence_registry()
        ).expanduser().resolve()
        if not self._directory.is_dir():
            raise BodyEvidenceContractError(
                "Body-evidence contract directory does not exist"
            )
        contracts: dict[
            tuple[str, str], BodyEvidenceAssemblyContract
        ] = {}
        for path in sorted(self._directory.glob("*.json")):
            content = path.read_bytes()
            if not content:
                raise BodyEvidenceContractError(
                    f"Body-evidence contract is empty: {path.name}"
                )
            payload = _read_json_object(path)
            _validate_schema(
                payload,
                "body_evidence_assembly_contract.schema.json",
            )
            contract = _parse_contract(payload, _sha256(content))
            key = (
                contract.source_capability_id,
                contract.source_capability_version,
            )
            if key in contracts:
                raise BodyEvidenceContractError(
                    "Duplicate body-evidence contract for "
                    f"{key[0]}@{key[1]}"
                )
            contracts[key] = contract
        if not contracts:
            raise BodyEvidenceContractError(
                "Body-evidence contract registry is empty"
            )
        self._contracts = contracts

    def contract(
        self,
        source_capability_id: str,
        source_capability_version: str,
    ) -> BodyEvidenceAssemblyContract:
        try:
            return self._contracts[
                (source_capability_id, source_capability_version)
            ]
        except KeyError as error:
            raise BodyEvidenceContractError(
                "No body-evidence assembly contract for "
                f"{source_capability_id}@{source_capability_version}"
            ) from error

    @staticmethod
    def snapshot_payload(
        contract: BodyEvidenceAssemblyContract,
    ) -> dict[str, Any]:
        entry = {
            "contract_sha256": contract.source_sha256,
            "contract": contract.payload,
        }
        return {
            "schema_version": "1.0.0",
            "snapshot_sha256": _sha256(_canonical_json_bytes(entry)),
            "entry": entry,
        }


def locate_default_body_evidence_registry() -> Path:
    candidates = [Path.cwd() / "registry" / "body_evidence"]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "registry" / "body_evidence"
        for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    candidate = resource_root() / "registry" / "body_evidence"
    if candidate.is_dir():
        return candidate
    raise BodyEvidenceContractError(
        "Could not locate registry/body_evidence"
    )


def validate_contract_snapshot(
    snapshot: Mapping[str, Any],
) -> dict[str, Any]:
    if set(snapshot) != {
        "schema_version",
        "snapshot_sha256",
        "entry",
    } or snapshot.get("schema_version") != "1.0.0":
        raise BodyEvidenceContractError(
            "Body-evidence contract snapshot fields are invalid"
        )
    entry = snapshot["entry"]
    if not isinstance(entry, Mapping) or set(entry) != {
        "contract_sha256",
        "contract",
    }:
        raise BodyEvidenceContractError(
            "Body-evidence contract snapshot entry is invalid"
        )
    contract = entry["contract"]
    if not isinstance(contract, Mapping):
        raise BodyEvidenceContractError(
            "Body-evidence contract snapshot lacks a contract"
        )
    _validate_schema(
        contract,
        "body_evidence_assembly_contract.schema.json",
    )
    contract_payload = dict(contract)
    _parse_contract(
        contract_payload,
        str(entry["contract_sha256"]),
    )
    expected = _sha256(_canonical_json_bytes(dict(entry)))
    if snapshot["snapshot_sha256"] != expected:
        raise BodyEvidenceContractError(
            "Body-evidence contract snapshot SHA-256 is invalid"
        )
    return contract_payload


def _parse_contract(
    payload: Mapping[str, Any],
    source_sha256: str,
) -> BodyEvidenceAssemblyContract:
    if tuple(payload["required_synthesis_target_fields"]) != _TARGET_FIELDS:
        raise BodyEvidenceContractError(
            "Body-evidence synthesis target fields are invalid"
        )
    if tuple(payload["applicability_dimensions"]) != (
        _APPLICABILITY_DIMENSIONS
    ):
        raise BodyEvidenceContractError(
            "Body-evidence applicability dimensions are invalid"
        )
    if tuple(payload["synthesis_modes"]) != _SYNTHESIS_MODES:
        raise BodyEvidenceContractError(
            "Body-evidence synthesis modes are invalid"
        )
    if tuple(payload["review_dimensions"]) != _REVIEW_DIMENSIONS:
        raise BodyEvidenceContractError(
            "Body-evidence review dimensions are invalid"
        )
    measures = payload["effect_measures"]
    measure_ids = [item["measure"] for item in measures]
    if len(measure_ids) != len(set(measure_ids)) or "OTHER" not in measure_ids:
        raise BodyEvidenceContractError(
            "Body-evidence effect measures are invalid"
        )
    for item in measures:
        if item["scale"] == "RATIO" and item["null_value"] != 1:
            raise BodyEvidenceContractError(
                "Ratio effect measures require null value 1"
            )
        if item["scale"] in {"DIFFERENCE", "CORRELATION"} and (
            item["null_value"] != 0
        ):
            raise BodyEvidenceContractError(
                "Difference and correlation measures require null value 0"
            )
        if item["scale"] == "OTHER" and item["null_value"] is not None:
            raise BodyEvidenceContractError(
                "OTHER effect measure requires a null null_value"
            )
    return BodyEvidenceAssemblyContract(
        contract_id=str(payload["contract_id"]),
        version=str(payload["version"]),
        source_capability_id=str(payload["source_capability_id"]),
        source_capability_version=str(
            payload["source_capability_version"]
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
        raise BodyEvidenceContractError(
            f"Body-evidence contract failed {schema_name}: "
            f"{error.message}"
        ) from error


def _locate_schema(schema_name: str) -> Path:
    candidates = [Path.cwd() / "schemas" / schema_name]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "schemas" / schema_name
        for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "schemas" / schema_name
    if candidate.is_file():
        return candidate
    raise BodyEvidenceContractError(
        f"Could not locate schema {schema_name}"
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BodyEvidenceContractError(
            f"Could not read JSON object: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise BodyEvidenceContractError(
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
