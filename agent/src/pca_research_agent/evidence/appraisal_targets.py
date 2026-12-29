"""Versioned contracts for defining a result-specific appraisal target."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from pca_research_agent.resources import resource_root

_METHOD_ID_PATTERN = re.compile(r"^pca\.method\.[a-z0-9_]+$")
_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

RESULT_PROFILE_FIELDS = (
    "unique_result",
    "result_location",
    "outcome_analyzed",
    "participants_analyzed",
    "exposure_measure",
    "exposure_time_handling",
    "analysis_relationship",
)
CAUSAL_EFFECT_TARGET_FIELDS = (
    "target_population",
    "causal_exposure",
    "exposure_window",
    "exposure_summary",
    "target_outcome",
    "target_contrast",
)


class AppraisalTargetContractError(RuntimeError):
    """Raised when an appraisal-target contract is missing or inconsistent."""


@dataclass(frozen=True, slots=True)
class AppraisalTargetContract:
    target_contract_id: str
    version: str
    method_id: str
    method_version: str
    supported_material_sha256: str
    result_profile_fields: tuple[str, ...]
    causal_effect_fields: tuple[str, ...]
    required_ready_fields: tuple[str, ...]
    automated_final_judgement_allowed: bool
    payload: dict[str, Any]
    source_name: str
    raw_sha256: str
    canonical_payload_sha256: str


class AppraisalTargetContractRegistry:
    """Load local target contracts and bind them to exact official bytes."""

    def __init__(self, directory: Path | None = None) -> None:
        self._directory = (
            (directory or locate_default_appraisal_target_registry()).expanduser().resolve()
        )
        if not self._directory.is_dir():
            raise AppraisalTargetContractError(
                f"Appraisal Target Registry is missing: {self._directory}"
            )
        self._contracts: dict[tuple[str, str], AppraisalTargetContract] = {}
        for path in sorted(self._directory.glob("*.json")):
            payload = _read_json_object(path)
            _validate_schema(payload, "appraisal_target_contract.schema.json")
            contract = _parse_contract(path, payload)
            key = (contract.method_id, contract.method_version)
            if key in self._contracts:
                raise AppraisalTargetContractError(
                    "Duplicate Appraisal Target Contract for "
                    f"{contract.method_id}@{contract.method_version}"
                )
            self._contracts[key] = contract
        if not self._contracts:
            raise AppraisalTargetContractError("Appraisal Target Registry has no JSON contracts")

    def contract(
        self,
        method_id: str,
        method_version: str,
        material_sha256: str,
    ) -> AppraisalTargetContract:
        try:
            contract = self._contracts[(method_id, method_version)]
        except KeyError as error:
            raise AppraisalTargetContractError(
                f"No Appraisal Target Contract for {method_id}@{method_version}"
            ) from error
        if contract.supported_material_sha256 != material_sha256:
            raise AppraisalTargetContractError(
                "Official method material bytes differ from the verified "
                f"Appraisal Target Contract for {method_id}@{method_version}"
            )
        return contract

    def snapshot_payload(
        self,
        contracts: tuple[AppraisalTargetContract, ...],
    ) -> dict[str, Any]:
        unique = {(item.method_id, item.method_version): item for item in contracts}
        ordered = tuple(unique[key] for key in sorted(unique))
        aggregate = hashlib.sha256()
        files: list[dict[str, Any]] = []
        for item in ordered:
            aggregate.update(item.source_name.encode())
            aggregate.update(b"\0")
            aggregate.update(item.raw_sha256.encode())
            aggregate.update(b"\0")
            files.append(
                {
                    "name": item.source_name,
                    "sha256": item.raw_sha256,
                    "canonical_payload_sha256": (item.canonical_payload_sha256),
                    "payload": item.payload,
                }
            )
        return {
            "schema_version": "1.0.0",
            "snapshot_sha256": aggregate.hexdigest(),
            "files": files,
        }


def locate_default_appraisal_target_registry() -> Path:
    candidates = [Path.cwd() / "registry" / "appraisal_targets"]
    module_path = Path(__file__).resolve()
    candidates.extend(parent / "registry" / "appraisal_targets" for parent in module_path.parents)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    candidate = resource_root() / "registry" / "appraisal_targets"
    if candidate.is_dir():
        return candidate
    raise AppraisalTargetContractError("Could not locate registry/appraisal_targets")


def _parse_contract(
    path: Path,
    payload: dict[str, Any],
) -> AppraisalTargetContract:
    result_fields = tuple(payload["result_profile_fields"])
    target_fields = tuple(payload["causal_effect_fields"])
    required = tuple(payload["required_ready_fields"])
    if (
        not _METHOD_ID_PATTERN.fullmatch(payload["method_id"])
        or not _VERSION_PATTERN.fullmatch(payload["method_version"])
        or not _VERSION_PATTERN.fullmatch(payload["version"])
        or not _SHA256_PATTERN.fullmatch(payload["supported_material_sha256"])
        or result_fields != RESULT_PROFILE_FIELDS
        or target_fields != CAUSAL_EFFECT_TARGET_FIELDS
        or set(result_fields) & set(target_fields)
        or set(required) != (set(result_fields) | set(target_fields)) - {"result_location"}
        or payload["automated_final_judgement_allowed"] is not False
    ):
        raise AppraisalTargetContractError(
            f"Appraisal Target Contract semantics are invalid: {path.name}"
        )
    content = path.read_bytes()
    return AppraisalTargetContract(
        target_contract_id=payload["target_contract_id"],
        version=payload["version"],
        method_id=payload["method_id"],
        method_version=payload["method_version"],
        supported_material_sha256=payload["supported_material_sha256"],
        result_profile_fields=result_fields,
        causal_effect_fields=target_fields,
        required_ready_fields=required,
        automated_final_judgement_allowed=False,
        payload=payload,
        source_name=path.name,
        raw_sha256=_sha256(content),
        canonical_payload_sha256=_sha256(_canonical_json_bytes(payload)),
    )


def _validate_schema(payload: Any, schema_name: str) -> None:
    schema_path = _locate_schema(schema_name)
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(
            schema,
            format_checker=jsonschema.FormatChecker(),
        ).validate(payload)
    except (OSError, json.JSONDecodeError, jsonschema.ValidationError) as error:
        raise AppraisalTargetContractError(f"Invalid {schema_name}: {error}") from error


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
    raise AppraisalTargetContractError(f"Missing schema: {schema_name}")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AppraisalTargetContractError(
            f"Cannot read Appraisal Target Contract: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise AppraisalTargetContractError("Appraisal Target Contract must be a JSON object")
    return payload


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
