"""Versioned metadata registry for formal evidence-appraisal methods."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any

from pca_research_agent.evidence.evidence_appraisal_models import (
    AppraisalRouteProfile,
    EvidenceStudyDesign,
)
from pca_research_agent.resources import resource_root

_METHOD_ID_PATTERN = re.compile(r"^pca\.method\.[a-z0-9_]+$")
_VERSION_PATTERN = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


class MethodRegistryError(ValueError):
    """Raised when method metadata or route bindings are invalid."""


class MethodResolutionStatus(StrEnum):
    ACTIVE_METHOD_RESOLVED = "ACTIVE_METHOD_RESOLVED"
    MANUAL_METHOD_SELECTION_REQUIRED = "MANUAL_METHOD_SELECTION_REQUIRED"
    NO_METHOD_APPLICABLE = "NO_METHOD_APPLICABLE"


class MethodAssessmentUnit(StrEnum):
    SYSTEMATIC_REVIEW = "SYSTEMATIC_REVIEW"
    STUDY_RESULT = "STUDY_RESULT"


@dataclass(frozen=True, slots=True)
class MethodDescriptor:
    schema_version: str
    method_id: str
    version: str
    name: str
    route_profile: AppraisalRouteProfile
    official_version_label: str
    official_source_url: str
    official_source_verified_on: str
    citation_doi: str | None
    license: str
    redistribution_policy: str
    assessment_unit: MethodAssessmentUnit
    supported_study_designs: tuple[EvidenceStudyDesign, ...]
    requires_full_text: bool
    requires_independent_assessors: bool
    tool_content_bundled: bool
    automated_final_judgement_allowed: bool
    excluded_versions: tuple[str, ...]
    known_limitations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class MethodResolution:
    route_profile: AppraisalRouteProfile
    status: MethodResolutionStatus
    descriptor: MethodDescriptor | None
    rationale: str


@dataclass(frozen=True, slots=True)
class _RouteBinding:
    route_profile: AppraisalRouteProfile
    status: MethodResolutionStatus
    method_id: str | None
    method_version: str | None
    rationale: str


class MethodRegistry:
    """Load immutable method descriptors and resolve every route exactly once."""

    def __init__(self, registry_path: Path | None = None) -> None:
        self._path = (registry_path or locate_default_method_registry()).resolve()
        catalog_path = self._path / "routes.json"
        catalog = _read_json_object(catalog_path)
        self._registry_version, bindings = _parse_catalog(catalog, catalog_path)
        self._descriptors = _load_descriptors(self._path)
        self._bindings = _validate_bindings(bindings, self._descriptors)
        self._snapshot_sha256 = _registry_snapshot_sha256(self._path)

    @property
    def registry_version(self) -> str:
        return self._registry_version

    @property
    def snapshot_sha256(self) -> str:
        return self._snapshot_sha256

    def descriptors(self) -> tuple[MethodDescriptor, ...]:
        return tuple(
            self._descriptors[key] for key in sorted(self._descriptors)
        )

    def snapshot_payload(self) -> dict[str, Any]:
        files = []
        for item in sorted(self._path.glob("*.json")):
            content = item.read_bytes()
            payload = _read_json_object(item)
            files.append(
                {
                    "name": item.name,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "canonical_payload_sha256": hashlib.sha256(
                        _canonical_json_bytes(payload)
                    ).hexdigest(),
                    "payload": payload,
                }
            )
        return {
            "schema_version": "1.0.0",
            "registry_version": self._registry_version,
            "snapshot_sha256": self._snapshot_sha256,
            "files": files,
        }

    def resolve(self, route: AppraisalRouteProfile) -> MethodResolution:
        binding = self._bindings[route]
        descriptor = (
            self._descriptors[(binding.method_id, binding.method_version)]
            if binding.method_id is not None
            and binding.method_version is not None
            else None
        )
        return MethodResolution(
            route_profile=route,
            status=binding.status,
            descriptor=descriptor,
            rationale=binding.rationale,
        )


def locate_default_method_registry() -> Path:
    candidates = [Path.cwd() / "registry" / "methods"]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "registry" / "methods" for parent in module_path.parents
    )
    for candidate in candidates:
        if (candidate / "routes.json").is_file():
            return candidate
    candidate = resource_root() / "registry" / "methods"
    if (candidate / 'routes.json').is_file():
        return candidate
    raise MethodRegistryError("Could not locate registry/methods/routes.json")


def _load_descriptors(
    path: Path,
) -> dict[tuple[str, str], MethodDescriptor]:
    descriptors: dict[tuple[str, str], MethodDescriptor] = {}
    for descriptor_path in sorted(path.glob("*.json")):
        if descriptor_path.name == "routes.json":
            continue
        descriptor = _parse_descriptor(
            _read_json_object(descriptor_path),
            descriptor_path,
        )
        key = (descriptor.method_id, descriptor.version)
        if key in descriptors:
            raise MethodRegistryError(
                f"Duplicate method descriptor: {descriptor.method_id}@"
                f"{descriptor.version}"
            )
        descriptors[key] = descriptor
    if not descriptors:
        raise MethodRegistryError("Method Registry has no descriptors")
    return descriptors


def _parse_descriptor(payload: dict[str, Any], path: Path) -> MethodDescriptor:
    expected = {
        "schema_version",
        "method_id",
        "version",
        "name",
        "route_profile",
        "official_version_label",
        "official_source_url",
        "official_source_verified_on",
        "citation_doi",
        "license",
        "redistribution_policy",
        "assessment_unit",
        "supported_study_designs",
        "requires_full_text",
        "requires_independent_assessors",
        "tool_content_bundled",
        "automated_final_judgement_allowed",
        "excluded_versions",
        "known_limitations",
    }
    _require_exact_fields(payload, expected, path)
    method_id = _required_string(payload, "method_id", path)
    version = _required_string(payload, "version", path)
    source_url = _required_string(payload, "official_source_url", path)
    verified_on = _required_string(
        payload,
        "official_source_verified_on",
        path,
    )
    if not _METHOD_ID_PATTERN.fullmatch(method_id):
        raise MethodRegistryError(f"Invalid method_id in {path}")
    if not _VERSION_PATTERN.fullmatch(version):
        raise MethodRegistryError(f"Invalid method version in {path}")
    if not source_url.startswith("https://"):
        raise MethodRegistryError(f"Method source must use HTTPS in {path}")
    try:
        date.fromisoformat(verified_on)
        route = AppraisalRouteProfile(
            _required_string(payload, "route_profile", path)
        )
        unit = MethodAssessmentUnit(
            _required_string(payload, "assessment_unit", path)
        )
        designs = tuple(
            EvidenceStudyDesign(item)
            for item in _string_list(
                payload,
                "supported_study_designs",
                path,
                allow_empty=False,
            )
        )
    except ValueError as error:
        raise MethodRegistryError(f"Invalid method enum or date in {path}") from error
    citation_doi = payload["citation_doi"]
    if citation_doi is not None and (
        not isinstance(citation_doi, str)
        or not citation_doi.strip()
        or not citation_doi.lower().startswith("10.")
    ):
        raise MethodRegistryError(f"Invalid citation_doi in {path}")
    descriptor = MethodDescriptor(
        schema_version=_required_string(payload, "schema_version", path),
        method_id=method_id,
        version=version,
        name=_required_string(payload, "name", path),
        route_profile=route,
        official_version_label=_required_string(
            payload,
            "official_version_label",
            path,
        ),
        official_source_url=source_url,
        official_source_verified_on=verified_on,
        citation_doi=citation_doi.strip() if citation_doi is not None else None,
        license=_required_string(payload, "license", path),
        redistribution_policy=_required_string(
            payload,
            "redistribution_policy",
            path,
        ),
        assessment_unit=unit,
        supported_study_designs=designs,
        requires_full_text=_required_bool(
            payload,
            "requires_full_text",
            path,
        ),
        requires_independent_assessors=_required_bool(
            payload,
            "requires_independent_assessors",
            path,
        ),
        tool_content_bundled=_required_bool(
            payload,
            "tool_content_bundled",
            path,
        ),
        automated_final_judgement_allowed=_required_bool(
            payload,
            "automated_final_judgement_allowed",
            path,
        ),
        excluded_versions=tuple(
            _string_list(payload, "excluded_versions", path)
        ),
        known_limitations=tuple(
            _string_list(
                payload,
                "known_limitations",
                path,
                allow_empty=False,
            )
        ),
    )
    if (
        descriptor.schema_version != "1.0.0"
        or not descriptor.requires_full_text
        or descriptor.tool_content_bundled
        or descriptor.automated_final_judgement_allowed
    ):
        raise MethodRegistryError(
            f"Method Descriptor violates metadata-only policy in {path}"
        )
    return descriptor


def _parse_catalog(
    payload: dict[str, Any],
    path: Path,
) -> tuple[str, tuple[_RouteBinding, ...]]:
    _require_exact_fields(
        payload,
        {"schema_version", "registry_version", "bindings"},
        path,
    )
    if _required_string(payload, "schema_version", path) != "1.0.0":
        raise MethodRegistryError(f"Unsupported route catalog schema in {path}")
    version = _required_string(payload, "registry_version", path)
    if not _VERSION_PATTERN.fullmatch(version):
        raise MethodRegistryError(f"Invalid method registry version in {path}")
    raw_bindings = payload["bindings"]
    if not isinstance(raw_bindings, list) or not raw_bindings:
        raise MethodRegistryError(f"bindings must be a non-empty list in {path}")
    bindings: list[_RouteBinding] = []
    for item in raw_bindings:
        if not isinstance(item, dict):
            raise MethodRegistryError(f"Each route binding must be an object in {path}")
        _require_exact_fields(
            item,
            {
                "route_profile",
                "status",
                "method_id",
                "method_version",
                "rationale",
            },
            path,
        )
        try:
            route = AppraisalRouteProfile(
                _required_string(item, "route_profile", path)
            )
            status = MethodResolutionStatus(
                _required_string(item, "status", path)
            )
        except ValueError as error:
            raise MethodRegistryError(f"Invalid route binding enum in {path}") from error
        method_id = _optional_string(item["method_id"], "method_id", path)
        method_version = _optional_string(
            item["method_version"],
            "method_version",
            path,
        )
        bindings.append(
            _RouteBinding(
                route_profile=route,
                status=status,
                method_id=method_id,
                method_version=method_version,
                rationale=_required_string(item, "rationale", path),
            )
        )
    return version, tuple(bindings)


def _validate_bindings(
    bindings: tuple[_RouteBinding, ...],
    descriptors: dict[tuple[str, str], MethodDescriptor],
) -> dict[AppraisalRouteProfile, _RouteBinding]:
    result: dict[AppraisalRouteProfile, _RouteBinding] = {}
    referenced: set[tuple[str, str]] = set()
    for binding in bindings:
        if binding.route_profile in result:
            raise MethodRegistryError(
                f"Duplicate route binding: {binding.route_profile.value}"
            )
        has_method = (
            binding.method_id is not None
            and binding.method_version is not None
        )
        if binding.status is MethodResolutionStatus.ACTIVE_METHOD_RESOLVED:
            if not has_method:
                raise MethodRegistryError(
                    f"Active route {binding.route_profile.value} lacks method"
                )
            key = (binding.method_id, binding.method_version)
            descriptor = descriptors.get(key)
            if descriptor is None:
                raise MethodRegistryError(
                    f"Route {binding.route_profile.value} references unknown method"
                )
            if descriptor.route_profile is not binding.route_profile:
                raise MethodRegistryError(
                    f"Method route differs for {binding.route_profile.value}"
                )
            referenced.add(key)
        elif has_method or binding.method_id is not None or binding.method_version is not None:
            raise MethodRegistryError(
                f"Unresolved route {binding.route_profile.value} cannot bind a method"
            )
        if (
            binding.route_profile is AppraisalRouteProfile.NOT_ASSESSABLE
            and binding.status
            is not MethodResolutionStatus.NO_METHOD_APPLICABLE
        ):
            raise MethodRegistryError("NOT_ASSESSABLE must have no method")
        if (
            binding.status is MethodResolutionStatus.NO_METHOD_APPLICABLE
            and binding.route_profile is not AppraisalRouteProfile.NOT_ASSESSABLE
        ):
            raise MethodRegistryError(
                "Only NOT_ASSESSABLE may use NO_METHOD_APPLICABLE"
            )
        result[binding.route_profile] = binding
    if set(result) != set(AppraisalRouteProfile):
        missing = sorted(
            item.value for item in set(AppraisalRouteProfile) - set(result)
        )
        raise MethodRegistryError(f"Method routes are not fully covered: {missing}")
    if referenced != set(descriptors):
        raise MethodRegistryError("Every Method Descriptor must have one active binding")
    return result


def _registry_snapshot_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(path.glob("*.json")):
        digest.update(item.name.encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(item.read_bytes()).hexdigest().encode())
        digest.update(b"\0")
    return digest.hexdigest()


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MethodRegistryError(f"Cannot read method registry file {path}") from error
    if not isinstance(payload, dict):
        raise MethodRegistryError(f"Method registry file must contain an object: {path}")
    return payload


def _require_exact_fields(
    payload: dict[str, Any],
    expected: set[str],
    path: Path,
) -> None:
    if set(payload) != expected:
        raise MethodRegistryError(f"Fields do not match method schema in {path}")


def _required_string(payload: dict[str, Any], field: str, path: Path) -> str:
    value = payload[field]
    if not isinstance(value, str) or not value.strip():
        raise MethodRegistryError(f"{field} must be a non-empty string in {path}")
    return value.strip()


def _optional_string(value: Any, field: str, path: Path) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise MethodRegistryError(f"{field} must be null or non-empty in {path}")
    return value.strip()


def _required_bool(payload: dict[str, Any], field: str, path: Path) -> bool:
    value = payload[field]
    if not isinstance(value, bool):
        raise MethodRegistryError(f"{field} must be boolean in {path}")
    return value


def _string_list(
    payload: dict[str, Any],
    field: str,
    path: Path,
    *,
    allow_empty: bool = True,
) -> list[str]:
    value = payload[field]
    if (
        not isinstance(value, list)
        or any(not isinstance(item, str) or not item.strip() for item in value)
        or (not allow_empty and not value)
    ):
        raise MethodRegistryError(f"{field} must be a valid string list in {path}")
    normalized = [item.strip() for item in value]
    if len(normalized) != len(set(normalized)):
        raise MethodRegistryError(f"{field} must not contain duplicates in {path}")
    return normalized
