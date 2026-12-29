"""Load and validate capability classes and executable descriptors."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pca_research_agent.capabilities.models import (
    CapabilityClassDescriptor,
    CapabilityClassImplementationStatus,
    CapabilityContextConstraint,
    CapabilityContextStatusRequirement,
    CapabilityDescriptor,
    CapabilityMaturity,
    CapabilitySelectionPolicy,
    CapabilitySelectionSubjectScope,
    DistributionMode,
    ExecutionMode,
)
from pca_research_agent.decomposition.playbooks import PlaybookRegistry
from pca_research_agent.decomposition.playbooks import (
    locate_default_registry as locate_default_playbook_registry,
)
from pca_research_agent.resources import resource_root


class CapabilityRegistryError(ValueError):
    """Raised when capability registry content violates its contract."""


class CapabilityRegistry:
    def __init__(
        self,
        registry_path: Path | None = None,
        *,
        playbook_registry_path: Path | None = None,
        selection_policy_registry_path: Path | None = None,
    ) -> None:
        self._path = registry_path or locate_default_capability_registry()
        self._registry_sha256 = _json_directory_sha256(self._path)
        self._classes, self._registry_version = _load_class_catalog(self._path / "classes.json")
        self._capabilities = _load_capabilities(self._path, self._classes)
        self._selection_policy_path = selection_policy_registry_path or (
            locate_default_selection_policy_registry()
            if registry_path is None
            else self._path.parent / "capability_policies" / "selection.json"
        )
        self._playbook_registry_path = (
            playbook_registry_path or locate_default_playbook_registry()
        )
        self._playbook_registry_sha256 = _json_directory_sha256(
            self._playbook_registry_path
        )
        (
            self._selection_policies,
            self._unconstrained_capabilities,
            self._selection_policy_registry_sha256,
        ) = _load_selection_policies(
            self._selection_policy_path,
            registry_version=self._registry_version,
            capabilities=self._capabilities,
        )
        self._validate_class_implementation_status()
        requested_classes = self._validate_playbook_coverage(
            self._playbook_registry_path
        )
        self._validate_selection_policy_coverage(requested_classes)

    @property
    def registry_version(self) -> str:
        return self._registry_version

    @property
    def registry_sha256(self) -> str:
        return self._registry_sha256

    @property
    def selection_policy_registry_sha256(self) -> str:
        return self._selection_policy_registry_sha256

    @property
    def registry_path(self) -> Path:
        return self._path

    @property
    def selection_policy_registry_path(self) -> Path:
        return self._selection_policy_path

    @property
    def playbook_registry_path(self) -> Path:
        return self._playbook_registry_path

    @property
    def playbook_registry_sha256(self) -> str:
        return self._playbook_registry_sha256

    def classes(self) -> tuple[CapabilityClassDescriptor, ...]:
        return tuple(self._classes[key] for key in sorted(self._classes))

    def capabilities(self) -> tuple[CapabilityDescriptor, ...]:
        return tuple(self._capabilities[key] for key in sorted(self._capabilities))

    def get_class(self, class_id: str) -> CapabilityClassDescriptor:
        try:
            return self._classes[class_id]
        except KeyError as error:
            raise CapabilityRegistryError(f"Unknown capability class: {class_id}") from error

    def find_by_class(self, class_id: str) -> tuple[CapabilityDescriptor, ...]:
        self.get_class(class_id)
        return tuple(
            capability
            for capability in self.capabilities()
            if capability.capability_class == class_id
        )

    def selection_policy_for(
        self,
        capability_id: str,
        version: str,
    ) -> CapabilitySelectionPolicy | None:
        return self._selection_policies.get((capability_id, version))

    def _validate_class_implementation_status(self) -> None:
        for class_id, descriptor in self._classes.items():
            implementations = [
                item
                for item in self._capabilities.values()
                if item.capability_class == class_id
                and item.maturity is not CapabilityMaturity.DEPRECATED
            ]
            expected = (
                CapabilityClassImplementationStatus.REGISTERED_IMPLEMENTATION
                if implementations
                else CapabilityClassImplementationStatus.NO_REGISTERED_IMPLEMENTATION
            )
            if descriptor.implementation_status is not expected:
                raise CapabilityRegistryError(
                    f"Capability class {class_id} declares "
                    f"{descriptor.implementation_status.value} but expected {expected.value}"
                )

    def _validate_playbook_coverage(
        self,
        playbook_registry_path: Path | None,
    ) -> set[str]:
        registry = PlaybookRegistry(playbook_registry_path or locate_default_playbook_registry())
        requested = {
            capability_class
            for playbook in registry.all()
            for axis in playbook.axes
            for capability_class in axis.candidate_capability_classes
        }
        missing = requested - set(self._classes)
        if missing:
            raise CapabilityRegistryError(
                f"Playbooks reference unregistered capability classes: {sorted(missing)}"
            )
        return requested

    def _validate_selection_policy_coverage(self, requested_classes: set[str]) -> None:
        missing = sorted(
            f"{descriptor.capability_id}@{descriptor.version}"
            for descriptor in self._capabilities.values()
            if descriptor.capability_class in requested_classes
            and descriptor.maturity is not CapabilityMaturity.DEPRECATED
            and (descriptor.capability_id, descriptor.version) not in self._selection_policies
            and (descriptor.capability_id, descriptor.version)
            not in self._unconstrained_capabilities
        )
        if missing:
            raise CapabilityRegistryError(
                "Every Playbook-facing Capability version requires either an explicit "
                f"selection policy or an unconstrained declaration: {missing}"
            )


def locate_default_capability_registry() -> Path:
    candidates = [Path.cwd() / "registry" / "capabilities"]
    module_path = Path(__file__).resolve()
    candidates.extend(parent / "registry" / "capabilities" for parent in module_path.parents)
    for candidate in candidates:
        if (candidate / "classes.json").is_file():
            return candidate
    candidate = resource_root() / "registry" / "capabilities"
    if (candidate / "classes.json").is_file():
        return candidate
    raise CapabilityRegistryError("Could not locate registry/capabilities/classes.json")


def locate_default_selection_policy_registry() -> Path:
    candidates = [
        Path.cwd() / "registry" / "capability_policies" / "selection.json"
    ]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "registry" / "capability_policies" / "selection.json"
        for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "registry" / "capability_policies" / "selection.json"
    if candidate.is_file():
        return candidate
    raise CapabilityRegistryError(
        "Could not locate registry/capability_policies/selection.json"
    )


def _load_class_catalog(
    path: Path,
) -> tuple[dict[str, CapabilityClassDescriptor], str]:
    payload = _read_json_object(path)
    if payload.get("schema_version") != "1.0.0":
        raise CapabilityRegistryError(f"Unsupported class catalog schema in {path}")
    registry_version = _required_string(payload, "registry_version", path)
    items = payload.get("classes")
    if not _is_sequence(items) or not items:
        raise CapabilityRegistryError(f"classes must be a non-empty list in {path}")
    result: dict[str, CapabilityClassDescriptor] = {}
    for item in items:
        if not isinstance(item, Mapping):
            raise CapabilityRegistryError(f"Each class must be an object in {path}")
        class_id = _required_string(item, "class_id", path)
        if class_id in result:
            raise CapabilityRegistryError(f"Duplicate capability class {class_id}")
        try:
            status = CapabilityClassImplementationStatus(
                _required_string(item, "implementation_status", path)
            )
        except ValueError as error:
            raise CapabilityRegistryError(
                f"Invalid implementation status for {class_id}"
            ) from error
        result[class_id] = CapabilityClassDescriptor(
            class_id=class_id,
            title=_required_string(item, "title", path),
            domain=_required_string(item, "domain", path),
            description=_required_string(item, "description", path),
            implementation_status=status,
        )
    return result, registry_version


def _load_capabilities(
    path: Path,
    classes: Mapping[str, CapabilityClassDescriptor],
) -> dict[tuple[str, str], CapabilityDescriptor]:
    result: dict[tuple[str, str], CapabilityDescriptor] = {}
    for descriptor_path in sorted(path.glob("*.json")):
        if descriptor_path.name == "classes.json":
            continue
        descriptor = _parse_capability(_read_json_object(descriptor_path), descriptor_path)
        key = (descriptor.capability_id, descriptor.version)
        if key in result:
            raise CapabilityRegistryError(
                "Duplicate capability version: "
                f"{descriptor.capability_id}@{descriptor.version}"
            )
        if descriptor.capability_class not in classes:
            raise CapabilityRegistryError(
                f"Capability {descriptor.capability_id} uses unknown class "
                f"{descriptor.capability_class}"
            )
        result[key] = descriptor
    return result


_CONTEXT_FIELDS = frozenset(
    {
        "disease",
        "disease_stage",
        "subtype",
        "specimen_site",
        "treatment_context",
        "species_model",
        "comparator",
        "clinical_endpoint",
        "time_origin",
        "analysis_unit",
        "data_modality",
        "biological_compartment",
    }
)


def _load_selection_policies(
    path: Path,
    *,
    registry_version: str,
    capabilities: Mapping[tuple[str, str], CapabilityDescriptor],
) -> tuple[
    dict[tuple[str, str], CapabilitySelectionPolicy],
    frozenset[tuple[str, str]],
    str,
]:
    payload = _read_json_object(path)
    if set(payload) != {
        "schema_version",
        "registry_version",
        "unconstrained_capabilities",
        "policies",
    }:
        raise CapabilityRegistryError(
            f"Selection policy Registry has unexpected fields in {path}"
        )
    if payload.get("schema_version") != "1.0.0":
        raise CapabilityRegistryError(f"Unsupported selection policy schema in {path}")
    if payload.get("registry_version") != registry_version:
        raise CapabilityRegistryError(
            "Selection policy Registry version does not match Capability catalog"
        )
    items = payload.get("policies")
    if not _is_sequence(items):
        raise CapabilityRegistryError(f"policies must be a list in {path}")

    unconstrained_raw = payload.get("unconstrained_capabilities")
    if not _is_sequence(unconstrained_raw):
        raise CapabilityRegistryError(
            f"unconstrained_capabilities must be a list in {path}"
        )
    unconstrained: set[tuple[str, str]] = set()
    for item in unconstrained_raw:
        if not isinstance(item, Mapping) or set(item) != {
            "capability_id",
            "version",
            "reason",
        }:
            raise CapabilityRegistryError(
                f"Each unconstrained declaration must contain the exact v1 fields in {path}"
            )
        capability_id = _required_string(item, "capability_id", path)
        version = _required_string(item, "version", path)
        _required_string(item, "reason", path)
        key = (capability_id, version)
        if key in unconstrained:
            raise CapabilityRegistryError(
                f"Duplicate unconstrained declaration: {capability_id}@{version}"
            )
        descriptor = capabilities.get(key)
        if descriptor is None:
            raise CapabilityRegistryError(
                "Unconstrained declaration references an unknown Capability version: "
                f"{capability_id}@{version}"
            )
        if "*" not in descriptor.supported_subject_types or "*" not in (
            descriptor.supported_question_types
        ):
            raise CapabilityRegistryError(
                "Only subject- and question-wildcard Capabilities may be declared "
                f"unconstrained: {capability_id}@{version}"
            )
        unconstrained.add(key)

    result: dict[tuple[str, str], CapabilitySelectionPolicy] = {}
    for item in items:
        if not isinstance(item, Mapping) or set(item) != {
            "capability_id",
            "version",
            "required_all_subjects",
            "subject_match_scope",
            "required_context",
        }:
            raise CapabilityRegistryError(
                f"Each selection policy must contain the exact v1 fields in {path}"
            )
        capability_id = _required_string(item, "capability_id", path)
        version = _required_string(item, "version", path)
        key = (capability_id, version)
        if key in result:
            raise CapabilityRegistryError(
                f"Duplicate selection policy: {capability_id}@{version}"
            )
        if key not in capabilities:
            raise CapabilityRegistryError(
                "Selection policy references an unknown Capability version: "
                f"{capability_id}@{version}"
            )
        subjects = _string_tuple(
            item.get("required_all_subjects"),
            "required_all_subjects",
            path,
        )
        if not subjects or len({value.casefold() for value in subjects}) != len(subjects):
            raise CapabilityRegistryError(
                f"Invalid required subjects in policy {capability_id}@{version}"
            )
        try:
            subject_scope = CapabilitySelectionSubjectScope(
                _required_string(item, "subject_match_scope", path)
            )
        except ValueError as error:
            raise CapabilityRegistryError(
                f"Invalid subject_match_scope for {capability_id}@{version}"
            ) from error
        context_raw = item.get("required_context")
        if not _is_sequence(context_raw):
            raise CapabilityRegistryError(f"required_context must be a list in {path}")
        constraints: list[CapabilityContextConstraint] = []
        seen_fields: set[str] = set()
        for constraint in context_raw:
            if not isinstance(constraint, Mapping) or set(constraint) != {
                "field",
                "allowed_values",
                "required_status",
            }:
                raise CapabilityRegistryError(
                    f"Invalid context constraint for {capability_id}@{version}"
                )
            field = _required_string(constraint, "field", path)
            if field not in _CONTEXT_FIELDS or field in seen_fields:
                raise CapabilityRegistryError(
                    f"Invalid or duplicate context field {field} for "
                    f"{capability_id}@{version}"
                )
            seen_fields.add(field)
            allowed_values = _string_tuple(
                constraint.get("allowed_values"),
                "allowed_values",
                path,
            )
            if not allowed_values or len(
                {value.casefold() for value in allowed_values}
            ) != len(allowed_values):
                raise CapabilityRegistryError(
                    f"Invalid allowed_values for {capability_id}@{version}/{field}"
                )
            try:
                required_status = CapabilityContextStatusRequirement(
                    _required_string(constraint, "required_status", path)
                )
            except ValueError as error:
                raise CapabilityRegistryError(
                    f"Invalid required_status for {capability_id}@{version}/{field}"
                ) from error
            constraints.append(
                CapabilityContextConstraint(
                    field=field,
                    allowed_values=allowed_values,
                    required_status=required_status,
                )
            )
        result[key] = CapabilitySelectionPolicy(
            capability_id=capability_id,
            version=version,
            required_all_subjects=subjects,
            subject_match_scope=subject_scope,
            required_context=tuple(constraints),
        )
    overlap = set(result).intersection(unconstrained)
    if overlap:
        raise CapabilityRegistryError(
            "A Capability version cannot be both constrained and unconstrained: "
            f"{sorted(f'{capability_id}@{version}' for capability_id, version in overlap)}"
        )
    canonical = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return result, frozenset(unconstrained), hashlib.sha256(canonical).hexdigest()


def _parse_capability(payload: Mapping[str, Any], path: Path) -> CapabilityDescriptor:
    if payload.get("schema_version") != "1.0.0":
        raise CapabilityRegistryError(f"Unsupported capability schema in {path}")
    capability_id = _required_string(payload, "capability_id", path)
    try:
        maturity = CapabilityMaturity(_required_string(payload, "maturity", path))
        distribution = DistributionMode(_required_string(payload, "distribution_mode", path))
        execution = ExecutionMode(_required_string(payload, "execution_mode", path))
    except ValueError as error:
        raise CapabilityRegistryError(
            f"Invalid enum value for capability {capability_id}"
        ) from error
    adapter = _optional_string(payload.get("adapter"))
    workflow = _optional_string(payload.get("workflow"))
    validators = _string_tuple(payload.get("validator_ids", ()), "validator_ids", path)
    test_evidence = _string_tuple(
        payload.get("test_evidence", ()),
        "test_evidence",
        path,
    )
    if maturity in {CapabilityMaturity.AVAILABLE, CapabilityMaturity.EXPERIMENTAL}:
        if not adapter and not workflow:
            raise CapabilityRegistryError(
                f"Runnable capability {capability_id} needs an adapter or workflow"
            )
        if not validators:
            raise CapabilityRegistryError(f"Runnable capability {capability_id} needs validators")
        if not test_evidence:
            raise CapabilityRegistryError(
                f"Runnable capability {capability_id} needs test evidence"
            )
    if maturity is CapabilityMaturity.UNAVAILABLE and (adapter or workflow or test_evidence):
        raise CapabilityRegistryError(
            f"UNAVAILABLE capability {capability_id} cannot advertise runnable artifacts"
        )
    network_raw = payload.get("network_required")
    if network_raw is not None and not isinstance(network_raw, bool):
        raise CapabilityRegistryError(f"network_required must be boolean or null in {path}")
    return CapabilityDescriptor(
        schema_version="1.0.0",
        capability_id=capability_id,
        version=_required_string(payload, "version", path),
        name=_required_string(payload, "name", path),
        description=_required_string(payload, "description", path),
        capability_class=_required_string(payload, "capability_class", path),
        maturity=maturity,
        supported_subject_types=_string_tuple(
            payload.get("supported_subject_types", ()),
            "supported_subject_types",
            path,
        ),
        supported_question_types=_string_tuple(
            payload.get("supported_question_types", ()),
            "supported_question_types",
            path,
        ),
        input_types=_string_tuple(payload.get("input_types", ()), "input_types", path),
        output_types=_string_tuple(
            payload.get("output_types", ()),
            "output_types",
            path,
        ),
        prerequisites=_string_tuple(
            payload.get("prerequisites", ()),
            "prerequisites",
            path,
        ),
        adapter=adapter,
        workflow=workflow,
        tool_ids=_string_tuple(payload.get("tool_ids", ()), "tool_ids", path),
        resource_ids=_string_tuple(
            payload.get("resource_ids", ()),
            "resource_ids",
            path,
        ),
        validator_ids=validators,
        guardrail_ids=_string_tuple(
            payload.get("guardrail_ids", ()),
            "guardrail_ids",
            path,
        ),
        distribution_mode=distribution,
        execution_mode=execution,
        network_required=network_raw,
        known_failure_modes=_string_tuple(
            payload.get("known_failure_modes", ()),
            "known_failure_modes",
            path,
        ),
        fallback_capability_ids=_string_tuple(
            payload.get("fallback_capability_ids", ()),
            "fallback_capability_ids",
            path,
        ),
        test_evidence=test_evidence,
        availability_reason=_required_string(payload, "availability_reason", path),
    )


def _read_json_object(path: Path) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise CapabilityRegistryError(f"Cannot read capability registry file {path}") from error
    if not isinstance(payload, Mapping):
        raise CapabilityRegistryError(f"Registry file must contain an object: {path}")
    return payload


def _json_directory_sha256(path: Path) -> str:
    files = sorted(path.glob("*.json"))
    if not files:
        raise CapabilityRegistryError(
            f"Registry directory contains no JSON entries: {path}"
        )
    entries = []
    for source in files:
        payload = _read_json_object(source)
        content = json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        entries.append(
            {
                "filename": source.name,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
    canonical = json.dumps(
        entries,
        allow_nan=False,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _required_string(value: Mapping[str, Any], field: str, path: Path) -> str:
    try:
        result = str(value[field]).strip()
    except KeyError as error:
        raise CapabilityRegistryError(f"Missing {field} in {path}") from error
    if not result:
        raise CapabilityRegistryError(f"{field} must not be empty in {path}")
    return result


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    result = str(value).strip()
    return result or None


def _string_tuple(value: Any, field: str, path: Path) -> tuple[str, ...]:
    if not _is_sequence(value):
        raise CapabilityRegistryError(f"{field} must be a list in {path}")
    result = tuple(str(item).strip() for item in value)
    if any(not item for item in result):
        raise CapabilityRegistryError(f"{field} contains an empty item in {path}")
    return result


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
