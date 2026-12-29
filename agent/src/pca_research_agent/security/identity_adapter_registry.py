"""Read-only identity-adapter descriptors and independent verification records.

This module can report whether one adapter is eligible to produce identity
assertions for one reference profile. It does not execute an adapter, accept a
caller-supplied assertion, authenticate an operator, or activate a policy.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.security.identity_assurance import (
    IdentityAssurancePolicyCatalog,
    IdentityAssurancePolicyCatalogError,
)

_ADAPTER_ID = re.compile(r"^identity_adapter_[a-z0-9_.-]+$")
_PROFILE_ID = re.compile(r"^identity_profile_[a-z0-9_]+_0_1_0$")
_PENDING_STATUS = "PENDING_INDEPENDENT_VERIFICATION"
_VERIFIED_STATUS = "VERIFIED_FOR_RUNTIME"
_PENDING_ALLOWLIST = "ALLOWLISTED_FOR_IMPLEMENTATION_AND_VERIFICATION_ONLY"
_VERIFIED_ALLOWLIST = "ALLOWLISTED_VERIFIED_FOR_RUNTIME"
_NO_RUNTIME_STATUS = "DESCRIPTORS_ONLY_NO_RUNTIME_ELIGIBLE_ADAPTER"
_RUNTIME_PRESENT_STATUS = "VERIFIED_RUNTIME_ADAPTERS_PRESENT"
_METHOD_MAXIMUM_ASSURANCE = {
    "APPLE_LOCALAUTHENTICATION_LACONTEXT_DEVICEOWNERAUTHENTICATION": (
        "LOCAL_OS_SESSION_ATTESTED"
    ),
}
_MANDATORY_INVARIANTS = frozenset(
    {
        "CALLER_OR_LLM_CANNOT_SUBMIT_A_VERIFIED_ASSERTION",
        "ADAPTER_OUTPUT_MUST_COME_FROM_DIRECT_RUNTIME_EXECUTION",
        "DESCRIPTOR_ALLOWLIST_AND_INDEPENDENT_VERIFICATION_ARE_SEPARATE",
        "RUNTIME_ARTIFACT_HASH_AND_CODE_IDENTITY_MUST_BE_RECHECKED_BEFORE_EACH_EXECUTION",
        "ADAPTER_AUTHENTICATION_DOES_NOT_PROVE_SCIENTIFIC_CORRECTNESS",
        "NO_VERIFIED_ADAPTER_MEANS_NO_OPERATOR_DECISION_OR_POLICY_ACTIVATION",
    }
)


class IdentityAdapterRegistryError(RuntimeError):
    """Raised when adapter readiness cannot be established safely."""


def closed_identity_adapter_authority() -> dict[str, bool]:
    """Return authority for a descriptor or record that is not runtime eligible."""

    return {
        "can_emit_verified_assertion": False,
        "can_accept_operator_decision": False,
        "can_activate_policy": False,
        "can_authorize_materialization": False,
    }


class IdentityAdapterRegistry:
    """Load one exact adapter descriptor and its independent verification record."""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        registry_path: Path | None = None,
        registry_schema_path: Path | None = None,
        verification_schema_path: Path | None = None,
    ) -> None:
        self._project_root = (
            project_root.expanduser().resolve()
            if project_root is not None
            else resource_root()
        )
        self._registry_path = (
            _absolute_without_resolving(registry_path)
            if registry_path is not None
            else self._project_root
            / "registry"
            / "security"
            / "identity_adapter_descriptors.json"
        )
        self._registry_validator = _load_validator(
            _absolute_without_resolving(registry_schema_path)
            if registry_schema_path is not None
            else self._project_root / "schemas" / "identity_adapter_registry.schema.json",
            project_root=self._project_root,
        )
        self._verification_validator = _load_validator(
            _absolute_without_resolving(verification_schema_path)
            if verification_schema_path is not None
            else self._project_root
            / "schemas"
            / "identity_adapter_verification_record.schema.json",
            project_root=self._project_root,
        )

    def inspect(
        self,
        *,
        adapter_id: str,
        selected_profile_id: str,
    ) -> dict[str, Any]:
        """Return current readiness without executing an adapter or writing state."""

        _validate_identifier(adapter_id, _ADAPTER_ID, "adapter")
        _validate_identifier(selected_profile_id, _PROFILE_ID, "profile")
        registry_content, registry = self._load_registry()
        adapters = _object_list(registry.get("adapters"), "adapter descriptors")
        selected = [item for item in adapters if item.get("adapter_id") == adapter_id]
        if len(selected) != 1:
            raise IdentityAdapterRegistryError(
                "Selected identity adapter does not exist exactly once"
            )
        descriptor = selected[0]
        descriptor_identity_sha256 = _sha256(_descriptor_identity_bytes(descriptor))
        profile, catalog_result = self._load_profile(selected_profile_id)
        self._validate_profile_binding(descriptor, profile)
        self._validate_contracts(descriptor)
        record_content, record, record_path = self._load_verification_record(
            descriptor
        )
        self._validate_record_binding(
            descriptor=descriptor,
            descriptor_identity_sha256=descriptor_identity_sha256,
            record=record,
        )
        self._validate_record_artifacts(record)
        _validate_registry_semantics(registry, adapters)
        _validate_selected_readiness(
            descriptor=descriptor,
            record=record,
        )
        blockers = list(record.get("blockers", []))
        profile_identity_sha256 = _sha256(_canonical_bytes(profile))
        return {
            "status": "BLOCKED_IDENTITY_ADAPTER_NOT_VERIFIED",
            "adapter_descriptor": descriptor,
            "adapter_descriptor_identity_sha256": descriptor_identity_sha256,
            "adapter_registry": {
                "registry_version": registry["registry_version"],
                "registry_identity_sha256": _sha256(_canonical_bytes(registry)),
                "artifact": _artifact_reference(
                    path=self._registry_path,
                    content=registry_content,
                    project_root=self._project_root,
                    artifact_type="identity_adapter_registry",
                ),
            },
            "selected_profile_binding": {
                "catalog_identity_sha256": catalog_result[
                    "catalog_identity_sha256"
                ],
                "catalog_artifact_sha256": catalog_result["catalog_artifact"][
                    "sha256"
                ],
                "profile_id": profile["profile_id"],
                "profile_version": profile["profile_version"],
                "profile_identity_sha256": profile_identity_sha256,
                "deployment_mode": profile["deployment_mode"],
                "minimum_project_assurance": profile[
                    "minimum_project_assurance"
                ],
            },
            "verification_record": record,
            "verification_record_artifact": _artifact_reference(
                path=record_path,
                content=record_content,
                project_root=self._project_root,
                artifact_type="identity_adapter_verification_record",
            ),
            "runtime_eligible": False,
            "blockers": blockers,
            "next_stage": "IMPLEMENT_AND_INDEPENDENTLY_VERIFY_ADAPTER",
            "caller_assertion_input_accepted": False,
            "persistence": {
                "status": "NOT_PERSISTED",
                "can_persist_readiness": False,
            },
            "authority": closed_identity_adapter_authority(),
        }

    def _load_registry(self) -> tuple[bytes, dict[str, Any]]:
        content = _read_trusted_file(
            self._registry_path,
            project_root=self._project_root,
            label="identity adapter Registry",
        )
        registry = _parse_object(content, "Identity adapter Registry")
        try:
            self._registry_validator.validate(registry)
        except ValidationError as error:
            raise IdentityAdapterRegistryError(
                "Identity adapter Registry violates Schema"
            ) from error
        return content, registry

    def _load_profile(
        self,
        selected_profile_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        try:
            catalog_result = IdentityAssurancePolicyCatalog(
                project_root=self._project_root
            ).load()
            catalog = catalog_result["catalog"]
        except IdentityAssurancePolicyCatalogError as error:
            raise IdentityAdapterRegistryError(
                "Current identity-assurance profile Catalog cannot be trusted"
            ) from error
        profiles = _object_list(catalog.get("profiles"), "identity profiles")
        selected = [item for item in profiles if item.get("profile_id") == selected_profile_id]
        if len(selected) != 1:
            raise IdentityAdapterRegistryError(
                "Selected identity-assurance profile does not exist exactly once"
            )
        return selected[0], catalog_result

    def _validate_profile_binding(
        self,
        descriptor: Mapping[str, Any],
        profile: Mapping[str, Any],
    ) -> None:
        implementation = descriptor.get("implementation")
        method = (
            implementation.get("planned_authentication_api")
            if isinstance(implementation, Mapping)
            else None
        )
        if (
            profile.get("profile_id") not in descriptor.get("supported_profile_ids", [])
            or profile.get("deployment_mode")
            not in descriptor.get("supported_deployment_modes", [])
            or profile.get("minimum_project_assurance")
            != descriptor.get("maximum_project_assurance")
            or _METHOD_MAXIMUM_ASSURANCE.get(str(method))
            != descriptor.get("maximum_project_assurance")
        ):
            raise IdentityAdapterRegistryError(
                "Identity adapter does not satisfy the selected profile binding"
            )

    def _validate_contracts(self, descriptor: Mapping[str, Any]) -> None:
        contracts = descriptor.get("contracts")
        if not isinstance(contracts, Mapping):
            raise IdentityAdapterRegistryError(
                "Identity adapter contracts are invalid"
            )
        for reference in contracts.values():
            if not isinstance(reference, Mapping):
                raise IdentityAdapterRegistryError(
                    "Identity adapter contract reference is invalid"
                )
            path = self._project_root / str(reference.get("relative_path"))
            content = _read_trusted_file(
                path,
                project_root=self._project_root,
                label="identity adapter contract",
            )
            if _sha256(content) != reference.get("sha256"):
                raise IdentityAdapterRegistryError(
                    "Identity adapter contract hash does not match current file"
                )

    def _load_verification_record(
        self,
        descriptor: Mapping[str, Any],
    ) -> tuple[bytes, dict[str, Any], Path]:
        reference = descriptor.get("verification_record")
        if not isinstance(reference, Mapping):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification record reference is invalid"
            )
        path = self._project_root / str(reference.get("relative_path"))
        content = _read_trusted_file(
            path,
            project_root=self._project_root,
            label="identity adapter verification record",
        )
        if _sha256(content) != reference.get("record_sha256"):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification record hash does not match descriptor"
            )
        record = _parse_object(content, "Identity adapter verification record")
        try:
            self._verification_validator.validate(record)
        except ValidationError as error:
            raise IdentityAdapterRegistryError(
                "Identity adapter verification record violates Schema"
            ) from error
        if record.get("record_id") != reference.get("record_id"):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification record identity does not match descriptor"
            )
        return content, record, path

    def _validate_record_artifacts(self, record: Mapping[str, Any]) -> None:
        contracts = record.get("verified_contract_bindings")
        if not isinstance(contracts, list):
            raise IdentityAdapterRegistryError(
                "Identity adapter verified contract bindings are invalid"
            )
        for reference in contracts:
            self._validate_artifact_reference(
                reference,
                label="identity adapter verified contract",
            )
        review_independence = record.get("review_independence")
        review_artifact = record.get("review_artifact")
        if review_independence == "INDEPENDENT_REVIEW_COMPLETED":
            self._validate_artifact_reference(
                review_artifact,
                label="identity adapter independent review",
            )
        checks = record.get("checks")
        if not isinstance(checks, list):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification checks are invalid"
            )
        for check in checks:
            if not isinstance(check, Mapping):
                raise IdentityAdapterRegistryError(
                    "Identity adapter verification check is invalid"
                )
            evidence = check.get("evidence_artifacts")
            if not isinstance(evidence, list):
                raise IdentityAdapterRegistryError(
                    "Identity adapter verification evidence is invalid"
                )
            if check.get("status") == "PASS" and not evidence:
                raise IdentityAdapterRegistryError(
                    "Passed identity adapter verification check has no evidence"
                )
            for reference in evidence:
                self._validate_artifact_reference(
                    reference,
                    label="identity adapter verification evidence",
                )

    def _validate_artifact_reference(self, reference: Any, *, label: str) -> None:
        if not isinstance(reference, Mapping):
            raise IdentityAdapterRegistryError(f"{label} reference is invalid")
        path = self._project_root / str(reference.get("relative_path"))
        content = _read_trusted_file(
            path,
            project_root=self._project_root,
            label=label,
        )
        if _sha256(content) != reference.get("sha256"):
            raise IdentityAdapterRegistryError(f"{label} hash does not match")

    @staticmethod
    def _validate_record_binding(
        *,
        descriptor: Mapping[str, Any],
        descriptor_identity_sha256: str,
        record: Mapping[str, Any],
    ) -> None:
        binding = record.get("adapter_binding")
        if not isinstance(binding, Mapping) or (
            binding.get("adapter_id") != descriptor.get("adapter_id")
            or binding.get("adapter_version") != descriptor.get("adapter_version")
            or binding.get("descriptor_identity_sha256")
            != descriptor_identity_sha256
        ):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification record does not bind the exact descriptor"
            )
        required = descriptor.get("required_verification_checks")
        checks = record.get("checks")
        if not isinstance(required, list) or not isinstance(checks, list):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification checks are invalid"
            )
        check_ids = [
            item.get("check_id") if isinstance(item, Mapping) else None
            for item in checks
        ]
        if check_ids != required or len(check_ids) != len(set(check_ids)):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification record does not cover exact required checks"
            )
        descriptor_contracts = descriptor.get("contracts")
        if not isinstance(descriptor_contracts, Mapping) or record.get(
            "verified_contract_bindings"
        ) != list(descriptor_contracts.values()):
            raise IdentityAdapterRegistryError(
                "Identity adapter verification record does not bind exact contracts"
            )


def _validate_registry_semantics(
    registry: Mapping[str, Any],
    adapters: list[dict[str, Any]],
) -> None:
    invariants = registry.get("global_invariants")
    ids = [item.get("adapter_id") for item in adapters]
    runtime_present = any(bool(item.get("runtime_eligible")) for item in adapters)
    expected_status = _RUNTIME_PRESENT_STATUS if runtime_present else _NO_RUNTIME_STATUS
    if (
        not isinstance(invariants, list)
        or not _MANDATORY_INVARIANTS.issubset(set(invariants))
        or len(ids) != len(set(ids))
        or registry.get("status") != expected_status
    ):
        raise IdentityAdapterRegistryError(
            "Identity adapter Registry does not preserve allowlist semantics"
        )


def _validate_selected_readiness(
    *,
    descriptor: Mapping[str, Any],
    record: Mapping[str, Any],
) -> None:
    descriptor_eligible = descriptor.get("runtime_eligible") is True
    record_eligible = record.get("runtime_eligible") is True
    implementation = descriptor.get("implementation")
    checks = record.get("checks")
    if not isinstance(implementation, Mapping) or not isinstance(checks, list):
        raise IdentityAdapterRegistryError(
            "Identity adapter readiness structure is invalid"
        )
    all_pass = all(
        isinstance(item, Mapping) and item.get("status") == "PASS" for item in checks
    )
    blockers = record.get("blockers")
    authority = record.get("authority")
    descriptor_authority = descriptor.get("authority")
    if not isinstance(blockers, list) or not isinstance(authority, Mapping) or not isinstance(
        descriptor_authority, Mapping
    ):
        raise IdentityAdapterRegistryError(
            "Identity adapter readiness authority is invalid"
        )
    if descriptor_eligible or record_eligible:
        if not (
            descriptor_eligible
            and record_eligible
            and descriptor.get("allowlist_status") == _VERIFIED_ALLOWLIST
            and record.get("verification_status") == _VERIFIED_STATUS
            and record.get("review_independence") == "INDEPENDENT_REVIEW_COMPLETED"
            and implementation.get("implementation_status") == "VERIFIED"
            and isinstance(implementation.get("runtime_artifact"), Mapping)
            and all_pass
            and blockers == []
            and descriptor_authority.get("can_emit_verified_assertion") is True
            and authority.get("can_emit_verified_assertion") is True
        ):
            raise IdentityAdapterRegistryError(
                "Identity adapter runtime eligibility is internally inconsistent"
            )
        raise IdentityAdapterRegistryError(
            "Identity assertion verifier Runtime is not implemented"
        )
    required_pending_blockers = set()
    if implementation.get("implementation_status") == "NOT_IMPLEMENTED":
        required_pending_blockers = {
            "NATIVE_HELPER_NOT_IMPLEMENTED",
            "ASSERTION_VERIFIER_NOT_IMPLEMENTED",
        }
    if not (
        descriptor.get("allowlist_status") == _PENDING_ALLOWLIST
        and record.get("verification_status") == _PENDING_STATUS
        and record.get("review_independence") == "NOT_YET_REVIEWED"
        and implementation.get("implementation_status") in {
            "NOT_IMPLEMENTED",
            "IMPLEMENTED_NOT_VERIFIED",
        }
        and implementation.get("runtime_artifact") is None
        and not all_pass
        and blockers
        and required_pending_blockers.issubset(set(blockers))
        and dict(descriptor_authority) == closed_identity_adapter_authority()
        and dict(authority) == closed_identity_adapter_authority()
    ):
        raise IdentityAdapterRegistryError(
            "Pending identity adapter does not preserve default-deny semantics"
        )


def _validate_identifier(value: str, pattern: re.Pattern[str], label: str) -> None:
    if not isinstance(value, str) or not pattern.fullmatch(value) or ".." in value:
        raise IdentityAdapterRegistryError(f"Invalid identity {label} identifier")


def _object_list(value: Any, label: str) -> list[dict[str, Any]]:
    if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
        raise IdentityAdapterRegistryError(f"Identity adapter {label} must be objects")
    return [dict(item) for item in value]


def _parse_object(content: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except json.JSONDecodeError as error:
        raise IdentityAdapterRegistryError(f"{label} is not valid JSON") from error
    if not isinstance(value, Mapping):
        raise IdentityAdapterRegistryError(f"{label} must be an object")
    return dict(value)


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (RecursionError, TypeError, ValueError) as error:
        raise IdentityAdapterRegistryError(
            "Identity adapter payload must be strict JSON"
        ) from error


def _descriptor_identity_bytes(descriptor: Mapping[str, Any]) -> bytes:
    """Hash a descriptor without its verification-record content hash.

    The record binds this descriptor identity, while the descriptor pins the
    record file hash. Excluding only record_sha256 breaks that intentional hash
    cycle without excluding the record ID or path from descriptor identity.
    """

    try:
        identity = json.loads(
            json.dumps(
                descriptor,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        )
        verification_record = identity["verification_record"]
        del verification_record["record_sha256"]
    except (KeyError, RecursionError, TypeError, ValueError) as error:
        raise IdentityAdapterRegistryError(
            "Identity adapter descriptor identity cannot be calculated"
        ) from error
    return _canonical_bytes(identity)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _artifact_reference(
    *,
    path: Path,
    content: bytes,
    project_root: Path,
    artifact_type: str,
) -> dict[str, Any]:
    try:
        lexical_path = Path(os.path.abspath(os.fspath(path.expanduser())))
        relative_path = lexical_path.relative_to(project_root).as_posix()
    except ValueError as error:
        raise IdentityAdapterRegistryError(
            "Identity adapter artifact escapes project root"
        ) from error
    return {
        "artifact_type": artifact_type,
        "relative_path": relative_path,
        "sha256": _sha256(content),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def _load_validator(
    path: Path,
    *,
    project_root: Path,
) -> Draft202012Validator:
    try:
        schema = json.loads(
            _read_trusted_file(
                path,
                project_root=project_root,
                label="identity adapter Schema",
            )
        )
        check_schema(schema)
        return Draft202012Validator(schema, format_checker=FormatChecker())
    except (json.JSONDecodeError, SchemaError) as error:
        raise IdentityAdapterRegistryError(
            "Identity adapter Schema is missing or invalid"
        ) from error


def _absolute_without_resolving(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else Path.cwd() / expanded


def _read_trusted_file(path: Path, *, project_root: Path, label: str) -> bytes:
    lexical_path = Path(os.path.abspath(os.fspath(path.expanduser())))
    try:
        relative = lexical_path.relative_to(project_root)
    except ValueError as error:
        raise IdentityAdapterRegistryError(f"{label} escapes project root") from error
    parts = relative.parts
    if not parts:
        raise IdentityAdapterRegistryError(f"{label} is not a file")
    opened_directories: list[int] = []
    descriptor = -1
    try:
        directory_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        parent_descriptor = os.open(project_root, directory_flags)
        opened_directories.append(parent_descriptor)
        for component in parts[:-1]:
            parent_descriptor = os.open(
                component,
                directory_flags,
                dir_fd=parent_descriptor,
            )
            opened_directories.append(parent_descriptor)
            info = os.fstat(parent_descriptor)
            if not stat.S_ISDIR(info.st_mode):
                raise IdentityAdapterRegistryError(
                    f"{label} parent is not a trusted directory"
                )
        descriptor = os.open(
            parts[-1],
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0),
            dir_fd=parent_descriptor,
        )
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise IdentityAdapterRegistryError(
                f"{label} is not a trusted single-link regular file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = -1
            return handle.read()
    except OSError as error:
        raise IdentityAdapterRegistryError(f"{label} cannot be read safely") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        for directory_descriptor in reversed(opened_directories):
            os.close(directory_descriptor)
