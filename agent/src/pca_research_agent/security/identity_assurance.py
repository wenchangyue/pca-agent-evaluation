"""Read-only deployment identity-assurance policy catalog.

The catalog exposes reference profiles for an explicit future operator choice.
It cannot activate a profile, assert that an actor was authenticated, or grant
Evidence-completion materialization authority.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

_DEPLOYMENT_MODES = frozenset(
    {
        "LOCAL_SINGLE_USER",
        "SHARED_WORKSTATION",
        "INSTITUTIONAL_FEDERATED",
        "REMOTE_MULTI_USER",
    }
)
_SELF_DECLARED = "SELF_DECLARED_UNVERIFIED"
IDENTITY_POLICY_CONFIGURATION_STATE = "NOT_CONFIGURED"
IDENTITY_POLICY_REQUIRED_STATUS = "IDENTITY_ASSURANCE_POLICY_REQUIRED"
IDENTITY_POLICY_SELECTION_REQUIRED_STATUS = (
    "IDENTITY_ASSURANCE_POLICY_SELECTION_REQUIRED"
)
_MANDATORY_INVARIANTS = frozenset(
    {
        "AUTHENTICATION_PROVES_ACCOUNT_CONTROL_NOT_SCIENTIFIC_CORRECTNESS",
        "IDENTITY_PROOFING_AUTHENTICATION_AND_FEDERATION_ARE_SEPARATE_DIMENSIONS",
        "CALLER_OR_LLM_CANNOT_SUBMIT_AN_ASSURANCE_LEVEL_OR_PASS_RESULT",
        "EXISTING_SELF_DECLARED_DECISIONS_CANNOT_BE_RETROACTIVELY_UPGRADED",
        "PROFILE_SELECTION_REQUIRES_AN_EXPLICIT_IMMUTABLE_OPERATOR_DECISION",
        "ADAPTER_EVIDENCE_MUST_BIND_ACTOR_SESSION_AUDIENCE_NONCE_AND_TIME",
        "NIST_ALIGNMENT_CANNOT_BE_CLAIMED_WITHOUT_ADAPTER_SPECIFIC_VERIFICATION",
        "NO_ACTIVE_POLICY_MEANS_ALL_MATERIALIZATION_AUTHORITY_REMAINS_FALSE",
    }
)


class IdentityAssurancePolicyCatalogError(RuntimeError):
    """Raised when the policy catalog cannot be trusted."""


class IdentityAssurancePolicyCatalog:
    """Load and validate reference profiles while keeping selection closed."""

    def __init__(
        self,
        *,
        project_root: Path | None = None,
        catalog_path: Path | None = None,
        schema_path: Path | None = None,
    ) -> None:
        self._project_root = (
            project_root.expanduser().resolve()
            if project_root is not None
            else resource_root()
        )
        self._catalog_path = (
            _absolute_without_resolving(catalog_path)
            if catalog_path is not None
            else self._project_root
            / "registry"
            / "security"
            / "identity_assurance_policy_profiles.json"
        )
        schema = (
            _absolute_without_resolving(schema_path)
            if schema_path is not None
            else self._project_root
            / "schemas"
            / "deployment_identity_assurance_policy_catalog.schema.json"
        )
        self._validator = _load_validator(schema)

    def load(self) -> dict[str, Any]:
        try:
            content = _read_trusted_catalog(
                self._catalog_path,
                project_root=self._project_root,
            )
            payload = json.loads(content)
        except (OSError, json.JSONDecodeError) as error:
            raise IdentityAssurancePolicyCatalogError(
                "Identity-assurance policy catalog is missing or invalid"
            ) from error
        if not isinstance(payload, Mapping):
            raise IdentityAssurancePolicyCatalogError(
                "Identity-assurance policy catalog must be an object"
            )
        catalog = dict(payload)
        try:
            self._validator.validate(catalog)
        except ValidationError as error:
            raise IdentityAssurancePolicyCatalogError(
                "Identity-assurance policy catalog violates Schema"
            ) from error
        _validate_semantics(catalog)
        canonical = _canonical_bytes(catalog)
        return {
            "status": IDENTITY_POLICY_SELECTION_REQUIRED_STATUS,
            "catalog": catalog,
            "catalog_identity_sha256": hashlib.sha256(canonical).hexdigest(),
            "catalog_artifact": {
                "artifact_type": "deployment_identity_assurance_policy_catalog",
                "relative_path": _display_path(
                    self._catalog_path,
                    project_root=self._project_root,
                ),
                "sha256": hashlib.sha256(content).hexdigest(),
                "byte_size": len(content),
                "media_type": "application/json",
            },
            "active_policy": None,
            "observed_identity_assurance": "NOT_EVALUATED",
            "authority": closed_identity_policy_authority(),
            "instructions": (
                "These profiles are reference requirements, not active policies. "
                "An explicit future operator decision and a verified identity adapter "
                "are required. SELF_DECLARED_UNVERIFIED remains rejected, and this "
                "catalog cannot authorize or materialize a completion."
            ),
        }


def closed_identity_policy_authority() -> dict[str, bool]:
    return {
        "can_activate_policy": False,
        "can_accept_self_declared_unverified": False,
        "can_assert_actor_authentication": False,
        "can_claim_nist_conformance": False,
        "can_create_materialization_authorization": False,
        "can_materialize_work_node_completion": False,
        "can_append_work_node_event": False,
        "can_release_dependents": False,
        "can_start_coordinator": False,
    }


def _validate_semantics(catalog: Mapping[str, Any]) -> None:
    default = catalog.get("default_policy")
    profiles = catalog.get("profiles")
    invariants = catalog.get("global_invariants")
    if (
        not isinstance(default, Mapping)
        or not isinstance(profiles, list)
        or not isinstance(invariants, list)
    ):
        raise IdentityAssurancePolicyCatalogError(
            "Identity-assurance policy catalog structure is invalid"
        )
    profile_objects = [dict(item) for item in profiles if isinstance(item, Mapping)]
    ids = [str(item.get("profile_id")) for item in profile_objects]
    modes = [str(item.get("deployment_mode")) for item in profile_objects]
    if (
        len(profile_objects) != len(profiles)
        or len(ids) != len(set(ids))
        or set(modes) != _DEPLOYMENT_MODES
        or len(modes) != len(_DEPLOYMENT_MODES)
        or not _MANDATORY_INVARIANTS.issubset(set(invariants))
        or default.get("status") != IDENTITY_POLICY_CONFIGURATION_STATE
        or default.get("active_profile_id") is not None
        or default.get("accepts_self_declared_unverified") is not False
        or default.get("can_authorize_materialization") is not False
    ):
        raise IdentityAssurancePolicyCatalogError(
            "Identity-assurance policy catalog does not preserve default-deny semantics"
        )
    for profile in profile_objects:
        if (
            profile.get("recommendation_status") != "REFERENCE_ONLY_NOT_ACTIVE"
            or profile.get("accepts_self_declared_unverified") is not False
            or profile.get("nist_mapping_status")
            != "INFORMATIVE_ONLY_NOT_ASSESSED_OR_CERTIFIED"
            or profile.get("minimum_project_assurance") == _SELF_DECLARED
        ):
            raise IdentityAssurancePolicyCatalogError(
                "Identity-assurance reference profile escalates unverified authority"
            )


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
        raise IdentityAssurancePolicyCatalogError(
            "Identity-assurance policy catalog is not strict JSON"
        ) from error


def _display_path(path: Path, *, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root).as_posix()
    except ValueError:
        return path.as_posix()


def _load_validator(path: Path) -> Draft202012Validator:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        return Draft202012Validator(schema, format_checker=FormatChecker())
    except (OSError, json.JSONDecodeError, SchemaError) as error:
        raise IdentityAssurancePolicyCatalogError(
            "Identity-assurance policy Schema is missing or invalid"
        ) from error


def _absolute_without_resolving(path: Path) -> Path:
    expanded = path.expanduser()
    return expanded if expanded.is_absolute() else Path.cwd() / expanded


def _read_trusted_catalog(path: Path, *, project_root: Path) -> bytes:
    # macOS may expose the same temporary directory through both /var and
    # /private/var. Resolve only the parent so the final catalog symlink remains
    # observable and rejectable below.
    path = path.parent.resolve() / path.name
    try:
        path.relative_to(project_root)
    except ValueError as error:
        raise IdentityAssurancePolicyCatalogError(
            "Identity-assurance policy catalog escapes project root"
        ) from error
    for candidate in (path, *path.parents):
        if candidate == project_root.parent:
            break
        try:
            if candidate.is_symlink():
                raise IdentityAssurancePolicyCatalogError(
                    "Identity-assurance policy catalog path contains a symlink"
                )
        except OSError as error:
            raise IdentityAssurancePolicyCatalogError(
                "Identity-assurance policy catalog path is unsafe"
            ) from error
    descriptor = -1
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise IdentityAssurancePolicyCatalogError(
                "Identity-assurance policy catalog is not a trusted regular file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = -1
            return handle.read()
    except OSError as error:
        raise IdentityAssurancePolicyCatalogError(
            "Identity-assurance policy catalog cannot be read safely"
        ) from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
