"""Read-only selection checks for deployment identity policy profiles.

The caller may identify a deployment instance and one reference profile. The
Runtime derives every other field from the current Catalog and contract files.
The deterministic preview can be shown to an operator, but is not persisted and
cannot accept a decision, activate a policy, or assert actor authentication.
"""

from __future__ import annotations

import json
import os
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.planning.evidence_completion_import import (
    EvidenceCompletionImportCheckError,
    _canonical_json_bytes,
    _scan_sensitive_content_for_write,
    _sha256,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.security.identity_assurance import (
    IDENTITY_POLICY_CONFIGURATION_STATE,
    IdentityAssurancePolicyCatalog,
    IdentityAssurancePolicyCatalogError,
)

_DEPLOYMENT_INSTANCE_ID = re.compile(
    r"^deployment_[A-Za-z0-9][A-Za-z0-9._-]{0,79}$"
)
_PROFILE_ID = re.compile(r"^identity_profile_[a-z0-9_]+_0_1_0$")
_PROPOSAL_ID = re.compile(r"^identity_policy_selection_proposal_[0-9a-f]{20}$")
_CHECK_ID = re.compile(r"^identity_policy_selection_check_[0-9a-f]{20}$")
_CHECKS = (
    "CURRENT_CATALOG_REPLAYED",
    "CATALOG_DEFAULT_DENY_CONFIRMED",
    "SELECTED_PROFILE_EXISTS_EXACTLY_ONCE",
    "SELECTED_PROFILE_REFERENCE_ONLY",
    "SELF_DECLARED_IDENTITY_REJECTED",
    "DEPLOYMENT_INSTANCE_BOUND_UNVERIFIED",
    "ADAPTER_ASSERTION_CONTRACT_BOUND",
    "OPERATOR_DECISION_CONTRACT_BOUND",
    "ACTIVATION_AND_DOWNSTREAM_AUTHORITY_CLOSED",
)
_BLOCKERS = (
    "VERIFIED_IDENTITY_ADAPTER_REQUIRED",
    "AUTHENTICATED_OPERATOR_DECISION_REQUIRED",
    "ACTIVE_POLICY_NOT_CREATED",
)
_CONTRACTS = {
    "identity_adapter_assertion_contract": (
        "verified_identity_adapter_assertion.schema.json"
    ),
    "operator_decision_contract": (
        "deployment_identity_policy_operator_decision.schema.json"
    ),
}


class IdentityPolicySelectionError(RuntimeError):
    """Raised when a selection preview cannot be trusted."""


def closed_policy_selection_authority() -> dict[str, bool]:
    """Return authority that every proposal must keep closed."""

    return {
        "can_accept_operator_decision": False,
        "can_activate_policy": False,
        "can_revoke_policy": False,
        "can_assert_actor_authentication": False,
        "can_create_authenticated_successor_decision": False,
        "can_create_materialization_authorization": False,
        "can_materialize_work_node_completion": False,
        "can_append_work_node_event": False,
        "can_release_dependents": False,
        "can_start_coordinator": False,
    }


def policy_selection_check_authority() -> dict[str, bool]:
    """Allow presentation for review, not decision acceptance or activation."""

    return {
        "can_present_selection_to_operator": True,
        **closed_policy_selection_authority(),
    }


class IdentityPolicySelectionValidator:
    """Compile one exact reference-profile proposal and fail-closed check."""

    def __init__(self, *, project_root: Path | None = None) -> None:
        self._project_root = (
            project_root.expanduser().resolve()
            if project_root is not None
            else resource_root()
        )
        self._catalog = IdentityAssurancePolicyCatalog(
            project_root=self._project_root
        )
        self._schema_root = self._project_root / "schemas"
        self._validators = {
            name: _load_validator(
                self._schema_root / filename,
                project_root=self._project_root,
            )
            for name, filename in {
                "proposal": (
                    "deployment_identity_policy_selection_proposal.schema.json"
                ),
                "check": "deployment_identity_policy_selection_check.schema.json",
            }.items()
        }
        for filename in _CONTRACTS.values():
            _load_validator(
                self._schema_root / filename,
                project_root=self._project_root,
            )

    def preview(
        self,
        *,
        deployment_instance_id: str,
        selected_profile_id: str,
    ) -> dict[str, Any]:
        """Return a current deterministic preview without writing local state."""

        proposal, check = self.compile(
            deployment_instance_id=deployment_instance_id,
            selected_profile_id=selected_profile_id,
        )
        return {
            "status": check["status"],
            "proposal": proposal,
            "check": check,
            "persistence": {
                "status": "NOT_PERSISTED",
                "can_persist_selection_check": False,
                "persistence_requires_verified_operator_gate": True,
            },
            "required_next_input": {
                "source": "VERIFIED_ALLOWLISTED_IDENTITY_ADAPTER_ONLY",
                "operator_decision_accepted_now": False,
                "ordinary_user_or_llm_may_substitute_for_operator": False,
            },
            "authority": policy_selection_check_authority(),
        }

    def compile(
        self,
        *,
        deployment_instance_id: str,
        selected_profile_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build deterministic proposal/check objects from current trusted files."""

        _validate_inputs(deployment_instance_id, selected_profile_id)
        try:
            catalog_result = self._catalog.load()
        except IdentityAssurancePolicyCatalogError as error:
            raise IdentityPolicySelectionError(
                "Current identity-assurance Catalog cannot be trusted"
            ) from error
        catalog = _object(catalog_result.get("catalog"), "Catalog")
        profiles = catalog.get("profiles")
        if not isinstance(profiles, list):
            raise IdentityPolicySelectionError("Current Catalog profiles are invalid")
        selected = [
            _object(item, "profile")
            for item in profiles
            if isinstance(item, Mapping) and item.get("profile_id") == selected_profile_id
        ]
        if len(selected) != 1:
            raise IdentityPolicySelectionError(
                "Selected identity-assurance profile does not exist exactly once"
            )
        profile = selected[0]
        default = _object(catalog.get("default_policy"), "default policy")
        if (
            default.get("status") != IDENTITY_POLICY_CONFIGURATION_STATE
            or default.get("active_profile_id") is not None
            or profile.get("recommendation_status") != "REFERENCE_ONLY_NOT_ACTIVE"
            or profile.get("accepts_self_declared_unverified") is not False
        ):
            raise IdentityPolicySelectionError(
                "Current Catalog or selected profile is not default deny"
            )

        contract_references = {
            name: self._contract_reference(filename)
            for name, filename in _CONTRACTS.items()
        }
        profile_sha256 = _sha256(_canonical_bytes(profile))
        proposal_identity = {
            "schema_version": "0.1.0",
            "catalog_binding": {
                "catalog_version": catalog["catalog_version"],
                "catalog_identity_sha256": catalog_result[
                    "catalog_identity_sha256"
                ],
                "catalog_artifact_sha256": catalog_result["catalog_artifact"][
                    "sha256"
                ],
                "catalog_relative_path": catalog_result["catalog_artifact"][
                    "relative_path"
                ],
                "configuration_state": default["status"],
                "active_profile_id": default["active_profile_id"],
            },
            "deployment_instance_binding": {
                "deployment_instance_id": deployment_instance_id,
                "binding_status": "CALLER_DECLARED_UNVERIFIED",
                "binding_source": "EXPLICIT_SELECTION_PROPOSAL_INPUT",
            },
            "selected_profile_binding": {
                "profile_id": profile["profile_id"],
                "profile_version": profile["profile_version"],
                "profile_identity_sha256": profile_sha256,
                "deployment_mode": profile["deployment_mode"],
                "minimum_project_assurance": profile[
                    "minimum_project_assurance"
                ],
                "recommendation_status": profile["recommendation_status"],
                "accepts_self_declared_unverified": profile[
                    "accepts_self_declared_unverified"
                ],
                "required_adapter_evidence": profile["required_adapter_evidence"],
            },
            **contract_references,
            "proposal_origin": "UNTRUSTED_CALLER_INPUT_NOT_OPERATOR_DECISION",
            "status": "PROPOSED_REFERENCE_PROFILE_NOT_ACTIVE",
            "authority": closed_policy_selection_authority(),
        }
        proposal_sha256 = _sha256(_canonical_bytes(proposal_identity))
        proposal = {
            "identity_policy_selection_proposal_id": (
                f"identity_policy_selection_proposal_{proposal_sha256[:20]}"
            ),
            "proposal_identity_sha256": proposal_sha256,
            **proposal_identity,
        }
        proposal_content_sha256 = _sha256(_canonical_json_bytes(proposal))
        check_identity = {
            "schema_version": "0.1.0",
            "identity_policy_selection_proposal_id": proposal[
                "identity_policy_selection_proposal_id"
            ],
            "proposal_sha256": proposal_content_sha256,
            "deployment_instance_id": deployment_instance_id,
            "selected_profile_id": profile["profile_id"],
            "selected_profile_identity_sha256": profile_sha256,
            "catalog_identity_sha256": catalog_result["catalog_identity_sha256"],
            "checks": [
                {"check": name, "status": "PASS"} for name in _CHECKS
            ],
            "blockers": list(_BLOCKERS),
            "eligible_for_operator_review": True,
            "eligible_for_authenticated_operator_decision": False,
            "current_policy_state": IDENTITY_POLICY_CONFIGURATION_STATE,
            "active_profile_id": None,
            "status": "BLOCKED_BEFORE_AUTHENTICATED_OPERATOR_DECISION",
            "next_stage": "VERIFY_IDENTITY_ADAPTER",
            "authority": policy_selection_check_authority(),
        }
        check_sha256 = _sha256(_canonical_bytes(check_identity))
        check = {
            "identity_policy_selection_check_id": (
                f"identity_policy_selection_check_{check_sha256[:20]}"
            ),
            "check_identity_sha256": check_sha256,
            **check_identity,
        }
        self._validate("proposal", proposal)
        self._validate("check", check)
        _validate_compiled_semantics(proposal, check)
        try:
            _scan_sensitive_content_for_write(
                proposal,
                _canonical_json_bytes(proposal),
            )
            _scan_sensitive_content_for_write(check, _canonical_json_bytes(check))
        except EvidenceCompletionImportCheckError as error:
            raise IdentityPolicySelectionError(
                "Identity policy selection contains sensitive content"
            ) from error
        return proposal, check

    def _contract_reference(self, filename: str) -> dict[str, str]:
        path = self._schema_root / filename
        try:
            content = _read_trusted_contract(
                path,
                project_root=self._project_root,
            )
        except IdentityPolicySelectionError as error:
            raise IdentityPolicySelectionError(
                "Identity policy selection contract is missing"
            ) from error
        return {
            "schema_version": "0.1.0",
            "relative_path": path.relative_to(self._project_root).as_posix(),
            "sha256": _sha256(content),
        }

    def _validate(self, name: str, payload: Mapping[str, Any]) -> None:
        try:
            self._validators[name].validate(dict(payload))
        except (KeyError, ValidationError) as error:
            raise IdentityPolicySelectionError(
                f"Identity policy selection {name} violates Schema"
            ) from error


def _validate_inputs(deployment_instance_id: str, selected_profile_id: str) -> None:
    if (
        not isinstance(deployment_instance_id, str)
        or not _DEPLOYMENT_INSTANCE_ID.fullmatch(deployment_instance_id)
        or ".." in deployment_instance_id
    ):
        raise IdentityPolicySelectionError("Invalid deployment instance identity")
    if not isinstance(selected_profile_id, str) or not _PROFILE_ID.fullmatch(
        selected_profile_id
    ):
        raise IdentityPolicySelectionError("Invalid identity policy profile identity")


def _validate_compiled_semantics(
    proposal: Mapping[str, Any],
    check: Mapping[str, Any],
) -> None:
    proposal_identity = dict(proposal)
    proposal_id = proposal_identity.pop("identity_policy_selection_proposal_id", None)
    proposal_sha256 = proposal_identity.pop("proposal_identity_sha256", None)
    recalculated_proposal = _sha256(_canonical_bytes(proposal_identity))
    check_identity = dict(check)
    check_id = check_identity.pop("identity_policy_selection_check_id", None)
    check_sha256 = check_identity.pop("check_identity_sha256", None)
    recalculated_check = _sha256(_canonical_bytes(check_identity))
    deployment = _object(
        proposal.get("deployment_instance_binding"), "deployment binding"
    )
    profile = _object(proposal.get("selected_profile_binding"), "profile binding")
    catalog = _object(proposal.get("catalog_binding"), "Catalog binding")
    if (
        proposal_sha256 != recalculated_proposal
        or proposal_id
        != f"identity_policy_selection_proposal_{recalculated_proposal[:20]}"
        or not isinstance(proposal_id, str)
        or not _PROPOSAL_ID.fullmatch(proposal_id)
        or check_sha256 != recalculated_check
        or check_id != f"identity_policy_selection_check_{recalculated_check[:20]}"
        or not isinstance(check_id, str)
        or not _CHECK_ID.fullmatch(check_id)
        or check.get("proposal_sha256")
        != _sha256(_canonical_json_bytes(proposal))
        or check.get("identity_policy_selection_proposal_id") != proposal_id
        or check.get("deployment_instance_id")
        != deployment.get("deployment_instance_id")
        or check.get("selected_profile_id") != profile.get("profile_id")
        or check.get("selected_profile_identity_sha256")
        != profile.get("profile_identity_sha256")
        or check.get("catalog_identity_sha256")
        != catalog.get("catalog_identity_sha256")
        or proposal.get("authority") != closed_policy_selection_authority()
        or check.get("authority") != policy_selection_check_authority()
        or check.get("eligible_for_authenticated_operator_decision") is not False
        or check.get("active_profile_id") is not None
        or check.get("blockers") != list(_BLOCKERS)
        or check.get("checks")
        != [{"check": name, "status": "PASS"} for name in _CHECKS]
    ):
        raise IdentityPolicySelectionError(
            "Identity policy selection identities or semantics do not recalculate"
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
        raise IdentityPolicySelectionError(
            "Identity policy selection must be strict JSON"
        ) from error


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise IdentityPolicySelectionError(f"Identity policy {label} must be an object")
    return dict(value)


def _load_validator(
    path: Path,
    *,
    project_root: Path,
) -> Draft202012Validator:
    try:
        schema = json.loads(
            _read_trusted_contract(path, project_root=project_root)
        )
        check_schema(schema)
        return Draft202012Validator(schema, format_checker=FormatChecker())
    except (IdentityPolicySelectionError, json.JSONDecodeError, SchemaError) as error:
        raise IdentityPolicySelectionError(
            "Identity policy selection Schema is missing or invalid"
        ) from error


def _read_trusted_contract(path: Path, *, project_root: Path) -> bytes:
    path = path.parent.resolve() / path.name
    try:
        path.relative_to(project_root)
    except ValueError as error:
        raise IdentityPolicySelectionError(
            "Identity policy selection contract escapes project root"
        ) from error
    for candidate in (path, *path.parents):
        if candidate == project_root.parent:
            break
        if candidate.is_symlink():
            raise IdentityPolicySelectionError(
                "Identity policy selection contract path contains a symlink"
            )
    descriptor = -1
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0),
        )
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise IdentityPolicySelectionError(
                "Identity policy selection contract is not a trusted regular file"
            )
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = -1
            return handle.read()
    except OSError as error:
        raise IdentityPolicySelectionError(
            "Identity policy selection contract cannot be read safely"
        ) from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)
