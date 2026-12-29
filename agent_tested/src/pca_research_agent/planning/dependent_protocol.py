"""Immutable Plan-bound context and terminal records for dependent protocols."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema


class DependentProtocolError(RuntimeError):
    """Raised when an M4d context or terminal Artifact cannot be trusted."""

    def __init__(self, code: str, message: str | None = None) -> None:
        super().__init__(message or code)
        self.code = code


def build_dependent_attempt_context(
    *,
    release: Mapping[str, Any],
    release_artifact: Mapping[str, Any],
    binding: Mapping[str, Any],
    started_event: Mapping[str, Any],
    question_node_id: str,
) -> dict[str, Any]:
    """Derive the non-circular v3 context and deterministic result identity."""

    if (release.get("schema_version"), release.get("status")) != (
        "3.0.0",
        "READY_FOR_DEPENDENT_EXECUTION",
    ):
        raise DependentProtocolError(
            "DEPENDENT_CONTEXT_RELEASE_UNTRUSTED",
            "The dependent attempt context requires an executable v3 release",
        )
    source_bundles = binding.get("source_bundle_bindings")
    if not isinstance(source_bundles, list) or len(source_bundles) != 1:
        raise DependentProtocolError(
            "DEPENDENT_CONTEXT_SOURCE_UNTRUSTED",
            "M4d requires exactly one bound producer source",
        )
    projection = source_bundles[0].get("adapter_projection")
    if not isinstance(projection, Mapping) or set(projection) != {"analysis_id"}:
        raise DependentProtocolError(
            "DEPENDENT_CONTEXT_SOURCE_UNTRUSTED",
            "The bound adapter projection is not the closed M4d shape",
        )
    base = {
        "schema_version": "1.0.0",
        "plan_context_version": "3.0.0",
        "task_id": release["task_id"],
        "plan_id": release["plan_id"],
        "plan_version": release["plan_version"],
        "work_node_id": release["work_node_id"],
        "question_node_id": question_node_id,
        "capability_id": release["capability_id"],
        "capability_version": release["capability_version"],
        "attempt_id": started_event["attempt_id"],
        "attempt_number": started_event["attempt_number"],
        "scope_binding": dict(release["scope_binding"]),
        "execution_release_id": release["execution_release_id"],
        "execution_release_artifact": dict(release_artifact),
        "input_disposition_id": release["input_disposition"]["input_disposition_id"],
        "work_node_input_binding_id": release["work_node_input_binding_id"],
        "work_node_input_binding_artifact": dict(
            release["work_node_input_binding_artifact"]
        ),
        "io_contract_id": release["io_contract_id"],
        "io_contract_version": release["io_contract_version"],
        "io_contract_sha256": release["io_contract_sha256"],
        "terminal_protocol": release["terminal_protocol"],
        "dependent_invocation_registry_sha256": release[
            "dependent_invocation_registry_sha256"
        ],
        "invocation_registration_id": release["invocation_registration_id"],
        "invocation_registration_sha256": release[
            "invocation_registration_sha256"
        ],
        "adapter_projection": dict(projection),
    }
    context_id = f"dependent_context_{_sha256(base)[:16]}"
    verification_id = "verification_" + hashlib.sha256(
        (
            "pca.m4d.optional-verifier\0"
            f"{context_id}\0{base['invocation_registration_sha256']}"
        ).encode()
    ).hexdigest()[:16]
    payload = {
        **base,
        "attempt_context_id": context_id,
        "verification_id": verification_id,
    }
    _validate_schema("dependent_work_node_attempt_context.schema.json", payload)
    validate_dependent_attempt_context_identity(payload)
    return payload


def validate_dependent_attempt_context_identity(payload: Mapping[str, Any]) -> None:
    base = dict(payload)
    context_id = str(base.pop("attempt_context_id", ""))
    verification_id = str(base.pop("verification_id", ""))
    expected_context_id = f"dependent_context_{_sha256(base)[:16]}"
    expected_verification_id = "verification_" + hashlib.sha256(
        (
            "pca.m4d.optional-verifier\0"
            f"{expected_context_id}\0{base.get('invocation_registration_sha256', '')}"
        ).encode()
    ).hexdigest()[:16]
    if context_id != expected_context_id or verification_id != expected_verification_id:
        raise DependentProtocolError(
            "DEPENDENT_CONTEXT_IDENTITY_MISMATCH",
            "The dependent attempt context identity failed replay",
        )


def validate_context_predecessor(
    *,
    context: Mapping[str, Any],
    release: Mapping[str, Any],
    release_artifact: Mapping[str, Any],
    binding: Mapping[str, Any],
    started_event: Mapping[str, Any],
) -> None:
    """Prove the frozen release was the exact predecessor of the start event."""

    prior_count = int(release.get("execution_event_count", -1))
    prior_id = release.get("execution_event_head_id")
    if (
        started_event.get("event_type") != "EXECUTION_STARTED"
        or started_event.get("sequence") != prior_count + 1
        or started_event.get("previous_event_id") != prior_id
        or started_event.get("attempt_number") != release.get("attempt_number_to_claim")
        or started_event.get("task_id") != release.get("task_id")
        or started_event.get("plan_id") != release.get("plan_id")
        or started_event.get("work_node_id") != release.get("work_node_id")
        or started_event.get("scope_binding") != release.get("scope_binding")
        or context.get("execution_release_artifact") != dict(release_artifact)
        or context.get("work_node_input_binding_artifact")
        != dict(release["work_node_input_binding_artifact"])
        or context.get("work_node_input_binding_id")
        != binding.get("work_node_input_binding_id")
        or dict(release["work_node_input_binding_artifact"])
        != dict(context["work_node_input_binding_artifact"])
        or context.get("attempt_id") != started_event.get("attempt_id")
        or context.get("attempt_number") != started_event.get("attempt_number")
    ):
        raise DependentProtocolError(
            "DEPENDENT_RELEASE_PREDECESSOR_MISMATCH",
            "The v3 release is not the exact predecessor of this started attempt",
        )


def build_terminal_record(
    *,
    context: Mapping[str, Any],
    context_artifact: Mapping[str, Any],
    binding_artifact: Mapping[str, Any],
    verifier_manifest: Mapping[str, Any],
    verifier_manifest_artifact: Mapping[str, Any],
    verifier_index_artifact: Mapping[str, Any],
    context_snapshot_artifact: Mapping[str, Any],
) -> dict[str, Any]:
    status = str(verifier_manifest.get("status", ""))
    if status not in {"PASS", "BLOCKED"}:
        raise DependentProtocolError(
            "DEPENDENT_TERMINAL_STATUS_INVALID",
            "The verifier did not return a terminal PASS/BLOCKED status",
        )
    payload = {
        "schema_version": "1.0.0",
        "task_id": context["task_id"],
        "plan_id": context["plan_id"],
        "plan_version": context["plan_version"],
        "work_node_id": context["work_node_id"],
        "question_node_id": context["question_node_id"],
        "capability_id": context["capability_id"],
        "capability_version": context["capability_version"],
        "attempt_id": context["attempt_id"],
        "attempt_number": context["attempt_number"],
        "scope_binding": dict(context["scope_binding"]),
        "terminal_protocol": context["terminal_protocol"],
        "attempt_context_id": context["attempt_context_id"],
        "attempt_context_artifact": dict(context_artifact),
        "execution_release_id": context["execution_release_id"],
        "execution_release_artifact": dict(context["execution_release_artifact"]),
        "work_node_input_binding_id": context["work_node_input_binding_id"],
        "work_node_input_binding_artifact": dict(binding_artifact),
        "io_contract_id": context["io_contract_id"],
        "io_contract_version": context["io_contract_version"],
        "io_contract_sha256": context["io_contract_sha256"],
        "dependent_invocation_registry_sha256": context[
            "dependent_invocation_registry_sha256"
        ],
        "invocation_registration_id": context["invocation_registration_id"],
        "invocation_registration_sha256": context[
            "invocation_registration_sha256"
        ],
        "verification_id": context["verification_id"],
        "verifier_manifest_artifact": dict(verifier_manifest_artifact),
        "verifier_artifact_index_artifact": dict(verifier_index_artifact),
        "attempt_context_snapshot_artifact": dict(context_snapshot_artifact),
        "terminal_status": status,
        "work_node_outcome": "COMPLETED" if status == "PASS" else "BLOCKED",
        "completed_at_utc": verifier_manifest["completed_at_utc"],
        "releases_dependents": False,
        "can_change_primary_result": False,
        "can_enter_claim_ledger": False,
    }
    payload = {
        "terminal_record_id": f"terminal_record_{_sha256(payload)[:16]}",
        **payload,
    }
    _validate_schema("work_node_terminal_record.schema.json", payload)
    validate_terminal_record_identity(payload)
    return payload


def validate_terminal_record_identity(payload: Mapping[str, Any]) -> None:
    identity = dict(payload)
    observed = str(identity.pop("terminal_record_id", ""))
    if observed != f"terminal_record_{_sha256(identity)[:16]}":
        raise DependentProtocolError(
            "DEPENDENT_TERMINAL_IDENTITY_MISMATCH",
            "The WorkNode terminal record identity failed replay",
        )


class DependentProtocolStore:
    """Write-once store under the Plan execution tree."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_context(
        self, context: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        validate_dependent_attempt_context_identity(context)
        _validate_schema("dependent_work_node_attempt_context.schema.json", context)
        return self._persist(
            payload=context,
            task_id=str(context["task_id"]),
            plan_id=str(context["plan_id"]),
            category="dependent_contexts",
            identity=str(context["attempt_context_id"]),
            filename="attempt_context.json",
            artifact_type="dependent_work_node_attempt_context",
        )

    def load_context(
        self, *, task_id: str, plan_id: str, attempt_context_id: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        payload, reference = self._load(
            task_id=task_id,
            plan_id=plan_id,
            category="dependent_contexts",
            identity=attempt_context_id,
            filename="attempt_context.json",
            artifact_type="dependent_work_node_attempt_context",
        )
        _validate_schema("dependent_work_node_attempt_context.schema.json", payload)
        validate_dependent_attempt_context_identity(payload)
        return payload, reference

    def persist_terminal(
        self, terminal: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        validate_terminal_record_identity(terminal)
        _validate_schema("work_node_terminal_record.schema.json", terminal)
        return self._persist(
            payload=terminal,
            task_id=str(terminal["task_id"]),
            plan_id=str(terminal["plan_id"]),
            category="dependent_terminals",
            identity=str(terminal["terminal_record_id"]),
            filename="terminal_record.json",
            artifact_type="work_node_terminal_record",
        )

    def load_terminal(
        self, *, task_id: str, plan_id: str, terminal_record_id: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        payload, reference = self._load(
            task_id=task_id,
            plan_id=plan_id,
            category="dependent_terminals",
            identity=terminal_record_id,
            filename="terminal_record.json",
            artifact_type="work_node_terminal_record",
        )
        _validate_schema("work_node_terminal_record.schema.json", payload)
        validate_terminal_record_identity(payload)
        return payload, reference

    def _persist(
        self,
        *,
        payload: Mapping[str, Any],
        task_id: str,
        plan_id: str,
        category: str,
        identity: str,
        filename: str,
        artifact_type: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        directory = self._directory(task_id, plan_id, category, identity)
        content = _canonical(payload)
        reject_sensitive_json_fields(
            content,
            error_type=DependentProtocolError,
            invalid_json_message="Dependent protocol JSON is invalid",
            sensitive_field_message="Dependent protocol Artifact contains credentials",
            nesting_message="Dependent protocol Artifact nesting is excessive",
        )
        ensure_private_directory_chain(
            self._root,
            directory.parent,
            error_type=DependentProtocolError,
            invalid_directory_message="Dependent protocol directory is untrusted",
            create=True,
        )
        lock = directory.parent / f".{identity}.lock"
        with FileLock(
            lock,
            error_type=DependentProtocolError,
            invalid_lock_message="Dependent protocol lock is untrusted",
        ):
            path = directory / filename
            if directory.exists():
                ensure_private_directory_chain(
                    self._root,
                    directory,
                    error_type=DependentProtocolError,
                    invalid_directory_message=(
                        "Dependent protocol directory is untrusted"
                    ),
                    create=False,
                )
            else:
                directory.mkdir(mode=0o700)
            if path.exists():
                existing = self._read(path)
                if _canonical(existing) != content:
                    raise DependentProtocolError(
                        "DEPENDENT_PROTOCOL_COLLISION",
                        "A dependent protocol identity already has different bytes",
                    )
            else:
                write_private(path, content)
                fsync_directory(directory)
                fsync_directory(directory.parent)
        reference = artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )
        return dict(payload), reference

    def _load(
        self,
        *,
        task_id: str,
        plan_id: str,
        category: str,
        identity: str,
        filename: str,
        artifact_type: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        path = self._directory(task_id, plan_id, category, identity) / filename
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=DependentProtocolError,
            invalid_directory_message="Dependent protocol directory is untrusted",
            create=False,
        )
        payload = self._read(path)
        content = _canonical(payload)
        if path.read_bytes() != content:
            raise DependentProtocolError(
                "DEPENDENT_PROTOCOL_NONCANONICAL",
                "The dependent protocol Artifact is not canonical JSON",
            )
        return payload, artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )

    def _directory(
        self, task_id: str, plan_id: str, category: str, identity: str
    ) -> Path:
        if (
            re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", task_id) is None
            or re.fullmatch(r"plan_[0-9a-f]{16}", plan_id) is None
            or re.fullmatch(r"(?:dependent_context|terminal_record)_[0-9a-f]{16}", identity)
            is None
        ):
            raise DependentProtocolError(
                "DEPENDENT_PROTOCOL_PATH_INVALID",
                "Dependent protocol path identity is invalid",
            )
        return (
            self._root
            / task_id
            / "plans"
            / plan_id
            / "execution"
            / category
            / identity
        )

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        try:
            metadata = path.lstat()
            if (
                path.is_symlink()
                or not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) & 0o077
            ):
                raise DependentProtocolError(
                    "DEPENDENT_PROTOCOL_ARTIFACT_UNTRUSTED",
                    "Dependent protocol Artifact permissions are untrusted",
                )
            payload = json.loads(path.read_text(encoding="utf-8"))
        except DependentProtocolError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise DependentProtocolError(
                "DEPENDENT_PROTOCOL_ARTIFACT_UNAVAILABLE",
                "Dependent protocol Artifact cannot be loaded",
            ) from error
        if not isinstance(payload, dict):
            raise DependentProtocolError(
                "DEPENDENT_PROTOCOL_ARTIFACT_UNTRUSTED",
                "Dependent protocol Artifact must be a JSON object",
            )
        return payload


def _validate_schema(name: str, payload: Mapping[str, Any]) -> None:
    path = resource_root() / "schemas" / name
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        SchemaError,
        ValidationError,
    ) as error:
        raise DependentProtocolError(
            "DEPENDENT_PROTOCOL_SCHEMA_INVALID",
            f"Dependent protocol Artifact failed {name}",
        ) from error


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=DependentProtocolError,
        error_message="Dependent protocol Artifact is not JSON serializable",
    )


def _sha256(payload: Any) -> str:
    if not isinstance(payload, Mapping):
        try:
            content = (
                json.dumps(
                    payload,
                    allow_nan=False,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
                + b"\n"
            )
        except (TypeError, ValueError) as error:
            raise DependentProtocolError(
                "DEPENDENT_PROTOCOL_IDENTITY_INVALID",
                "Dependent protocol identity is not serializable",
            ) from error
    else:
        content = _canonical(payload)
    return hashlib.sha256(content).hexdigest()
