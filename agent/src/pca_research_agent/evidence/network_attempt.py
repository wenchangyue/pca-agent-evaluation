"""Crash-auditable journal for one approved Evidence network attempt."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.network_release import EvidenceNetworkReleaseBundle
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

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ATTEMPT_ID = re.compile(r"^evidence_network_attempt_[0-9a-f]{16}$")
_EVENT_ID = re.compile(r"^evidence_network_event_[0-9a-f]{16}$")
_TERMINAL_ID = re.compile(r"^evidence_network_terminal_[0-9a-f]{16}$")
_RECOVERY_ID = re.compile(r"^evidence_network_recovery_[0-9a-f]{16}$")
_CONTROL_EVENT_ID = re.compile(r"^control_event_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

_CONTEXT_FILE = "attempt_context.json"
_EVENTS_FILE = "events.jsonl"
_TERMINAL_FILE = "terminal.json"
_INDEX_FILE = "artifact_index.json"
_ATTEMPT_LOCK = ".attempt.lock"
_RECOVERY_DIR = "recovery_decisions"
_BASE_FILES = frozenset({_ATTEMPT_LOCK, _CONTEXT_FILE, _EVENTS_FILE})
_RECOVERABLE_TERMINAL_FILES = _BASE_FILES | frozenset({_TERMINAL_FILE})
_TERMINAL_FILES = frozenset(
    {_ATTEMPT_LOCK, _CONTEXT_FILE, _EVENTS_FILE, _TERMINAL_FILE, _INDEX_FILE}
)


class EvidenceNetworkAttemptError(RuntimeError):
    """Raised when an Evidence network attempt cannot be trusted."""


class EvidenceNetworkAttemptEventType(StrEnum):
    ATTEMPT_STARTED = "ATTEMPT_STARTED"
    SEARCH_REQUEST_STARTED = "SEARCH_REQUEST_STARTED"
    SEARCH_RESULT_BOUND = "SEARCH_RESULT_BOUND"
    QUERY_SEMANTIC_VALIDATION_BOUND = "QUERY_SEMANTIC_VALIDATION_BOUND"
    CITATION_REQUEST_STARTED = "CITATION_REQUEST_STARTED"
    CITATION_RESULT_BOUND = "CITATION_RESULT_BOUND"
    RECOVERY_REPEAT_AUTHORIZED = "RECOVERY_REPEAT_AUTHORIZED"
    ATTEMPT_COMPLETED = "ATTEMPT_COMPLETED"
    ATTEMPT_FAILED = "ATTEMPT_FAILED"


class EvidenceNetworkOperationKind(StrEnum):
    SEARCH = "SEARCH"
    CITATION = "CITATION"


class EvidenceNetworkTerminalClass(StrEnum):
    SEARCH_CITATION_COMPLETE = "SEARCH_CITATION_COMPLETE"
    SEARCH_COMPLETE_NO_RESULTS = "SEARCH_COMPLETE_NO_RESULTS"
    SEARCH_VALIDATION_BLOCKED = "SEARCH_VALIDATION_BLOCKED"
    QUERY_SEMANTIC_VALIDATION_BLOCKED = "QUERY_SEMANTIC_VALIDATION_BLOCKED"
    SEARCH_RESULT_SET_LIMIT_BLOCKED = "SEARCH_RESULT_SET_LIMIT_BLOCKED"
    NETWORK_OUTCOME_UNKNOWN = "NETWORK_OUTCOME_UNKNOWN"
    ATTEMPT_FAILED = "ATTEMPT_FAILED"


@dataclass(frozen=True, slots=True)
class EvidenceNetworkRecoveryDecision:
    schema_version: str
    recovery_decision_id: str
    decision_sha256: str
    task_id: str
    attempt_id: str
    attempt_context_sha256: str
    source_event_id: str
    source_event_sha256: str
    operation_kind: EvidenceNetworkOperationKind
    source_generation: int
    authorized_generation: int
    operation_request_sha256: str
    action: str
    operator_id: str
    operator_assurance: str
    decision_reason: str
    authorized_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["operation_kind"] = self.operation_kind.value
        return payload


@dataclass(frozen=True, slots=True)
class EvidenceNetworkRecoveryDecisionBundle:
    decision: EvidenceNetworkRecoveryDecision
    decision_artifact: dict[str, Any]
    authorization_event: EvidenceNetworkAttemptEvent


@dataclass(frozen=True, slots=True)
class EvidenceNetworkAttemptContext:
    schema_version: str
    attempt_id: str
    context_sha256: str
    task_id: str
    control_session_id: str
    source_action_intent_event_id: str
    source_action_key_sha256: str
    evidence_entry_bundle_id: str
    evidence_entry_index_artifact: dict[str, Any]
    decision_id: str
    decision_artifact: dict[str, Any]
    execution_release_id: str
    execution_release_sha256: str
    execution_release_artifact: dict[str, Any]
    execution_request_sha256: str
    attempt_number: int
    initial_generation: int
    started_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class EvidenceNetworkAttemptEvent:
    schema_version: str
    event_id: str
    event_sha256: str
    task_id: str
    attempt_id: str
    sequence: int
    event_type: EvidenceNetworkAttemptEventType
    occurred_at_utc: str
    previous_event_id: str | None
    previous_event_sha256: str | None
    operation_kind: EvidenceNetworkOperationKind | None
    generation: int | None
    operation_request_sha256: str | None
    result_artifact: dict[str, Any] | None
    recovery_decision_artifact: dict[str, Any] | None
    normalized_failure_code: str | None
    query_semantic_validation_artifact: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["event_type"] = self.event_type.value
        payload["operation_kind"] = (
            self.operation_kind.value if self.operation_kind is not None else None
        )
        return _project_versioned_payload(
            payload,
            schema_version=self.schema_version,
            fields_by_version=_EVENT_FIELDS_BY_VERSION,
            artifact_name="Evidence network attempt event",
        )


@dataclass(frozen=True, slots=True)
class EvidenceNetworkTerminal:
    schema_version: str
    terminal_id: str
    terminal_sha256: str
    task_id: str
    attempt_id: str
    attempt_context_artifact: dict[str, Any]
    event_head_id: str
    event_head_sha256: str
    execution_release_id: str
    execution_release_sha256: str
    execution_release_artifact: dict[str, Any]
    decision_id: str
    decision_artifact: dict[str, Any]
    recovery_decision_artifacts: tuple[dict[str, Any], ...]
    search_manifest_artifact: dict[str, Any] | None
    citation_manifest_artifact: dict[str, Any] | None
    terminal_class: EvidenceNetworkTerminalClass
    search_status: str | None
    citation_status: str | None
    request_count: int
    network_generations: dict[str, int]
    credential_scan_passed: bool
    normalized_failure_code: str | None
    completed_at_utc: str
    query_semantic_validation_artifact: dict[str, Any] | None = None
    query_semantic_status: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["terminal_class"] = self.terminal_class.value
        payload["recovery_decision_artifacts"] = [
            dict(item) for item in self.recovery_decision_artifacts
        ]
        return _project_versioned_payload(
            payload,
            schema_version=self.schema_version,
            fields_by_version=_TERMINAL_FIELDS_BY_VERSION,
            artifact_name="Evidence network terminal",
        )


@dataclass(frozen=True, slots=True)
class EvidenceNetworkAttemptBundle:
    context: EvidenceNetworkAttemptContext
    context_artifact: dict[str, Any]
    events: tuple[EvidenceNetworkAttemptEvent, ...]
    events_artifact: dict[str, Any]
    terminal: EvidenceNetworkTerminal | None
    terminal_artifact: dict[str, Any] | None
    artifact_index: dict[str, Any] | None
    artifact_index_artifact: dict[str, Any] | None


_EVENT_FIELDS_V0_1 = frozenset(
    {
        "schema_version",
        "event_id",
        "event_sha256",
        "task_id",
        "attempt_id",
        "sequence",
        "event_type",
        "occurred_at_utc",
        "previous_event_id",
        "previous_event_sha256",
        "operation_kind",
        "generation",
        "operation_request_sha256",
        "result_artifact",
        "recovery_decision_artifact",
        "normalized_failure_code",
    }
)
_EVENT_FIELDS_BY_VERSION = {
    "0.1.0": _EVENT_FIELDS_V0_1,
    "0.2.0": _EVENT_FIELDS_V0_1 | {"query_semantic_validation_artifact"},
}
_TERMINAL_FIELDS_V0_1 = frozenset(
    {
        "schema_version",
        "terminal_id",
        "terminal_sha256",
        "task_id",
        "attempt_id",
        "attempt_context_artifact",
        "event_head_id",
        "event_head_sha256",
        "execution_release_id",
        "execution_release_sha256",
        "execution_release_artifact",
        "decision_id",
        "decision_artifact",
        "recovery_decision_artifacts",
        "search_manifest_artifact",
        "citation_manifest_artifact",
        "terminal_class",
        "search_status",
        "citation_status",
        "request_count",
        "network_generations",
        "credential_scan_passed",
        "normalized_failure_code",
        "completed_at_utc",
    }
)
_TERMINAL_FIELDS_BY_VERSION = {
    "0.1.0": _TERMINAL_FIELDS_V0_1,
    "0.2.0": _TERMINAL_FIELDS_V0_1
    | {"query_semantic_validation_artifact", "query_semantic_status"},
}


def _project_versioned_payload(
    payload: dict[str, Any],
    *,
    schema_version: str,
    fields_by_version: dict[str, frozenset[str]],
    artifact_name: str,
) -> dict[str, Any]:
    fields = fields_by_version.get(schema_version)
    if fields is None:
        raise EvidenceNetworkAttemptError(f"Unsupported {artifact_name} schema version")
    known_fields = set().union(*fields_by_version.values())
    if set(payload) != known_fields or not fields <= set(payload):
        raise EvidenceNetworkAttemptError(
            f"{artifact_name} dataclass fields differ from version projection"
        )
    return {key: value for key, value in payload.items() if key in fields}


def build_evidence_network_attempt_context(
    *,
    release_bundle: EvidenceNetworkReleaseBundle,
    source_action_intent_event_id: str,
    source_action_key_sha256: str,
    started_at_utc: str,
) -> EvidenceNetworkAttemptContext:
    """Build the time-stable identity for execution generation one."""

    release = release_bundle.release
    if release.release_status != "READY_FOR_NETWORK_EXECUTION":
        raise EvidenceNetworkAttemptError("Blocked release cannot create an attempt")
    if not _CONTROL_EVENT_ID.fullmatch(source_action_intent_event_id):
        raise EvidenceNetworkAttemptError("Invalid source control intent event ID")
    _require_sha(source_action_key_sha256, "source_action_key_sha256")
    _validate_utc(started_at_utc)
    attempt_id = derive_evidence_network_attempt_id(release_bundle)
    identity = {
        "task_id": release.task_id,
        "control_session_id": release.control_session_id,
        "source_action_intent_event_id": source_action_intent_event_id,
        "source_action_key_sha256": source_action_key_sha256,
        "evidence_entry_bundle_id": release.evidence_entry_bundle_id,
        "evidence_entry_index_artifact": release.evidence_entry_index_artifact,
        "decision_id": release.decision_id,
        "decision_artifact": release.decision_artifact,
        "execution_release_id": release.release_id,
        "execution_release_sha256": release.release_sha256,
        "execution_release_artifact": release_bundle.release_artifact,
        "execution_request_sha256": release.execution_request_sha256,
        "attempt_number": release.execution_attempt_number,
        "initial_generation": 1,
    }
    context_schema_version = "0.2.0" if release.schema_version in {"0.2.0", "0.3.0"} else "0.1.0"
    body = {
        "schema_version": context_schema_version,
        "attempt_id": attempt_id,
        **identity,
        "started_at_utc": started_at_utc,
    }
    context_sha256 = hashlib.sha256(_canonical(body)).hexdigest()
    return EvidenceNetworkAttemptContext(
        schema_version=context_schema_version,
        attempt_id=attempt_id,
        context_sha256=context_sha256,
        task_id=release.task_id,
        control_session_id=release.control_session_id,
        source_action_intent_event_id=source_action_intent_event_id,
        source_action_key_sha256=source_action_key_sha256,
        evidence_entry_bundle_id=release.evidence_entry_bundle_id,
        evidence_entry_index_artifact=dict(release.evidence_entry_index_artifact),
        decision_id=release.decision_id,
        decision_artifact=dict(release.decision_artifact),
        execution_release_id=release.release_id,
        execution_release_sha256=release.release_sha256,
        execution_release_artifact=dict(release_bundle.release_artifact),
        execution_request_sha256=release.execution_request_sha256,
        attempt_number=release.execution_attempt_number,
        initial_generation=1,
        started_at_utc=started_at_utc,
    )


def derive_evidence_network_attempt_id(
    release_bundle: EvidenceNetworkReleaseBundle,
) -> str:
    """Derive a pre-intent attempt ID in a domain separate from action keys."""

    release = release_bundle.release
    if release.release_status != "READY_FOR_NETWORK_EXECUTION":
        raise EvidenceNetworkAttemptError("Blocked release cannot derive an attempt ID")
    return _attempt_id_from_parts(
        task_id=release.task_id,
        control_session_id=release.control_session_id,
        evidence_entry_bundle_id=release.evidence_entry_bundle_id,
        evidence_entry_index_artifact=release.evidence_entry_index_artifact,
        decision_id=release.decision_id,
        decision_artifact=release.decision_artifact,
        execution_release_id=release.release_id,
        execution_release_sha256=release.release_sha256,
        execution_release_artifact=release_bundle.release_artifact,
        execution_request_sha256=release.execution_request_sha256,
        attempt_number=release.execution_attempt_number,
    )


def _attempt_id_from_parts(
    *,
    task_id: str,
    control_session_id: str,
    evidence_entry_bundle_id: str,
    evidence_entry_index_artifact: dict[str, Any],
    decision_id: str,
    decision_artifact: dict[str, Any],
    execution_release_id: str,
    execution_release_sha256: str,
    execution_release_artifact: dict[str, Any],
    execution_request_sha256: str,
    attempt_number: int,
) -> str:
    preimage = {
        "domain": "pca.evidence.network_attempt_id",
        "identity_schema_version": "0.1.0",
        "task_id": task_id,
        "control_session_id": control_session_id,
        "evidence_entry_bundle_id": evidence_entry_bundle_id,
        "evidence_entry_index_artifact": evidence_entry_index_artifact,
        "decision_id": decision_id,
        "decision_artifact": decision_artifact,
        "execution_release_id": execution_release_id,
        "execution_release_sha256": execution_release_sha256,
        "execution_release_artifact": execution_release_artifact,
        "execution_request_sha256": execution_request_sha256,
        "attempt_number": attempt_number,
    }
    return "evidence_network_attempt_" + hashlib.sha256(_canonical(preimage)).hexdigest()[:16]


class EvidenceNetworkAttemptStore:
    """Persist one single-writer context, journal, and terminal bundle."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def start(
        self,
        context: EvidenceNetworkAttemptContext,
    ) -> EvidenceNetworkAttemptBundle:
        _validate_context_identity(context)
        _validate_schema(
            context.to_dict(),
            _attempt_schema_path(
                self._schemas,
                "evidence_network_attempt_context",
                context.schema_version,
            ),
        )
        collection = self._collection(context.task_id)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=EvidenceNetworkAttemptError,
            invalid_directory_message="Evidence network attempt directory is unsafe",
            create=True,
        )
        with FileLock(
            collection / ".attempts.lock",
            error_type=EvidenceNetworkAttemptError,
            invalid_lock_message="Evidence network attempts lock is unsafe",
        ):
            target = collection / context.attempt_id
            if target.exists():
                existing = self.load(
                    task_id=context.task_id,
                    attempt_id=context.attempt_id,
                )
                if existing.context != context:
                    raise EvidenceNetworkAttemptError(
                        "Evidence network attempt ID collided with different context"
                    )
                return existing
            started = _new_event(
                context=context,
                prior=(),
                event_type=EvidenceNetworkAttemptEventType.ATTEMPT_STARTED,
                occurred_at_utc=context.started_at_utc,
                operation_kind=None,
                generation=None,
                operation_request_sha256=None,
                result_artifact=None,
                recovery_decision_artifact=None,
                normalized_failure_code=None,
            )
            context_content = _canonical(context.to_dict())
            event_content = _canonical(started.to_dict())
            _reject_credentials(context_content)
            _reject_credentials(event_content)
            _validate_schema(
                started.to_dict(),
                _attempt_schema_path(
                    self._schemas,
                    "evidence_network_attempt_event",
                    started.schema_version,
                ),
            )
            staging = Path(
                tempfile.mkdtemp(
                    prefix=f".{context.attempt_id}.",
                    dir=collection,
                )
            )
            os.chmod(staging, 0o700)
            try:
                write_private(staging / _CONTEXT_FILE, context_content)
                write_private(staging / _EVENTS_FILE, event_content)
                write_private(staging / _ATTEMPT_LOCK, b"")
                fsync_directory(staging)
                os.replace(staging, target)
                fsync_directory(collection)
            except BaseException:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
        return self.load(task_id=context.task_id, attempt_id=context.attempt_id)

    def append_event(
        self,
        *,
        context: EvidenceNetworkAttemptContext,
        event_type: EvidenceNetworkAttemptEventType | str,
        occurred_at_utc: str,
        operation_kind: EvidenceNetworkOperationKind | str | None = None,
        generation: int | None = None,
        operation_request_sha256: str | None = None,
        result_artifact: dict[str, Any] | None = None,
        recovery_decision_artifact: dict[str, Any] | None = None,
        normalized_failure_code: str | None = None,
        query_semantic_validation_artifact: dict[str, Any] | None = None,
    ) -> EvidenceNetworkAttemptEvent:
        _validate_context_identity(context)
        try:
            normalized_type = EvidenceNetworkAttemptEventType(event_type)
            normalized_operation = (
                EvidenceNetworkOperationKind(operation_kind) if operation_kind is not None else None
            )
        except ValueError as error:
            raise EvidenceNetworkAttemptError("Unsupported attempt journal event") from error
        _validate_utc(occurred_at_utc)
        target = self._target(context.task_id, context.attempt_id)
        self._verify_target(target, allow_terminal=True)
        with FileLock(
            target / _ATTEMPT_LOCK,
            error_type=EvidenceNetworkAttemptError,
            invalid_lock_message="Evidence network attempt lock is unsafe",
            create=False,
        ):
            loaded = self._load_unlocked(
                context.task_id,
                context.attempt_id,
                repair_incomplete_terminal=True,
            )
            if loaded.context != context:
                raise EvidenceNetworkAttemptError("Attempt context changed before append")
            if loaded.terminal is not None:
                raise EvidenceNetworkAttemptError("Terminal attempt journal is immutable")
            event = _new_event(
                context=context,
                prior=loaded.events,
                event_type=normalized_type,
                occurred_at_utc=occurred_at_utc,
                operation_kind=normalized_operation,
                generation=generation,
                operation_request_sha256=operation_request_sha256,
                result_artifact=(dict(result_artifact) if result_artifact else None),
                recovery_decision_artifact=(
                    dict(recovery_decision_artifact) if recovery_decision_artifact else None
                ),
                normalized_failure_code=normalized_failure_code,
                query_semantic_validation_artifact=(
                    dict(query_semantic_validation_artifact)
                    if query_semantic_validation_artifact
                    else None
                ),
            )
            self._validate_semantic_journal(
                context=context,
                events=(*loaded.events, event),
            )
            content = _canonical(event.to_dict())
            _reject_credentials(content)
            _validate_schema(
                event.to_dict(),
                _attempt_schema_path(
                    self._schemas,
                    "evidence_network_attempt_event",
                    event.schema_version,
                ),
            )
            _append_private(target / _EVENTS_FILE, content)
            fsync_directory(target)
            return event

    def authorize_repeat(
        self,
        *,
        context: EvidenceNetworkAttemptContext,
        operation_kind: EvidenceNetworkOperationKind | str,
        source_generation: int,
        operation_request_sha256: str,
        operator_id: str,
        decision_reason: str,
        authorized_at_utc: str,
    ) -> EvidenceNetworkRecoveryDecisionBundle:
        """Authorize exactly one repeat of the unresolved preceding read request."""

        _validate_context_identity(context)
        try:
            normalized_operation = EvidenceNetworkOperationKind(operation_kind)
        except ValueError as error:
            raise EvidenceNetworkAttemptError("Unsupported recovery operation kind") from error
        _require_sha(operation_request_sha256, "operation_request_sha256")
        _validate_utc(authorized_at_utc)
        normalized_operator = _required_text(operator_id, "operator_id")
        normalized_reason = _required_text(decision_reason, "decision_reason")
        target = self._target(context.task_id, context.attempt_id)
        self._verify_target(target, allow_terminal=True)
        with FileLock(
            target / _ATTEMPT_LOCK,
            error_type=EvidenceNetworkAttemptError,
            invalid_lock_message="Evidence network attempt lock is unsafe",
            create=False,
        ):
            loaded = self._load_unlocked(
                context.task_id,
                context.attempt_id,
                repair_incomplete_terminal=True,
            )
            if loaded.context != context:
                raise EvidenceNetworkAttemptError(
                    "Attempt context changed before recovery authorization"
                )
            if loaded.terminal is not None or not loaded.events:
                raise EvidenceNetworkAttemptError(
                    "Recovery authorization requires a pending attempt"
                )
            head = loaded.events[-1]
            if (
                head.event_type is EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED
                and head.recovery_decision_artifact is not None
            ):
                existing, decision_artifact = _load_recovery_decision_artifact(
                    target=target,
                    context=context,
                    artifact=head.recovery_decision_artifact,
                    schema_root=self._schemas,
                )
                if (
                    existing.operation_kind is normalized_operation
                    and existing.source_generation == source_generation
                    and existing.operation_request_sha256 == operation_request_sha256
                    and existing.operator_id == normalized_operator
                    and existing.decision_reason == normalized_reason
                ):
                    return EvidenceNetworkRecoveryDecisionBundle(
                        decision=existing,
                        decision_artifact=decision_artifact,
                        authorization_event=head,
                    )
                raise EvidenceNetworkAttemptError(
                    "Pending attempt already has different recovery authority"
                )
            if (
                head.event_type
                not in {
                    EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
                    EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
                }
                or head.operation_kind is not normalized_operation
                or head.generation != source_generation
                or head.operation_request_sha256 != operation_request_sha256
            ):
                raise EvidenceNetworkAttemptError(
                    "Recovery authorization does not match the unresolved request"
                )
            decision = _build_recovery_decision(
                context=context,
                source_event=head,
                operator_id=normalized_operator,
                decision_reason=normalized_reason,
                authorized_at_utc=authorized_at_utc,
            )
            directory = target / _RECOVERY_DIR
            if not directory.exists():
                directory.mkdir(mode=0o700)
                fsync_directory(target)
            _verify_recovery_directory(directory)
            decision_path = directory / f"{decision.recovery_decision_id}.json"
            if decision_path.exists():
                existing_payload, existing_content = _read_json(decision_path)
                _validate_schema(
                    existing_payload,
                    self._schemas / "evidence_network_recovery_decision.schema.json",
                )
                existing = _recovery_decision_from_dict(existing_payload)
                if _recovery_identity(existing) != _recovery_identity(decision):
                    raise EvidenceNetworkAttemptError(
                        "Recovery decision ID collided with different authority"
                    )
                decision = existing
                decision_content = existing_content
            else:
                decision_content = _canonical(decision.to_dict())
                _reject_credentials(decision_content)
                _validate_schema(
                    decision.to_dict(),
                    self._schemas / "evidence_network_recovery_decision.schema.json",
                )
                write_private(decision_path, decision_content)
                fsync_directory(directory)
            decision_artifact = artifact_reference(
                artifact_type="evidence_network_recovery_decision",
                relative_path=(
                    Path(context.task_id)
                    / "evidence_network_attempts"
                    / context.attempt_id
                    / _RECOVERY_DIR
                    / decision_path.name
                ).as_posix(),
                content=decision_content,
            )
            event = _new_event(
                context=context,
                prior=loaded.events,
                event_type=(EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED),
                occurred_at_utc=decision.authorized_at_utc,
                operation_kind=decision.operation_kind,
                generation=decision.authorized_generation,
                operation_request_sha256=decision.operation_request_sha256,
                result_artifact=None,
                recovery_decision_artifact=decision_artifact,
                normalized_failure_code=None,
            )
            event_content = _canonical(event.to_dict())
            _reject_credentials(event_content)
            _validate_schema(
                event.to_dict(),
                _attempt_schema_path(
                    self._schemas,
                    "evidence_network_attempt_event",
                    event.schema_version,
                ),
            )
            _append_private(target / _EVENTS_FILE, event_content)
            fsync_directory(target)
            return EvidenceNetworkRecoveryDecisionBundle(
                decision=decision,
                decision_artifact=decision_artifact,
                authorization_event=event,
            )

    def publish_terminal(
        self,
        *,
        context: EvidenceNetworkAttemptContext,
        terminal_class: EvidenceNetworkTerminalClass | str,
        completed_at_utc: str,
        search_manifest_artifact: dict[str, Any] | None = None,
        citation_manifest_artifact: dict[str, Any] | None = None,
        search_status: str | None = None,
        citation_status: str | None = None,
        request_count: int = 0,
        network_generations: dict[str, int] | None = None,
        normalized_failure_code: str | None = None,
        query_semantic_validation_artifact: dict[str, Any] | None = None,
        query_semantic_status: str | None = None,
    ) -> EvidenceNetworkAttemptBundle:
        _validate_context_identity(context)
        try:
            normalized_class = EvidenceNetworkTerminalClass(terminal_class)
        except ValueError as error:
            raise EvidenceNetworkAttemptError("Unsupported attempt terminal class") from error
        _validate_utc(completed_at_utc)
        if request_count < 0:
            raise EvidenceNetworkAttemptError("request_count cannot be negative")
        target = self._target(context.task_id, context.attempt_id)
        self._verify_target(target, allow_terminal=True)
        with FileLock(
            target / _ATTEMPT_LOCK,
            error_type=EvidenceNetworkAttemptError,
            invalid_lock_message="Evidence network attempt lock is unsafe",
            create=False,
        ):
            loaded = self._load_unlocked(
                context.task_id,
                context.attempt_id,
                repair_incomplete_terminal=True,
            )
            if loaded.context != context:
                raise EvidenceNetworkAttemptError("Attempt context changed before terminal")
            if loaded.terminal is not None:
                expected = _build_terminal(
                    bundle=loaded,
                    terminal_class=normalized_class,
                    completed_at_utc=completed_at_utc,
                    search_manifest_artifact=search_manifest_artifact,
                    citation_manifest_artifact=citation_manifest_artifact,
                    search_status=search_status,
                    citation_status=citation_status,
                    request_count=request_count,
                    network_generations=network_generations or {},
                    normalized_failure_code=normalized_failure_code,
                    query_semantic_validation_artifact=(query_semantic_validation_artifact),
                    query_semantic_status=query_semantic_status,
                )
                if loaded.terminal != expected:
                    raise EvidenceNetworkAttemptError(
                        "Evidence network terminal already exists with different content"
                    )
                return loaded
            if not loaded.events or loaded.events[-1].event_type not in {
                EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
                EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
            }:
                raise EvidenceNetworkAttemptError(
                    "Attempt terminal requires a completed or failed journal head"
                )
            semantic = self._validate_semantic_journal(
                context=context,
                events=loaded.events,
            )
            if context.schema_version == "0.2.0" and semantic is not None:
                semantic_artifact, semantic_status = semantic
                if (
                    query_semantic_validation_artifact != semantic_artifact
                    or query_semantic_status != semantic_status
                ):
                    raise EvidenceNetworkAttemptError(
                        "Attempt terminal differs from query semantic authority"
                    )
            terminal = _build_terminal(
                bundle=loaded,
                terminal_class=normalized_class,
                completed_at_utc=completed_at_utc,
                search_manifest_artifact=search_manifest_artifact,
                citation_manifest_artifact=citation_manifest_artifact,
                search_status=search_status,
                citation_status=citation_status,
                request_count=request_count,
                network_generations=network_generations or {},
                normalized_failure_code=normalized_failure_code,
                query_semantic_validation_artifact=(query_semantic_validation_artifact),
                query_semantic_status=query_semantic_status,
            )
            terminal_content = _canonical(terminal.to_dict())
            _reject_credentials(terminal_content)
            _validate_schema(
                terminal.to_dict(),
                _attempt_schema_path(
                    self._schemas,
                    "evidence_network_terminal",
                    terminal.schema_version,
                ),
            )
            terminal_artifact = artifact_reference(
                artifact_type="evidence_network_terminal",
                relative_path=self._relative(context, _TERMINAL_FILE),
                content=terminal_content,
            )
            index = _artifact_index(loaded, terminal_artifact)
            _validate_schema(
                index, self._schemas / "evidence_network_attempt_artifact_index.schema.json"
            )
            _publish_attempt_files(
                target=target,
                contents={
                    _TERMINAL_FILE: terminal_content,
                    _INDEX_FILE: _canonical(index),
                },
            )
            return self._load_unlocked(
                context.task_id,
                context.attempt_id,
                repair_incomplete_terminal=True,
            )

    def load(self, *, task_id: str, attempt_id: str) -> EvidenceNetworkAttemptBundle:
        target = self._target(task_id, attempt_id)
        self._verify_target(target, allow_terminal=True)
        repair_incomplete_terminal = (target / _TERMINAL_FILE).exists() and not (
            target / _INDEX_FILE
        ).exists()
        with FileLock(
            target / _ATTEMPT_LOCK,
            error_type=EvidenceNetworkAttemptError,
            invalid_lock_message="Evidence network attempt lock is unsafe",
            create=False,
            shared=not repair_incomplete_terminal,
        ):
            return self._load_unlocked(
                task_id,
                attempt_id,
                repair_incomplete_terminal=repair_incomplete_terminal,
            )

    def _load_unlocked(
        self,
        task_id: str,
        attempt_id: str,
        *,
        repair_incomplete_terminal: bool,
    ) -> EvidenceNetworkAttemptBundle:
        target = self._target(task_id, attempt_id)
        self._verify_target(target, allow_terminal=True)
        context_payload, context_content = _read_json(target / _CONTEXT_FILE)
        _validate_schema(
            context_payload,
            _attempt_schema_path(
                self._schemas,
                "evidence_network_attempt_context",
                str(context_payload.get("schema_version")),
            ),
        )
        context = _context_from_dict(context_payload)
        _validate_context_identity(context)
        if context.task_id != task_id or context.attempt_id != attempt_id:
            raise EvidenceNetworkAttemptError("Attempt path identity drifted")
        events_content = _read_bytes(target / _EVENTS_FILE, allow_empty=True)
        events = _read_events(events_content, context=context, schema_root=self._schemas)
        semantic = self._validate_semantic_journal(context=context, events=events)
        for position, event in enumerate(events):
            if event.event_type is not (EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED):
                continue
            if position == 0 or event.recovery_decision_artifact is None:
                raise EvidenceNetworkAttemptError("Recovery journal event lacks its source request")
            decision, artifact = _load_recovery_decision_artifact(
                target=target,
                context=context,
                artifact=event.recovery_decision_artifact,
                schema_root=self._schemas,
            )
            source = events[position - 1]
            if (
                artifact != event.recovery_decision_artifact
                or decision.source_event_id != source.event_id
                or decision.source_event_sha256 != source.event_sha256
                or decision.operation_kind is not event.operation_kind
                or decision.authorized_generation != event.generation
                or decision.operation_request_sha256 != event.operation_request_sha256
            ):
                raise EvidenceNetworkAttemptError(
                    "Recovery decision differs from its journal authority"
                )
        context_artifact = artifact_reference(
            artifact_type="evidence_network_attempt_context",
            relative_path=self._relative(context, _CONTEXT_FILE),
            content=context_content,
        )
        events_artifact = _journal_reference(context, events_content)
        terminal: EvidenceNetworkTerminal | None = None
        terminal_artifact: dict[str, Any] | None = None
        index: dict[str, Any] | None = None
        index_artifact: dict[str, Any] | None = None
        terminal_exists = (target / _TERMINAL_FILE).exists()
        index_exists = (target / _INDEX_FILE).exists()
        if terminal_exists or index_exists:
            if index_exists and not terminal_exists:
                raise EvidenceNetworkAttemptError("Attempt terminal bundle is incomplete")
            terminal_payload, terminal_content = _read_json(target / _TERMINAL_FILE)
            _validate_schema(
                terminal_payload,
                _attempt_schema_path(
                    self._schemas,
                    "evidence_network_terminal",
                    str(terminal_payload.get("schema_version")),
                ),
            )
            terminal = _terminal_from_dict(terminal_payload)
            _validate_terminal_identity(terminal, context=context, events=events)
            if context.schema_version == "0.2.0":
                expected_artifact, expected_status = (
                    semantic if semantic is not None else (None, None)
                )
                if (
                    terminal.query_semantic_validation_artifact != expected_artifact
                    or terminal.query_semantic_status != expected_status
                ):
                    raise EvidenceNetworkAttemptError(
                        "Attempt terminal query semantic binding drifted"
                    )
            terminal_artifact = artifact_reference(
                artifact_type="evidence_network_terminal",
                relative_path=self._relative(context, _TERMINAL_FILE),
                content=terminal_content,
            )
            base = EvidenceNetworkAttemptBundle(
                context=context,
                context_artifact=context_artifact,
                events=events,
                events_artifact=events_artifact,
                terminal=None,
                terminal_artifact=None,
                artifact_index=None,
                artifact_index_artifact=None,
            )
            expected_index = _artifact_index(base, terminal_artifact)
            if not index_exists:
                if not repair_incomplete_terminal:
                    raise EvidenceNetworkAttemptError(
                        "Attempt terminal bundle requires exclusive repair"
                    )
                _validate_schema(
                    expected_index,
                    self._schemas / "evidence_network_attempt_artifact_index.schema.json",
                )
                index_content = _canonical(expected_index)
                _publish_attempt_files(
                    target=target,
                    contents={_INDEX_FILE: index_content},
                )
                index = expected_index
            else:
                index, index_content = _read_json(target / _INDEX_FILE)
                _validate_schema(
                    index,
                    self._schemas / "evidence_network_attempt_artifact_index.schema.json",
                )
            if index != expected_index:
                raise EvidenceNetworkAttemptError("Attempt Artifact index drifted")
            index_artifact = artifact_reference(
                artifact_type="evidence_network_attempt_artifact_index",
                relative_path=self._relative(context, _INDEX_FILE),
                content=index_content,
            )
        return EvidenceNetworkAttemptBundle(
            context=context,
            context_artifact=context_artifact,
            events=events,
            events_artifact=events_artifact,
            terminal=terminal,
            terminal_artifact=terminal_artifact,
            artifact_index=index,
            artifact_index_artifact=index_artifact,
        )

    def _validate_semantic_journal(
        self,
        *,
        context: EvidenceNetworkAttemptContext,
        events: tuple[EvidenceNetworkAttemptEvent, ...],
    ) -> tuple[dict[str, Any], str] | None:
        semantic_positions = tuple(
            position
            for position, event in enumerate(events)
            if event.event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND
        )
        if context.schema_version == "0.1.0":
            if semantic_positions:
                raise EvidenceNetworkAttemptError("Legacy attempt journal contains query semantics")
            return None
        if context.schema_version != "0.2.0":
            raise EvidenceNetworkAttemptError("Unsupported attempt journal version")
        if not semantic_positions:
            return None
        if len(semantic_positions) != 1:
            raise EvidenceNetworkAttemptError(
                "Attempt journal requires one query semantic validation"
            )
        position = semantic_positions[0]
        event = events[position]
        artifact = event.query_semantic_validation_artifact
        if artifact is None or artifact.get("artifact_type") != (
            "query_semantic_validation_report"
        ):
            raise EvidenceNetworkAttemptError(
                "Query semantic journal event lacks its report Artifact"
            )
        relative = Path(str(artifact.get("relative_path", "")))
        if (
            relative.is_absolute()
            or relative.name != "query_semantic_validation_report.json"
            or len(relative.parts) < 4
            or relative.parts[0] != context.task_id
            or relative.parts[-3] != "query_semantic_validations"
        ):
            raise EvidenceNetworkAttemptError(
                "Query semantic report path differs from attempt authority"
            )
        from pca_research_agent.evidence.query_semantics import (
            QuerySemanticValidationMode,
            QuerySemanticValidationStore,
        )

        bundle = QuerySemanticValidationStore(self._root).load(
            task_id=context.task_id,
            validation_id=relative.parent.name,
        )
        report = bundle.report
        if (
            artifact != bundle.report_artifact
            or report.validation_mode is not QuerySemanticValidationMode.PROSPECTIVE_GATE
            or report.task_id != context.task_id
            or report.attempt_id != context.attempt_id
            or report.generation != event.generation
            or report.execution_release_id != context.execution_release_id
            or report.execution_release_sha256 != context.execution_release_sha256
            or report.execution_release_artifact != context.execution_release_artifact
            or position == 0
            or report.search_manifest_artifact != events[position - 1].result_artifact
        ):
            raise EvidenceNetworkAttemptError(
                "Query semantic report differs from attempt authority"
            )
        if position + 1 < len(events):
            following = events[position + 1]
            if (
                following.event_type is EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED
                and report.status.value != "PASS"
            ):
                raise EvidenceNetworkAttemptError("Non-PASS query semantics cannot start Citation")
        return dict(bundle.report_artifact), report.status.value

    def _collection(self, task_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id):
            raise EvidenceNetworkAttemptError("Invalid Evidence network task ID")
        return self._root / task_id / "evidence_network_attempts"

    def _target(self, task_id: str, attempt_id: str) -> Path:
        if not _ATTEMPT_ID.fullmatch(attempt_id):
            raise EvidenceNetworkAttemptError("Invalid Evidence network attempt ID")
        return self._collection(task_id) / attempt_id

    def _verify_target(self, target: Path, *, allow_terminal: bool) -> None:
        ensure_private_directory_chain(
            self._root,
            target,
            error_type=EvidenceNetworkAttemptError,
            invalid_directory_message="Evidence network attempt bundle is unsafe",
            create=False,
        )
        names = {item.name for item in target.iterdir()}
        if _RECOVERY_DIR in names:
            _verify_recovery_directory(target / _RECOVERY_DIR)
            names.remove(_RECOVERY_DIR)
        observed = frozenset(names)
        allowed = {_BASE_FILES}
        if allow_terminal:
            allowed.update({_RECOVERABLE_TERMINAL_FILES, _TERMINAL_FILES})
        if observed not in allowed:
            raise EvidenceNetworkAttemptError("Evidence network attempt file set changed")

    @staticmethod
    def _relative(context: EvidenceNetworkAttemptContext, name: str) -> str:
        return (
            Path(context.task_id) / "evidence_network_attempts" / context.attempt_id / name
        ).as_posix()


def _build_recovery_decision(
    *,
    context: EvidenceNetworkAttemptContext,
    source_event: EvidenceNetworkAttemptEvent,
    operator_id: str,
    decision_reason: str,
    authorized_at_utc: str,
) -> EvidenceNetworkRecoveryDecision:
    if (
        source_event.operation_kind is None
        or source_event.generation is None
        or source_event.operation_request_sha256 is None
    ):
        raise EvidenceNetworkAttemptError("Recovery source event lacks a complete request identity")
    identity = {
        "task_id": context.task_id,
        "attempt_id": context.attempt_id,
        "attempt_context_sha256": context.context_sha256,
        "source_event_id": source_event.event_id,
        "source_event_sha256": source_event.event_sha256,
        "operation_kind": source_event.operation_kind.value,
        "source_generation": source_event.generation,
        "authorized_generation": source_event.generation + 1,
        "operation_request_sha256": source_event.operation_request_sha256,
        "action": "ALLOW_REPEAT_READ_ONLY_REQUEST",
        "operator_id": operator_id,
        "operator_assurance": "SELF_ASSERTED_LOCAL_OPERATOR",
        "decision_reason": decision_reason,
    }
    recovery_id = (
        "evidence_network_recovery_" + hashlib.sha256(_canonical(identity)).hexdigest()[:16]
    )
    body = {
        "schema_version": "0.1.0",
        "recovery_decision_id": recovery_id,
        **identity,
        "authorized_at_utc": authorized_at_utc,
    }
    decision_sha256 = hashlib.sha256(_canonical(body)).hexdigest()
    return EvidenceNetworkRecoveryDecision(
        schema_version="0.1.0",
        recovery_decision_id=recovery_id,
        decision_sha256=decision_sha256,
        task_id=context.task_id,
        attempt_id=context.attempt_id,
        attempt_context_sha256=context.context_sha256,
        source_event_id=source_event.event_id,
        source_event_sha256=source_event.event_sha256,
        operation_kind=source_event.operation_kind,
        source_generation=source_event.generation,
        authorized_generation=source_event.generation + 1,
        operation_request_sha256=source_event.operation_request_sha256,
        action="ALLOW_REPEAT_READ_ONLY_REQUEST",
        operator_id=operator_id,
        operator_assurance="SELF_ASSERTED_LOCAL_OPERATOR",
        decision_reason=decision_reason,
        authorized_at_utc=authorized_at_utc,
    )


def _recovery_identity(decision: EvidenceNetworkRecoveryDecision) -> dict[str, Any]:
    payload = decision.to_dict()
    payload.pop("decision_sha256")
    payload.pop("authorized_at_utc")
    return payload


def _recovery_decision_from_dict(
    payload: dict[str, Any],
) -> EvidenceNetworkRecoveryDecision:
    try:
        decision = EvidenceNetworkRecoveryDecision(
            schema_version=str(payload["schema_version"]),
            recovery_decision_id=str(payload["recovery_decision_id"]),
            decision_sha256=str(payload["decision_sha256"]),
            task_id=str(payload["task_id"]),
            attempt_id=str(payload["attempt_id"]),
            attempt_context_sha256=str(payload["attempt_context_sha256"]),
            source_event_id=str(payload["source_event_id"]),
            source_event_sha256=str(payload["source_event_sha256"]),
            operation_kind=EvidenceNetworkOperationKind(str(payload["operation_kind"])),
            source_generation=int(payload["source_generation"]),
            authorized_generation=int(payload["authorized_generation"]),
            operation_request_sha256=str(payload["operation_request_sha256"]),
            action=str(payload["action"]),
            operator_id=str(payload["operator_id"]),
            operator_assurance=str(payload["operator_assurance"]),
            decision_reason=str(payload["decision_reason"]),
            authorized_at_utc=str(payload["authorized_at_utc"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceNetworkAttemptError("Malformed recovery decision") from error
    body = decision.to_dict()
    observed = body.pop("decision_sha256")
    if (
        not _RECOVERY_ID.fullmatch(decision.recovery_decision_id)
        or hashlib.sha256(_canonical(body)).hexdigest() != observed
        or decision.authorized_generation != decision.source_generation + 1
        or decision.action != "ALLOW_REPEAT_READ_ONLY_REQUEST"
        or decision.operator_assurance != "SELF_ASSERTED_LOCAL_OPERATOR"
    ):
        raise EvidenceNetworkAttemptError("Recovery decision identity drifted")
    _validate_utc(decision.authorized_at_utc)
    return decision


def _verify_recovery_directory(path: Path) -> None:
    try:
        metadata = path.lstat()
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISDIR(metadata.st_mode)
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise OSError
        for item in path.iterdir():
            if not item.name.endswith(".json") or not _RECOVERY_ID.fullmatch(item.name[:-5]):
                raise OSError
            file_metadata = item.lstat()
            if (
                not stat.S_ISREG(file_metadata.st_mode)
                or file_metadata.st_nlink != 1
                or stat.S_IMODE(file_metadata.st_mode) & 0o077
            ):
                raise OSError
    except OSError as error:
        raise EvidenceNetworkAttemptError(
            "Evidence network recovery decision directory is unsafe"
        ) from error


def _load_recovery_decision_artifact(
    *,
    target: Path,
    context: EvidenceNetworkAttemptContext,
    artifact: dict[str, Any],
    schema_root: Path,
) -> tuple[EvidenceNetworkRecoveryDecision, dict[str, Any]]:
    relative = artifact.get("relative_path")
    if not isinstance(relative, str):
        raise EvidenceNetworkAttemptError("Recovery Artifact path is invalid")
    name = Path(relative).name
    path = target / _RECOVERY_DIR / name
    payload, content = _read_json(path)
    _validate_schema(
        payload,
        schema_root / "evidence_network_recovery_decision.schema.json",
    )
    decision = _recovery_decision_from_dict(payload)
    expected_relative = (
        Path(context.task_id)
        / "evidence_network_attempts"
        / context.attempt_id
        / _RECOVERY_DIR
        / f"{decision.recovery_decision_id}.json"
    ).as_posix()
    expected = artifact_reference(
        artifact_type="evidence_network_recovery_decision",
        relative_path=expected_relative,
        content=content,
    )
    if artifact != expected or relative != expected_relative or path.name != name:
        raise EvidenceNetworkAttemptError("Recovery Artifact binding drifted")
    return decision, expected


def _new_event(
    *,
    context: EvidenceNetworkAttemptContext,
    prior: tuple[EvidenceNetworkAttemptEvent, ...],
    event_type: EvidenceNetworkAttemptEventType,
    occurred_at_utc: str,
    operation_kind: EvidenceNetworkOperationKind | None,
    generation: int | None,
    operation_request_sha256: str | None,
    result_artifact: dict[str, Any] | None,
    recovery_decision_artifact: dict[str, Any] | None,
    normalized_failure_code: str | None,
    query_semantic_validation_artifact: dict[str, Any] | None = None,
) -> EvidenceNetworkAttemptEvent:
    _validate_event_shape(
        event_type=event_type,
        operation_kind=operation_kind,
        generation=generation,
        operation_request_sha256=operation_request_sha256,
        result_artifact=result_artifact,
        recovery_decision_artifact=recovery_decision_artifact,
        normalized_failure_code=normalized_failure_code,
        query_semantic_validation_artifact=(query_semantic_validation_artifact),
        prior=prior,
        schema_version=context.schema_version,
    )
    previous = prior[-1] if prior else None
    body = {
        "schema_version": context.schema_version,
        "task_id": context.task_id,
        "attempt_id": context.attempt_id,
        "sequence": len(prior) + 1,
        "event_type": event_type.value,
        "occurred_at_utc": occurred_at_utc,
        "previous_event_id": previous.event_id if previous else None,
        "previous_event_sha256": previous.event_sha256 if previous else None,
        "operation_kind": operation_kind.value if operation_kind else None,
        "generation": generation,
        "operation_request_sha256": operation_request_sha256,
        "result_artifact": result_artifact,
        "recovery_decision_artifact": recovery_decision_artifact,
        "normalized_failure_code": normalized_failure_code,
    }
    if context.schema_version == "0.2.0":
        body["query_semantic_validation_artifact"] = query_semantic_validation_artifact
    digest = hashlib.sha256(_canonical(body)).hexdigest()
    return EvidenceNetworkAttemptEvent(
        schema_version=context.schema_version,
        event_id="evidence_network_event_" + digest[:16],
        event_sha256=digest,
        task_id=context.task_id,
        attempt_id=context.attempt_id,
        sequence=len(prior) + 1,
        event_type=event_type,
        occurred_at_utc=occurred_at_utc,
        previous_event_id=previous.event_id if previous else None,
        previous_event_sha256=previous.event_sha256 if previous else None,
        operation_kind=operation_kind,
        generation=generation,
        operation_request_sha256=operation_request_sha256,
        result_artifact=result_artifact,
        recovery_decision_artifact=recovery_decision_artifact,
        normalized_failure_code=normalized_failure_code,
        query_semantic_validation_artifact=(
            dict(query_semantic_validation_artifact) if query_semantic_validation_artifact else None
        ),
    )


def _validate_event_shape(
    *,
    event_type: EvidenceNetworkAttemptEventType,
    operation_kind: EvidenceNetworkOperationKind | None,
    generation: int | None,
    operation_request_sha256: str | None,
    result_artifact: dict[str, Any] | None,
    recovery_decision_artifact: dict[str, Any] | None,
    normalized_failure_code: str | None,
    query_semantic_validation_artifact: dict[str, Any] | None,
    prior: tuple[EvidenceNetworkAttemptEvent, ...],
    schema_version: str,
) -> None:
    if schema_version == "0.1.0":
        if (
            event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND
            or query_semantic_validation_artifact is not None
        ):
            raise EvidenceNetworkAttemptError("Legacy attempt journal cannot bind query semantics")
    elif schema_version != "0.2.0":
        raise EvidenceNetworkAttemptError("Unsupported attempt journal version")
    if not prior and event_type is not EvidenceNetworkAttemptEventType.ATTEMPT_STARTED:
        raise EvidenceNetworkAttemptError("First attempt event must be ATTEMPT_STARTED")
    if prior and event_type is EvidenceNetworkAttemptEventType.ATTEMPT_STARTED:
        raise EvidenceNetworkAttemptError("ATTEMPT_STARTED may occur only once")
    if prior and prior[-1].event_type in {
        EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
        EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
    }:
        raise EvidenceNetworkAttemptError("Attempt journal is already terminal")
    _validate_event_transition(
        prior=prior,
        event_type=event_type,
        operation_kind=operation_kind,
        generation=generation,
        operation_request_sha256=operation_request_sha256,
    )
    operation_events = {
        EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
        EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND,
        EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
        EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED,
    }
    if event_type in operation_events:
        if operation_kind is None or generation is None or generation < 1:
            raise EvidenceNetworkAttemptError("Operation event requires kind and generation")
        if operation_request_sha256 is None:
            raise EvidenceNetworkAttemptError("Operation event requires request hash")
        _require_sha(operation_request_sha256, "operation_request_sha256")
    elif any(value is not None for value in (operation_kind, generation, operation_request_sha256)):
        raise EvidenceNetworkAttemptError("Non-operation event cannot set operation fields")
    result_events = {
        EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND,
    }
    if (event_type in result_events) is not (result_artifact is not None):
        raise EvidenceNetworkAttemptError("Result Artifact does not match event type")
    if (event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND) is not (
        query_semantic_validation_artifact is not None
    ):
        raise EvidenceNetworkAttemptError("Query semantic Artifact does not match event type")
    if (event_type is EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED) is not (
        recovery_decision_artifact is not None
    ):
        raise EvidenceNetworkAttemptError("Recovery decision does not match event type")
    if event_type is EvidenceNetworkAttemptEventType.ATTEMPT_FAILED:
        if not normalized_failure_code:
            raise EvidenceNetworkAttemptError("Failed attempt requires a normalized code")
    elif normalized_failure_code is not None:
        raise EvidenceNetworkAttemptError("Only failed attempt may set a failure code")


def _validate_event_transition(
    *,
    prior: tuple[EvidenceNetworkAttemptEvent, ...],
    event_type: EvidenceNetworkAttemptEventType,
    operation_kind: EvidenceNetworkOperationKind | None,
    generation: int | None,
    operation_request_sha256: str | None,
) -> None:
    if not prior:
        return
    previous = prior[-1]
    legacy_allowed = {
        EvidenceNetworkAttemptEventType.ATTEMPT_STARTED: {
            EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
        EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED: {
            EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
            EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
        EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND: {
            EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
            EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
        EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED: {
            EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND,
            EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
        EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND: {
            EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
        EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED: {
            EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
            EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
    }
    semantic_allowed = {
        **legacy_allowed,
        EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND: {
            EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
        EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND: {
            EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
            EvidenceNetworkAttemptEventType.ATTEMPT_COMPLETED,
            EvidenceNetworkAttemptEventType.ATTEMPT_FAILED,
        },
    }
    allowed = semantic_allowed if previous.schema_version == "0.2.0" else legacy_allowed
    if event_type not in allowed.get(previous.event_type, set()):
        raise EvidenceNetworkAttemptError("Attempt journal event order is invalid")
    if event_type is EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED:
        if operation_kind is not EvidenceNetworkOperationKind.SEARCH:
            raise EvidenceNetworkAttemptError("Search request requires SEARCH operation")
        if previous.event_type is EvidenceNetworkAttemptEventType.ATTEMPT_STARTED:
            if generation != 1:
                raise EvidenceNetworkAttemptError("Initial Search generation must be one")
        else:
            _require_recovery_match(
                previous,
                operation_kind=operation_kind,
                generation=generation,
                operation_request_sha256=operation_request_sha256,
            )
    if event_type is EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED:
        if operation_kind is not EvidenceNetworkOperationKind.CITATION:
            raise EvidenceNetworkAttemptError("Citation request requires CITATION operation")
        if previous.event_type in {
            EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
            EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND,
        }:
            if generation != 1:
                raise EvidenceNetworkAttemptError("Initial Citation generation must be one")
        else:
            _require_recovery_match(
                previous,
                operation_kind=operation_kind,
                generation=generation,
                operation_request_sha256=operation_request_sha256,
            )
    if event_type in {
        EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND,
        EvidenceNetworkAttemptEventType.CITATION_RESULT_BOUND,
    }:
        expected_kind = (
            EvidenceNetworkOperationKind.SEARCH
            if event_type is EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND
            else EvidenceNetworkOperationKind.CITATION
        )
        if (
            previous.operation_kind is not expected_kind
            or operation_kind is not expected_kind
            or generation != previous.generation
            or operation_request_sha256 != previous.operation_request_sha256
        ):
            raise EvidenceNetworkAttemptError("Result does not bind the preceding request")
    if event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND and (
        previous.event_type is not EvidenceNetworkAttemptEventType.SEARCH_RESULT_BOUND
        or operation_kind is not EvidenceNetworkOperationKind.SEARCH
        or generation != previous.generation
        or operation_request_sha256 != previous.operation_request_sha256
    ):
        raise EvidenceNetworkAttemptError(
            "Query semantic validation does not bind the Search result"
        )
    if event_type is EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED:
        if previous.event_type not in {
            EvidenceNetworkAttemptEventType.SEARCH_REQUEST_STARTED,
            EvidenceNetworkAttemptEventType.CITATION_REQUEST_STARTED,
        }:
            raise EvidenceNetworkAttemptError("Recovery requires an unresolved request")
        if (
            operation_kind is not previous.operation_kind
            or generation != (previous.generation or 0) + 1
            or operation_request_sha256 != previous.operation_request_sha256
        ):
            raise EvidenceNetworkAttemptError("Recovery decision changed request identity")


def _require_recovery_match(
    recovery: EvidenceNetworkAttemptEvent,
    *,
    operation_kind: EvidenceNetworkOperationKind | None,
    generation: int | None,
    operation_request_sha256: str | None,
) -> None:
    if (
        recovery.event_type is not EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED
        or operation_kind is not recovery.operation_kind
        or generation != recovery.generation
        or operation_request_sha256 != recovery.operation_request_sha256
    ):
        raise EvidenceNetworkAttemptError("Repeated request differs from recovery decision")


def _build_terminal(
    *,
    bundle: EvidenceNetworkAttemptBundle,
    terminal_class: EvidenceNetworkTerminalClass,
    completed_at_utc: str,
    search_manifest_artifact: dict[str, Any] | None,
    citation_manifest_artifact: dict[str, Any] | None,
    search_status: str | None,
    citation_status: str | None,
    request_count: int,
    network_generations: dict[str, int],
    normalized_failure_code: str | None,
    query_semantic_validation_artifact: dict[str, Any] | None,
    query_semantic_status: str | None,
) -> EvidenceNetworkTerminal:
    context = bundle.context
    head = bundle.events[-1]
    normalized_generations = {
        str(key): int(value) for key, value in sorted(network_generations.items())
    }
    recovery_artifacts = tuple(
        dict(event.recovery_decision_artifact)
        for event in bundle.events
        if event.event_type is EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED
        and event.recovery_decision_artifact is not None
    )
    if any(value < 1 for value in normalized_generations.values()):
        raise EvidenceNetworkAttemptError("Network generations must be positive")
    if context.schema_version == "0.1.0":
        if (
            query_semantic_validation_artifact is not None
            or query_semantic_status is not None
            or terminal_class
            in {
                EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED,
                EvidenceNetworkTerminalClass.SEARCH_RESULT_SET_LIMIT_BLOCKED,
            }
        ):
            raise EvidenceNetworkAttemptError("Legacy terminal cannot bind query semantics")
    elif context.schema_version == "0.2.0":
        semantic_events = tuple(
            event
            for event in bundle.events
            if event.event_type is EvidenceNetworkAttemptEventType.QUERY_SEMANTIC_VALIDATION_BOUND
        )
        early_failure = (
            terminal_class
            in {
                EvidenceNetworkTerminalClass.ATTEMPT_FAILED,
                EvidenceNetworkTerminalClass.NETWORK_OUTCOME_UNKNOWN,
            }
            and not semantic_events
        )
        if early_failure:
            if query_semantic_validation_artifact is not None or query_semantic_status is not None:
                raise EvidenceNetworkAttemptError(
                    "Early failure terminal cannot invent query semantics"
                )
        elif (
            len(semantic_events) != 1
            or query_semantic_validation_artifact
            != semantic_events[0].query_semantic_validation_artifact
            or query_semantic_status not in {"PASS", "REVIEW_REQUIRED", "BLOCKED"}
        ):
            raise EvidenceNetworkAttemptError(
                "Semantic terminal requires its exact validation event"
            )
        semantic_pass = query_semantic_status == "PASS"
        if terminal_class is EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED:
            if semantic_pass:
                raise EvidenceNetworkAttemptError(
                    "Semantic blocked terminal requires a non-PASS report"
                )
        elif (
            terminal_class
            in {
                EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE,
                EvidenceNetworkTerminalClass.SEARCH_COMPLETE_NO_RESULTS,
                EvidenceNetworkTerminalClass.SEARCH_VALIDATION_BLOCKED,
                EvidenceNetworkTerminalClass.SEARCH_RESULT_SET_LIMIT_BLOCKED,
            }
            and not semantic_pass
        ):
            raise EvidenceNetworkAttemptError(
                "Evidence success terminal requires a PASS semantic report"
            )
    else:
        raise EvidenceNetworkAttemptError("Unsupported attempt terminal version")
    if terminal_class is EvidenceNetworkTerminalClass.ATTEMPT_FAILED:
        if not normalized_failure_code:
            raise EvidenceNetworkAttemptError("Failed terminal requires a normalized code")
    elif normalized_failure_code is not None and terminal_class is not (
        EvidenceNetworkTerminalClass.NETWORK_OUTCOME_UNKNOWN
    ):
        raise EvidenceNetworkAttemptError("Terminal failure code conflicts with class")
    failed_head = head.event_type is EvidenceNetworkAttemptEventType.ATTEMPT_FAILED
    failure_terminal = terminal_class in {
        EvidenceNetworkTerminalClass.ATTEMPT_FAILED,
        EvidenceNetworkTerminalClass.NETWORK_OUTCOME_UNKNOWN,
    }
    if failed_head is not failure_terminal:
        raise EvidenceNetworkAttemptError("Terminal class conflicts with journal head")
    if terminal_class is EvidenceNetworkTerminalClass.SEARCH_CITATION_COMPLETE and (
        search_manifest_artifact is None or citation_manifest_artifact is None
    ):
        raise EvidenceNetworkAttemptError(
            "Completed Search-Citation terminal requires both manifests"
        )
    if terminal_class in {
        EvidenceNetworkTerminalClass.SEARCH_COMPLETE_NO_RESULTS,
        EvidenceNetworkTerminalClass.SEARCH_VALIDATION_BLOCKED,
        EvidenceNetworkTerminalClass.QUERY_SEMANTIC_VALIDATION_BLOCKED,
        EvidenceNetworkTerminalClass.SEARCH_RESULT_SET_LIMIT_BLOCKED,
    } and (search_manifest_artifact is None or citation_manifest_artifact is not None):
        raise EvidenceNetworkAttemptError("Search-only terminal requires one Search manifest")
    identity = {
        "task_id": context.task_id,
        "attempt_id": context.attempt_id,
        "attempt_context_artifact": bundle.context_artifact,
        "event_head_id": head.event_id,
        "event_head_sha256": head.event_sha256,
        "execution_release_id": context.execution_release_id,
        "execution_release_sha256": context.execution_release_sha256,
        "execution_release_artifact": context.execution_release_artifact,
        "decision_id": context.decision_id,
        "decision_artifact": context.decision_artifact,
        "recovery_decision_artifacts": list(recovery_artifacts),
        "search_manifest_artifact": search_manifest_artifact,
        "citation_manifest_artifact": citation_manifest_artifact,
        "terminal_class": terminal_class.value,
        "search_status": search_status,
        "citation_status": citation_status,
        "request_count": request_count,
        "network_generations": normalized_generations,
        "credential_scan_passed": True,
        "normalized_failure_code": normalized_failure_code,
        "completed_at_utc": completed_at_utc,
    }
    if context.schema_version == "0.2.0":
        identity["query_semantic_validation_artifact"] = query_semantic_validation_artifact
        identity["query_semantic_status"] = query_semantic_status
    terminal_id = (
        "evidence_network_terminal_" + hashlib.sha256(_canonical(identity)).hexdigest()[:16]
    )
    body = {
        "schema_version": context.schema_version,
        "terminal_id": terminal_id,
        **identity,
    }
    terminal_sha256 = hashlib.sha256(_canonical(body)).hexdigest()
    return EvidenceNetworkTerminal(
        schema_version=context.schema_version,
        terminal_id=terminal_id,
        terminal_sha256=terminal_sha256,
        task_id=context.task_id,
        attempt_id=context.attempt_id,
        attempt_context_artifact=dict(bundle.context_artifact),
        event_head_id=head.event_id,
        event_head_sha256=head.event_sha256,
        execution_release_id=context.execution_release_id,
        execution_release_sha256=context.execution_release_sha256,
        execution_release_artifact=dict(context.execution_release_artifact),
        decision_id=context.decision_id,
        decision_artifact=dict(context.decision_artifact),
        recovery_decision_artifacts=recovery_artifacts,
        search_manifest_artifact=(
            dict(search_manifest_artifact) if search_manifest_artifact else None
        ),
        citation_manifest_artifact=(
            dict(citation_manifest_artifact) if citation_manifest_artifact else None
        ),
        terminal_class=terminal_class,
        search_status=search_status,
        citation_status=citation_status,
        request_count=request_count,
        network_generations=normalized_generations,
        credential_scan_passed=True,
        normalized_failure_code=normalized_failure_code,
        completed_at_utc=completed_at_utc,
        query_semantic_validation_artifact=(
            dict(query_semantic_validation_artifact) if query_semantic_validation_artifact else None
        ),
        query_semantic_status=query_semantic_status,
    )


def _artifact_index(
    bundle: EvidenceNetworkAttemptBundle,
    terminal_artifact: dict[str, Any],
) -> dict[str, Any]:
    context = bundle.context
    identity = {
        "task_id": context.task_id,
        "attempt_id": context.attempt_id,
        "context_artifact": bundle.context_artifact,
        "events_artifact": bundle.events_artifact,
        "terminal_artifact": terminal_artifact,
    }
    recovery_artifacts = [
        dict(event.recovery_decision_artifact)
        for event in bundle.events
        if event.event_type is EvidenceNetworkAttemptEventType.RECOVERY_REPEAT_AUTHORIZED
        and event.recovery_decision_artifact is not None
    ]
    return {
        "schema_version": "0.1.0",
        "artifact_index_id": (
            "evidence_network_attempt_index_"
            + hashlib.sha256(_canonical(identity)).hexdigest()[:16]
        ),
        **identity,
        "files": [
            bundle.context_artifact,
            bundle.events_artifact,
            *recovery_artifacts,
            terminal_artifact,
        ],
    }


def _read_events(
    content: bytes,
    *,
    context: EvidenceNetworkAttemptContext,
    schema_root: Path,
) -> tuple[EvidenceNetworkAttemptEvent, ...]:
    if not content:
        return ()
    if not content.endswith(b"\n"):
        raise EvidenceNetworkAttemptError("Attempt journal is not newline terminated")
    events: list[EvidenceNetworkAttemptEvent] = []
    for raw_line in content.splitlines(keepends=True):
        try:
            payload = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise EvidenceNetworkAttemptError("Attempt journal is invalid JSONL") from error
        if not isinstance(payload, dict) or raw_line != _canonical(payload):
            raise EvidenceNetworkAttemptError("Attempt journal event is not canonical JSON")
        _reject_credentials(raw_line)
        _validate_schema(
            payload,
            _attempt_schema_path(
                schema_root,
                "evidence_network_attempt_event",
                str(payload.get("schema_version")),
            ),
        )
        event = _event_from_dict(payload)
        expected = _new_event(
            context=context,
            prior=tuple(events),
            event_type=event.event_type,
            occurred_at_utc=event.occurred_at_utc,
            operation_kind=event.operation_kind,
            generation=event.generation,
            operation_request_sha256=event.operation_request_sha256,
            result_artifact=event.result_artifact,
            recovery_decision_artifact=event.recovery_decision_artifact,
            normalized_failure_code=event.normalized_failure_code,
            query_semantic_validation_artifact=(event.query_semantic_validation_artifact),
        )
        if event != expected:
            raise EvidenceNetworkAttemptError("Attempt journal hash chain drifted")
        events.append(event)
    return tuple(events)


def _context_from_dict(payload: dict[str, Any]) -> EvidenceNetworkAttemptContext:
    try:
        return EvidenceNetworkAttemptContext(
            schema_version=str(payload["schema_version"]),
            attempt_id=str(payload["attempt_id"]),
            context_sha256=str(payload["context_sha256"]),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            source_action_intent_event_id=str(payload["source_action_intent_event_id"]),
            source_action_key_sha256=str(payload["source_action_key_sha256"]),
            evidence_entry_bundle_id=str(payload["evidence_entry_bundle_id"]),
            evidence_entry_index_artifact=dict(payload["evidence_entry_index_artifact"]),
            decision_id=str(payload["decision_id"]),
            decision_artifact=dict(payload["decision_artifact"]),
            execution_release_id=str(payload["execution_release_id"]),
            execution_release_sha256=str(payload["execution_release_sha256"]),
            execution_release_artifact=dict(payload["execution_release_artifact"]),
            execution_request_sha256=str(payload["execution_request_sha256"]),
            attempt_number=int(payload["attempt_number"]),
            initial_generation=int(payload["initial_generation"]),
            started_at_utc=str(payload["started_at_utc"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceNetworkAttemptError("Malformed attempt context") from error


def _event_from_dict(payload: dict[str, Any]) -> EvidenceNetworkAttemptEvent:
    try:
        operation = payload["operation_kind"]
        return EvidenceNetworkAttemptEvent(
            schema_version=str(payload["schema_version"]),
            event_id=str(payload["event_id"]),
            event_sha256=str(payload["event_sha256"]),
            task_id=str(payload["task_id"]),
            attempt_id=str(payload["attempt_id"]),
            sequence=int(payload["sequence"]),
            event_type=EvidenceNetworkAttemptEventType(str(payload["event_type"])),
            occurred_at_utc=str(payload["occurred_at_utc"]),
            previous_event_id=(
                str(payload["previous_event_id"])
                if payload["previous_event_id"] is not None
                else None
            ),
            previous_event_sha256=(
                str(payload["previous_event_sha256"])
                if payload["previous_event_sha256"] is not None
                else None
            ),
            operation_kind=(
                EvidenceNetworkOperationKind(str(operation)) if operation is not None else None
            ),
            generation=(int(payload["generation"]) if payload["generation"] is not None else None),
            operation_request_sha256=(
                str(payload["operation_request_sha256"])
                if payload["operation_request_sha256"] is not None
                else None
            ),
            result_artifact=(
                dict(payload["result_artifact"]) if payload["result_artifact"] is not None else None
            ),
            recovery_decision_artifact=(
                dict(payload["recovery_decision_artifact"])
                if payload["recovery_decision_artifact"] is not None
                else None
            ),
            normalized_failure_code=(
                str(payload["normalized_failure_code"])
                if payload["normalized_failure_code"] is not None
                else None
            ),
            query_semantic_validation_artifact=(
                dict(payload["query_semantic_validation_artifact"])
                if payload.get("query_semantic_validation_artifact") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceNetworkAttemptError("Malformed attempt journal event") from error


def _terminal_from_dict(payload: dict[str, Any]) -> EvidenceNetworkTerminal:
    try:
        return EvidenceNetworkTerminal(
            schema_version=str(payload["schema_version"]),
            terminal_id=str(payload["terminal_id"]),
            terminal_sha256=str(payload["terminal_sha256"]),
            task_id=str(payload["task_id"]),
            attempt_id=str(payload["attempt_id"]),
            attempt_context_artifact=dict(payload["attempt_context_artifact"]),
            event_head_id=str(payload["event_head_id"]),
            event_head_sha256=str(payload["event_head_sha256"]),
            execution_release_id=str(payload["execution_release_id"]),
            execution_release_sha256=str(payload["execution_release_sha256"]),
            execution_release_artifact=dict(payload["execution_release_artifact"]),
            decision_id=str(payload["decision_id"]),
            decision_artifact=dict(payload["decision_artifact"]),
            recovery_decision_artifacts=tuple(
                dict(item) for item in payload["recovery_decision_artifacts"]
            ),
            search_manifest_artifact=(
                dict(payload["search_manifest_artifact"])
                if payload["search_manifest_artifact"] is not None
                else None
            ),
            citation_manifest_artifact=(
                dict(payload["citation_manifest_artifact"])
                if payload["citation_manifest_artifact"] is not None
                else None
            ),
            terminal_class=EvidenceNetworkTerminalClass(str(payload["terminal_class"])),
            search_status=(
                str(payload["search_status"]) if payload["search_status"] is not None else None
            ),
            citation_status=(
                str(payload["citation_status"]) if payload["citation_status"] is not None else None
            ),
            request_count=int(payload["request_count"]),
            network_generations={
                str(key): int(value) for key, value in dict(payload["network_generations"]).items()
            },
            credential_scan_passed=bool(payload["credential_scan_passed"]),
            normalized_failure_code=(
                str(payload["normalized_failure_code"])
                if payload["normalized_failure_code"] is not None
                else None
            ),
            completed_at_utc=str(payload["completed_at_utc"]),
            query_semantic_validation_artifact=(
                dict(payload["query_semantic_validation_artifact"])
                if payload.get("query_semantic_validation_artifact") is not None
                else None
            ),
            query_semantic_status=(
                str(payload["query_semantic_status"])
                if payload.get("query_semantic_status") is not None
                else None
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceNetworkAttemptError("Malformed attempt terminal") from error


def _validate_context_identity(context: EvidenceNetworkAttemptContext) -> None:
    if not _TASK_ID.fullmatch(context.task_id) or not _ATTEMPT_ID.fullmatch(context.attempt_id):
        raise EvidenceNetworkAttemptError("Invalid attempt identity")
    if not _CONTROL_EVENT_ID.fullmatch(context.source_action_intent_event_id):
        raise EvidenceNetworkAttemptError("Invalid source control intent event ID")
    _validate_utc(context.started_at_utc)
    body = context.to_dict()
    observed = body.pop("context_sha256")
    if hashlib.sha256(_canonical(body)).hexdigest() != observed:
        raise EvidenceNetworkAttemptError("Attempt context identity drifted")
    expected_attempt_id = _attempt_id_from_parts(
        task_id=context.task_id,
        control_session_id=context.control_session_id,
        evidence_entry_bundle_id=context.evidence_entry_bundle_id,
        evidence_entry_index_artifact=context.evidence_entry_index_artifact,
        decision_id=context.decision_id,
        decision_artifact=context.decision_artifact,
        execution_release_id=context.execution_release_id,
        execution_release_sha256=context.execution_release_sha256,
        execution_release_artifact=context.execution_release_artifact,
        execution_request_sha256=context.execution_request_sha256,
        attempt_number=context.attempt_number,
    )
    if context.attempt_id != expected_attempt_id:
        raise EvidenceNetworkAttemptError("Attempt ID preimage drifted")
    for value, label in (
        (context.context_sha256, "context_sha256"),
        (context.source_action_key_sha256, "source_action_key_sha256"),
        (context.execution_release_sha256, "execution_release_sha256"),
        (context.execution_request_sha256, "execution_request_sha256"),
    ):
        _require_sha(value, label)


def _validate_terminal_identity(
    terminal: EvidenceNetworkTerminal,
    *,
    context: EvidenceNetworkAttemptContext,
    events: tuple[EvidenceNetworkAttemptEvent, ...],
) -> None:
    if (
        not events
        or terminal.task_id != context.task_id
        or terminal.attempt_id != context.attempt_id
    ):
        raise EvidenceNetworkAttemptError("Attempt terminal source drifted")
    if not _TERMINAL_ID.fullmatch(terminal.terminal_id):
        raise EvidenceNetworkAttemptError("Invalid attempt terminal ID")
    body = terminal.to_dict()
    observed = body.pop("terminal_sha256")
    if hashlib.sha256(_canonical(body)).hexdigest() != observed:
        raise EvidenceNetworkAttemptError("Attempt terminal identity drifted")
    head = events[-1]
    if (
        terminal.event_head_id != head.event_id
        or terminal.event_head_sha256 != head.event_sha256
        or terminal.execution_release_id != context.execution_release_id
        or terminal.execution_release_sha256 != context.execution_release_sha256
        or terminal.execution_release_artifact != context.execution_release_artifact
        or terminal.decision_id != context.decision_id
        or terminal.decision_artifact != context.decision_artifact
        or terminal.credential_scan_passed is not True
    ):
        raise EvidenceNetworkAttemptError("Attempt terminal binding drifted")


def _append_private(path: Path, content: bytes) -> None:
    descriptor: int | None = None
    try:
        descriptor = os.open(
            path,
            os.O_WRONLY | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0),
        )
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise OSError
        with os.fdopen(descriptor, "ab", closefd=True) as handle:
            descriptor = None
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        raise EvidenceNetworkAttemptError("Attempt journal append is unsafe") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _publish_attempt_files(
    *,
    target: Path,
    contents: dict[str, bytes],
) -> None:
    allowed = {_TERMINAL_FILE, _INDEX_FILE}
    if not contents or not set(contents).issubset(allowed):
        raise EvidenceNetworkAttemptError("Attempt publish file set is invalid")
    if (
        _INDEX_FILE in contents
        and _TERMINAL_FILE not in contents
        and not (target / _TERMINAL_FILE).exists()
    ):
        raise EvidenceNetworkAttemptError("Attempt index repair requires an existing terminal")
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{target.name}.terminal.",
            dir=target.parent,
        )
    )
    os.chmod(staging, 0o700)
    try:
        for name, content in contents.items():
            write_private(staging / name, content)
        fsync_directory(staging)
        for name in (_TERMINAL_FILE, _INDEX_FILE):
            if name not in contents:
                continue
            if (target / name).exists():
                raise EvidenceNetworkAttemptError("Attempt publish target already exists")
            os.replace(staging / name, target / name)
            fsync_directory(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        fsync_directory(target.parent)


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    content = _read_bytes(path)
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise EvidenceNetworkAttemptError("Attempt Artifact is invalid JSON") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise EvidenceNetworkAttemptError("Attempt Artifact is not canonical JSON")
    _reject_credentials(content)
    return payload, content


def _read_bytes(path: Path, *, allow_empty: bool = False) -> bytes:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise OSError
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
    except OSError as error:
        raise EvidenceNetworkAttemptError("Attempt Artifact is unsafe") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not allow_empty and not content:
        raise EvidenceNetworkAttemptError("Attempt Artifact is empty")
    return content


def _journal_reference(context: EvidenceNetworkAttemptContext, content: bytes) -> dict[str, Any]:
    return {
        "artifact_type": "evidence_network_attempt_events",
        "relative_path": EvidenceNetworkAttemptStore._relative(context, _EVENTS_FILE),
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": "application/x-ndjson",
    }


def _canonical(payload: dict[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=EvidenceNetworkAttemptError,
        error_message="Evidence network attempt JSON cannot be canonicalized",
    )


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=EvidenceNetworkAttemptError,
        invalid_json_message="Evidence network attempt is invalid JSON",
        sensitive_field_message="Evidence network attempt contains a credential field",
        nesting_message="Evidence network attempt nesting is unsafe",
    )


def _validate_schema(payload: dict[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise EvidenceNetworkAttemptError(
            f"Evidence network attempt failed Schema validation: {path.name}"
        ) from error


def _attempt_schema_path(
    schema_root: Path,
    stem: str,
    schema_version: str,
) -> Path:
    if schema_version == "0.1.0":
        return schema_root / f"{stem}.schema.json"
    if schema_version == "0.2.0":
        return schema_root / f"{stem}_v0_2.schema.json"
    raise EvidenceNetworkAttemptError("Unsupported attempt Artifact version")


def _require_sha(value: str, label: str) -> None:
    if not _SHA256.fullmatch(value):
        raise EvidenceNetworkAttemptError(f"{label} must be lowercase SHA-256")


def _required_text(value: str, label: str) -> str:
    normalized = " ".join(str(value).split())
    if not normalized:
        raise EvidenceNetworkAttemptError(f"{label} must not be empty")
    return normalized


def _validate_utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise EvidenceNetworkAttemptError("Timestamp must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise EvidenceNetworkAttemptError("Timestamp must include UTC offset")
