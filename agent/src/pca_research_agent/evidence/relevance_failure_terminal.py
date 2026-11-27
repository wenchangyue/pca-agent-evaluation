"""Immutable hard-block terminal for an unrecoverable Relevance Host action."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import (
    ControlAction,
    ControlEvent,
    ControlEventKind,
)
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

RELEVANCE_FAILURE_CONFIRMATIONS = (
    "confirms_host_output_cannot_be_safely_adopted",
    "confirms_same_task_must_not_retry",
)
RELEVANCE_FAILURE_CODE = "RELEVANCE_HOST_ACTION_UNRECOVERABLE"

_HOST_ACTIONS = {
    ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
}
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ATTEMPT_ID = re.compile(r"^relevance_attempt_[0-9a-f]{16}$")
_ACTION_KEY = re.compile(r"^[0-9a-f]{64}$")
_TERMINAL_ID = re.compile(r"^relevance_failure_terminal_[0-9a-f]{16}$")
_FILE_NAME = "relevance_attempt_failure_terminal.json"


class RelevanceAttemptFailureTerminalError(RuntimeError):
    """Raised when a hard-block terminal cannot be trusted."""


class RelevanceFailureClass(StrEnum):
    OUTPUT_ATTRIBUTION_LOST = "OUTPUT_ATTRIBUTION_LOST"
    CONFLICTING_BYTES = "CONFLICTING_BYTES"
    OUTPUT_VALIDATION_FAILED = "OUTPUT_VALIDATION_FAILED"


@dataclass(frozen=True, slots=True)
class RelevanceAttemptFailureTerminal:
    schema_version: str
    relevance_failure_terminal_id: str
    failure_terminal_sha256: str
    task_id: str
    control_session_id: str
    source_action_type: str
    source_action_intent_event_id: str
    source_action_key_sha256: str
    relevance_entry_id: str
    relevance_access_decision_id: str
    relevance_attempt_id: str
    relevance_execution_release_sha256: str
    relevance_proposal_bundle_id: str | None
    model_action_request_id: str
    model_action_request_artifact: dict[str, Any]
    model_executor_identity_sha256: str
    failure_code: str
    failure_class: RelevanceFailureClass
    failure_reason: str
    confirmation: dict[str, bool]
    recorded_at_utc: str
    retry_same_task: bool
    requires_new_task: bool
    can_enter_claim_direction: bool
    can_enter_claim_ledger: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failure_class"] = self.failure_class.value
        return payload


@dataclass(frozen=True, slots=True)
class RelevanceAttemptFailureTerminalBundle:
    terminal: RelevanceAttemptFailureTerminal
    terminal_artifact: dict[str, Any]


def build_relevance_attempt_failure_terminal(
    *,
    source_action_intent: ControlEvent,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    failure_class: RelevanceFailureClass | str,
    failure_reason: str,
    confirmation: Mapping[str, bool],
    recorded_at_utc: str,
) -> RelevanceAttemptFailureTerminal:
    """Build one terminal bound to the exact pending Proposal or Review intent."""

    if (
        source_action_intent.event_kind is not ControlEventKind.ACTION_INTENT
        or source_action_intent.schema_version != "7.0.0"
        or source_action_intent.action_type not in _HOST_ACTIONS
    ):
        raise RelevanceAttemptFailureTerminalError(
            "Relevance failure terminal requires a pending v7 Host action"
        )
    try:
        normalized_class = RelevanceFailureClass(failure_class)
    except ValueError as error:
        raise RelevanceAttemptFailureTerminalError(
            "Unsupported Relevance Host failure class"
        ) from error
    reason = " ".join(str(failure_reason).split())
    if not reason or len(reason) > 2000:
        raise RelevanceAttemptFailureTerminalError(
            "Relevance Host failure reason must contain 1-2000 characters"
        )
    normalized_confirmation = _confirmation(confirmation)
    _validate_timestamp(recorded_at_utc)
    required_intent = {
        "action_key_sha256": source_action_intent.action_key_sha256,
        "relevance_entry_id": source_action_intent.relevance_entry_id,
        "relevance_access_decision_id": (
            source_action_intent.relevance_access_decision_id
        ),
        "relevance_attempt_id": source_action_intent.relevance_attempt_id,
        "relevance_execution_release_sha256": (
            source_action_intent.relevance_execution_release_sha256
        ),
        "model_executor_identity_sha256": (
            source_action_intent.model_executor_identity_sha256
        ),
    }
    if any(value is None for value in required_intent.values()):
        raise RelevanceAttemptFailureTerminalError(
            "Relevance Host intent is missing terminal identity fields"
        )
    action = source_action_intent.action_type
    assert action is not None
    proposal_id = source_action_intent.relevance_proposal_bundle_id
    if (
        action is ControlAction.EXECUTE_RELEVANCE_PROPOSAL
        and proposal_id is not None
        or action is ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW
        and proposal_id is None
    ):
        raise RelevanceAttemptFailureTerminalError(
            "Relevance failure terminal predecessor does not match its stage"
        )
    expected_request = {
        "task_id": source_action_intent.task_id,
        "action_type": action.value,
        "action_key_sha256": source_action_intent.action_key_sha256,
        "model_executor_identity_sha256": (
            source_action_intent.model_executor_identity_sha256
        ),
        "relevance_entry_id": source_action_intent.relevance_entry_id,
        "relevance_access_decision_id": (
            source_action_intent.relevance_access_decision_id
        ),
        "relevance_execution_release_sha256": (
            source_action_intent.relevance_execution_release_sha256
        ),
    }
    if any(request.get(key) != value for key, value in expected_request.items()):
        raise RelevanceAttemptFailureTerminalError(
            "Relevance Host request differs from its failure intent"
        )
    if (
        request_artifact.get("artifact_type")
        != "research_task_model_action_request"
        or source_action_intent.model_action_request_artifact
        != dict(request_artifact)
    ):
        raise RelevanceAttemptFailureTerminalError(
            "Relevance failure terminal request Artifact drifted"
        )
    request_id = str(request.get("model_action_request_id", ""))
    control_session_id = str(request.get("control_session_id", ""))
    identity = {
        "task_id": source_action_intent.task_id,
        "control_session_id": control_session_id,
        "source_action_type": action.value,
        "source_action_intent_event_id": source_action_intent.event_id,
        "source_action_key_sha256": str(source_action_intent.action_key_sha256),
        "relevance_entry_id": str(source_action_intent.relevance_entry_id),
        "relevance_access_decision_id": str(
            source_action_intent.relevance_access_decision_id
        ),
        "relevance_attempt_id": str(source_action_intent.relevance_attempt_id),
        "relevance_execution_release_sha256": str(
            source_action_intent.relevance_execution_release_sha256
        ),
        "relevance_proposal_bundle_id": proposal_id,
        "model_action_request_id": request_id,
        "model_action_request_artifact": dict(request_artifact),
        "model_executor_identity_sha256": str(
            source_action_intent.model_executor_identity_sha256
        ),
        "failure_code": RELEVANCE_FAILURE_CODE,
        "failure_class": normalized_class.value,
        "failure_reason": reason,
        "confirmation": normalized_confirmation,
        "retry_same_task": False,
        "requires_new_task": True,
        "can_enter_claim_direction": False,
        "can_enter_claim_ledger": False,
    }
    terminal_id = f"relevance_failure_terminal_{_sha256(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "relevance_failure_terminal_id": terminal_id,
        **identity,
        "recorded_at_utc": recorded_at_utc,
    }
    terminal = RelevanceAttemptFailureTerminal(
        schema_version="0.1.0",
        relevance_failure_terminal_id=terminal_id,
        failure_terminal_sha256=_sha256(body),
        task_id=source_action_intent.task_id,
        control_session_id=control_session_id,
        source_action_type=action.value,
        source_action_intent_event_id=source_action_intent.event_id,
        source_action_key_sha256=str(source_action_intent.action_key_sha256),
        relevance_entry_id=str(source_action_intent.relevance_entry_id),
        relevance_access_decision_id=str(
            source_action_intent.relevance_access_decision_id
        ),
        relevance_attempt_id=str(source_action_intent.relevance_attempt_id),
        relevance_execution_release_sha256=str(
            source_action_intent.relevance_execution_release_sha256
        ),
        relevance_proposal_bundle_id=proposal_id,
        model_action_request_id=request_id,
        model_action_request_artifact=dict(request_artifact),
        model_executor_identity_sha256=str(
            source_action_intent.model_executor_identity_sha256
        ),
        failure_code=RELEVANCE_FAILURE_CODE,
        failure_class=normalized_class,
        failure_reason=reason,
        confirmation=normalized_confirmation,
        recorded_at_utc=recorded_at_utc,
        retry_same_task=False,
        requires_new_task=True,
        can_enter_claim_direction=False,
        can_enter_claim_ledger=False,
    )
    _validate_schema(terminal.to_dict())
    return terminal


def validate_relevance_attempt_failure_terminal(
    terminal: RelevanceAttemptFailureTerminal,
    *,
    source_action_intent: ControlEvent,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
) -> None:
    rebuilt = build_relevance_attempt_failure_terminal(
        source_action_intent=source_action_intent,
        request=request,
        request_artifact=request_artifact,
        failure_class=terminal.failure_class,
        failure_reason=terminal.failure_reason,
        confirmation=terminal.confirmation,
        recorded_at_utc=terminal.recorded_at_utc,
    )
    if rebuilt != terminal:
        raise RelevanceAttemptFailureTerminalError(
            "Relevance failure terminal identity drifted"
        )


class RelevanceAttemptFailureTerminalStore:
    """Persist one immutable hard-block terminal per exact Host action key."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist(
        self,
        *,
        terminal: RelevanceAttemptFailureTerminal,
        source_action_intent: ControlEvent,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
    ) -> RelevanceAttemptFailureTerminalBundle:
        validate_relevance_attempt_failure_terminal(
            terminal,
            source_action_intent=source_action_intent,
            request=request,
            request_artifact=request_artifact,
        )
        path = self._path(
            terminal.task_id,
            terminal.relevance_attempt_id,
            terminal.source_action_key_sha256,
        )
        content = _canonical(terminal.to_dict())
        _reject_sensitive(content)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=RelevanceAttemptFailureTerminalError,
            invalid_directory_message="Relevance failure terminal Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=RelevanceAttemptFailureTerminalError,
            invalid_lock_message="Relevance failure terminal lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read_private(path)
                if stored != terminal.to_dict() or stored_content != content:
                    raise RelevanceAttemptFailureTerminalError(
                        "Relevance failure terminal action key collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return RelevanceAttemptFailureTerminalBundle(
            terminal=terminal,
            terminal_artifact=artifact_reference(
                artifact_type="relevance_attempt_failure_terminal",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def load(
        self,
        *,
        source_action_intent: ControlEvent,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
    ) -> RelevanceAttemptFailureTerminalBundle:
        attempt_id = str(source_action_intent.relevance_attempt_id or "")
        action_key = str(source_action_intent.action_key_sha256 or "")
        path = self._path(source_action_intent.task_id, attempt_id, action_key)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=RelevanceAttemptFailureTerminalError,
            invalid_directory_message="Relevance failure terminal Store is unsafe",
            create=False,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=RelevanceAttemptFailureTerminalError,
            invalid_lock_message="Relevance failure terminal lock is unsafe",
            create=False,
            shared=True,
        ):
            payload, content = _read_private(path)
        _validate_schema(payload)
        terminal = _from_dict(payload)
        validate_relevance_attempt_failure_terminal(
            terminal,
            source_action_intent=source_action_intent,
            request=request,
            request_artifact=request_artifact,
        )
        return RelevanceAttemptFailureTerminalBundle(
            terminal=terminal,
            terminal_artifact=artifact_reference(
                artifact_type="relevance_attempt_failure_terminal",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def load_if_present(
        self,
        *,
        source_action_intent: ControlEvent,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
    ) -> RelevanceAttemptFailureTerminalBundle | None:
        path = self._path(
            source_action_intent.task_id,
            str(source_action_intent.relevance_attempt_id or ""),
            str(source_action_intent.action_key_sha256 or ""),
        )
        try:
            path.lstat()
        except FileNotFoundError:
            return None
        except OSError as error:
            raise RelevanceAttemptFailureTerminalError(
                "Relevance failure terminal path is unsafe"
            ) from error
        return self.load(
            source_action_intent=source_action_intent,
            request=request,
            request_artifact=request_artifact,
        )

    def _path(self, task_id: str, attempt_id: str, action_key: str) -> Path:
        if (
            not _TASK_ID.fullmatch(task_id)
            or not _ATTEMPT_ID.fullmatch(attempt_id)
            or not _ACTION_KEY.fullmatch(action_key)
        ):
            raise RelevanceAttemptFailureTerminalError(
                "Relevance failure terminal path identity is invalid"
            )
        return (
            self._root
            / task_id
            / "relevance"
            / "failure_terminals"
            / attempt_id
            / action_key
            / _FILE_NAME
        )


def _from_dict(payload: Mapping[str, Any]) -> RelevanceAttemptFailureTerminal:
    try:
        terminal = RelevanceAttemptFailureTerminal(
            schema_version=str(payload["schema_version"]),
            relevance_failure_terminal_id=str(
                payload["relevance_failure_terminal_id"]
            ),
            failure_terminal_sha256=str(payload["failure_terminal_sha256"]),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            source_action_type=str(payload["source_action_type"]),
            source_action_intent_event_id=str(
                payload["source_action_intent_event_id"]
            ),
            source_action_key_sha256=str(payload["source_action_key_sha256"]),
            relevance_entry_id=str(payload["relevance_entry_id"]),
            relevance_access_decision_id=str(
                payload["relevance_access_decision_id"]
            ),
            relevance_attempt_id=str(payload["relevance_attempt_id"]),
            relevance_execution_release_sha256=str(
                payload["relevance_execution_release_sha256"]
            ),
            relevance_proposal_bundle_id=(
                str(payload["relevance_proposal_bundle_id"])
                if payload["relevance_proposal_bundle_id"] is not None
                else None
            ),
            model_action_request_id=str(payload["model_action_request_id"]),
            model_action_request_artifact=dict(
                payload["model_action_request_artifact"]
            ),
            model_executor_identity_sha256=str(
                payload["model_executor_identity_sha256"]
            ),
            failure_code=str(payload["failure_code"]),
            failure_class=RelevanceFailureClass(str(payload["failure_class"])),
            failure_reason=str(payload["failure_reason"]),
            confirmation={
                str(key): value
                for key, value in dict(payload["confirmation"]).items()
            },
            recorded_at_utc=str(payload["recorded_at_utc"]),
            retry_same_task=bool(payload["retry_same_task"]),
            requires_new_task=bool(payload["requires_new_task"]),
            can_enter_claim_direction=bool(payload["can_enter_claim_direction"]),
            can_enter_claim_ledger=bool(payload["can_enter_claim_ledger"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RelevanceAttemptFailureTerminalError(
            "Malformed Relevance failure terminal"
        ) from error
    if not _TERMINAL_ID.fullmatch(terminal.relevance_failure_terminal_id):
        raise RelevanceAttemptFailureTerminalError(
            "Invalid Relevance failure terminal identity"
        )
    return terminal


def _confirmation(value: Mapping[str, bool]) -> dict[str, bool]:
    if set(value) != set(RELEVANCE_FAILURE_CONFIRMATIONS) or any(
        item is not True for item in value.values()
    ):
        raise RelevanceAttemptFailureTerminalError(
            "Relevance Host failure requires both exact confirmations"
        )
    return {key: True for key in RELEVANCE_FAILURE_CONFIRMATIONS}


def _validate_timestamp(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise RelevanceAttemptFailureTerminalError(
            "recorded_at_utc must be ISO-8601"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RelevanceAttemptFailureTerminalError(
            "recorded_at_utc must include a UTC offset"
        )


def _validate_schema(payload: Mapping[str, Any]) -> None:
    path = (
        resource_root()
        / "schemas"
        / "relevance_attempt_failure_terminal.schema.json"
    )
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise RelevanceAttemptFailureTerminalError(
            "Relevance failure terminal failed schema validation"
        ) from error


def _read_private(path: Path) -> tuple[dict[str, Any], bytes]:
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
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RelevanceAttemptFailureTerminalError(
            "Relevance failure terminal Artifact is unsafe"
        ) from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise RelevanceAttemptFailureTerminalError(
            "Relevance failure terminal Artifact is not canonical JSON"
        )
    return payload, content


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=RelevanceAttemptFailureTerminalError,
        error_message="Relevance failure terminal JSON cannot be canonicalized",
    )


def _sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=RelevanceAttemptFailureTerminalError,
        invalid_json_message="Relevance failure terminal is invalid JSON",
        sensitive_field_message="Relevance failure terminal contains a credential",
        nesting_message="Relevance failure terminal nesting is unsafe",
    )
