"""Content-addressed M4b action outcomes and explicit retry decisions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import ControlEvent
from pca_research_agent.planning.runtime import WorkNodeEvent
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_OUTCOME_ID_PATTERN = re.compile(r"^action_outcome_[0-9a-f]{16}$")
_RETRY_ID_PATTERN = re.compile(r"^retry_decision_[0-9a-f]{16}$")
_EVENT_OUTCOMES = frozenset(
    {
        "EXECUTION_REVIEW_REQUIRED",
        "EXECUTION_FAILED_RETRYABLE",
        "EXECUTION_TERMINAL_COMPLETED",
        "EXECUTION_TERMINAL_BLOCKED",
        "INTERRUPTED_ATTEMPT_ABANDONED",
        "REVIEW_COMPLETED",
        "REVIEW_REVISION_REQUIRED",
        "REVIEW_BLOCKED",
        "RETRY_AUTHORIZED",
        "RETRY_ABANDONED_FOR_REPLAN",
    }
)
_RETRY_OUTCOMES = frozenset(
    {"RETRY_AUTHORIZED", "RETRY_ABANDONED_FOR_REPLAN"}
)
_TERMINAL_EVENT_OUTCOMES = {
    "EXECUTION_TERMINAL_COMPLETED": "TERMINAL_PROTOCOL_COMPLETED",
    "EXECUTION_TERMINAL_BLOCKED": "TERMINAL_PROTOCOL_BLOCKED",
}


class CoordinatorOutcomeError(RuntimeError):
    """Raised when an M4b outcome or retry decision is not trustworthy."""

    def __init__(self, code: str, message: str | None = None) -> None:
        if message is None:
            message = code
            code = "COORDINATOR_OUTCOME_ERROR"
        super().__init__(message)
        self.code = code


def build_action_outcome(
    *,
    intent: ControlEvent,
    control_session_id: str,
    outcome_class: str,
    execution_release_id: str | None,
    execution_release_artifact: Mapping[str, Any] | None,
    source_work_node_event: WorkNodeEvent | None = None,
    source_artifacts: Sequence[Mapping[str, Any]] = (),
    error_code: str | None = None,
    retry_decision_id: str | None = None,
    retry_decision_artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one outcome that contains control provenance but no science result."""

    if (
        intent.schema_version != "2.0.0"
        or intent.action_type is None
        or intent.action_key_sha256 is None
        or intent.payload_sha256 is None
        or intent.plan_id is None
        or intent.work_node_id is None
        or intent.attempt_number is None
    ):
        raise CoordinatorOutcomeError(
            "ACTION_INTENT_UNTRUSTED",
            "An M4b action outcome requires the exact complete v2 intent",
        )
    release_artifact = (
        dict(execution_release_artifact)
        if execution_release_artifact is not None
        else None
    )
    if (
        (execution_release_id is None) is not (release_artifact is None)
        or (
            release_artifact is not None
            and (
                release_artifact.get("artifact_type")
                != "work_node_execution_release"
                or release_artifact.get("sha256")
                != intent.execution_release_sha256
            )
        )
    ):
        raise CoordinatorOutcomeError(
            "EXECUTION_RELEASE_BINDING_MISMATCH",
            "The action outcome release differs from its source intent",
        )
    if (
        outcome_class in _EVENT_OUTCOMES
        and source_work_node_event is None
    ) or (
        outcome_class not in {*_EVENT_OUTCOMES, "EXECUTION_BLOCKED"}
        and source_work_node_event is not None
    ):
        raise CoordinatorOutcomeError(
            "ACTION_OUTCOME_SOURCE_MISMATCH",
            "The action outcome does not bind its required WorkNode event",
        )
    if (outcome_class in _RETRY_OUTCOMES) is not (
        retry_decision_id is not None and retry_decision_artifact is not None
    ):
        raise CoordinatorOutcomeError(
            "ACTION_OUTCOME_SOURCE_MISMATCH",
            "The retry outcome does not bind its exact retry decision",
        )
    event_artifact: dict[str, Any] | None = None
    if source_work_node_event is not None:
        if (
            source_work_node_event.task_id != intent.task_id
            or source_work_node_event.plan_id != intent.plan_id
            or source_work_node_event.work_node_id != intent.work_node_id
            or source_work_node_event.attempt_number != intent.attempt_number
        ):
            raise CoordinatorOutcomeError(
                "WORK_NODE_EVENT_BINDING_MISMATCH",
                "The source WorkNode event differs from the action intent",
            )
        expected_terminal_event = _TERMINAL_EVENT_OUTCOMES.get(outcome_class)
        if expected_terminal_event is not None and (
            source_work_node_event.event_type.value != expected_terminal_event
            or source_work_node_event.artifact is None
            or source_work_node_event.artifact.artifact_type
            != "work_node_terminal_record"
        ):
            raise CoordinatorOutcomeError(
                "WORK_NODE_EVENT_BINDING_MISMATCH",
                "The terminal outcome differs from its exact protocol event",
            )
        event_artifact = (
            source_work_node_event.artifact.to_dict()
            if source_work_node_event.artifact is not None
            else None
        )
    artifacts = [dict(item) for item in source_artifacts]
    if event_artifact is not None:
        artifacts.append(event_artifact)
    artifacts = sorted(
        {json.dumps(item, sort_keys=True): item for item in artifacts}.values(),
        key=lambda item: (
            str(item.get("artifact_type", "")),
            str(item.get("relative_path", "")),
            str(item.get("sha256", "")),
        ),
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "action_outcome_id": "",
        "task_id": intent.task_id,
        "control_session_id": control_session_id,
        "source_action_intent_event_id": intent.event_id,
        "source_action_intent_sha256": _sha256(intent.to_dict()),
        "action_type": intent.action_type.value,
        "action_key_sha256": intent.action_key_sha256,
        "payload_sha256": intent.payload_sha256,
        "plan_id": intent.plan_id,
        "work_node_id": intent.work_node_id,
        "attempt_number": intent.attempt_number,
        "execution_release_id": execution_release_id,
        "execution_release_artifact": release_artifact,
        "prior_outcome_id": intent.prior_outcome_id,
        "outcome_class": outcome_class,
        "source_work_node_event_id": (
            source_work_node_event.event_id
            if source_work_node_event is not None
            else None
        ),
        "source_work_node_event_sha256": (
            _sha256(source_work_node_event.to_dict())
            if source_work_node_event is not None
            else None
        ),
        "source_artifacts": artifacts,
        "error_code": error_code,
        "retry_decision_id": retry_decision_id,
        "retry_decision_artifact": (
            dict(retry_decision_artifact)
            if retry_decision_artifact is not None
            else None
        ),
    }
    payload["action_outcome_id"] = (
        "action_outcome_" f"{_identity_sha256(payload, 'action_outcome_id')[:16]}"
    )
    return payload


def build_retry_decision(
    *,
    failed_outcome: Mapping[str, Any],
    failed_outcome_artifact: Mapping[str, Any],
    source_release: Mapping[str, Any],
    source_release_artifact: Mapping[str, Any],
    failed_event: WorkNodeEvent,
    decision: str,
    decided_by: str,
    decided_at_utc: str,
    rationale: str,
) -> dict[str, Any]:
    """Build one immutable retry-or-abandon decision without changing science scope."""

    if failed_outcome.get("outcome_class") not in {
        "EXECUTION_FAILED_RETRYABLE",
        "INTERRUPTED_ATTEMPT_ABANDONED",
    }:
        raise CoordinatorOutcomeError(
            "FAILED_OUTCOME_NOT_RETRYABLE",
            "Retry decision requires a retryable or interrupted failed outcome",
        )
    if decision not in {"RETRY_UNCHANGED_WORK_NODE", "ABANDON_FOR_REPLAN"}:
        raise CoordinatorOutcomeError(
            "RETRY_DECISION_INVALID",
            "Retry decision is unsupported",
        )
    failed_event_sha = _sha256(failed_event.to_dict())
    if (
        failed_outcome.get("source_work_node_event_id") != failed_event.event_id
        or failed_outcome.get("source_work_node_event_sha256") != failed_event_sha
        or failed_outcome.get("execution_release_id")
        != source_release.get("execution_release_id")
        or failed_outcome.get("plan_id") != source_release.get("plan_id")
        or failed_outcome.get("work_node_id") != source_release.get("work_node_id")
        or failed_outcome.get("attempt_number") != failed_event.attempt_number
        or failed_outcome_artifact.get("artifact_type")
        != "research_task_action_outcome"
        or failed_outcome_artifact.get("sha256") != _sha256(failed_outcome)
        or source_release_artifact.get("artifact_type")
        != "work_node_execution_release"
        or source_release_artifact.get("sha256") != _sha256(source_release)
    ):
        raise CoordinatorOutcomeError(
            "RETRY_SOURCE_BINDING_MISMATCH",
            "Retry sources differ from the exact failed attempt",
        )
    _validate_utc(decided_at_utc)
    normalized_by = _required_text(decided_by, "decided_by", 160)
    normalized_rationale = _required_text(rationale, "rationale", 2000)
    retry_attempt = (
        failed_event.attempt_number + 1
        if decision == "RETRY_UNCHANGED_WORK_NODE"
        else None
    )
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "retry_decision_id": "",
        "task_id": failed_event.task_id,
        "plan_id": failed_event.plan_id,
        "plan_version": failed_event.plan_version,
        "work_node_id": failed_event.work_node_id,
        "failed_attempt_number": failed_event.attempt_number,
        "failed_work_node_event_id": failed_event.event_id,
        "failed_work_node_event_sha256": failed_event_sha,
        "failed_action_outcome_id": failed_outcome["action_outcome_id"],
        "failed_action_outcome_artifact": dict(failed_outcome_artifact),
        "source_execution_release_id": source_release["execution_release_id"],
        "source_execution_release_artifact": dict(source_release_artifact),
        "source_work_node_sha256": source_release["work_node_sha256"],
        "source_capability_id": source_release["capability_id"],
        "source_capability_version": source_release["capability_version"],
        "source_scope_binding": source_release["scope_binding"],
        "source_input_disposition_id": source_release["input_disposition"][
            "input_disposition_id"
        ],
        "decision": decision,
        "retry_attempt_number": retry_attempt,
        "decided_by": normalized_by,
        "decided_at_utc": decided_at_utc,
        "rationale": normalized_rationale,
    }
    payload["retry_decision_id"] = (
        "retry_decision_" f"{_identity_sha256(payload, 'retry_decision_id')[:16]}"
    )
    return payload


class ResearchTaskActionOutcomeStore:
    def __init__(self, runs_root: Path) -> None:
        self._store = _ContentAddressedStore(
            runs_root,
            directory="action_outcomes",
            filename="research_task_action_outcome.json",
            artifact_type="research_task_action_outcome",
            schema_name="research_task_action_outcome.schema.json",
            identity_field="action_outcome_id",
            identity_pattern=_OUTCOME_ID_PATTERN,
        )

    def persist(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._store.persist(payload)

    def load(
        self,
        *,
        task_id: str,
        action_outcome_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return self._store.load(task_id=task_id, identity=action_outcome_id)


class WorkNodeRetryDecisionStore:
    def __init__(self, runs_root: Path) -> None:
        self._store = _ContentAddressedStore(
            runs_root,
            directory="retry_decisions",
            filename="work_node_retry_decision.json",
            artifact_type="work_node_retry_decision",
            schema_name="work_node_retry_decision.schema.json",
            identity_field="retry_decision_id",
            identity_pattern=_RETRY_ID_PATTERN,
        )

    def persist(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return self._store.persist(payload)

    def load(
        self,
        *,
        task_id: str,
        retry_decision_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        return self._store.load(task_id=task_id, identity=retry_decision_id)


class _ContentAddressedStore:
    def __init__(
        self,
        runs_root: Path,
        *,
        directory: str,
        filename: str,
        artifact_type: str,
        schema_name: str,
        identity_field: str,
        identity_pattern: re.Pattern[str],
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._directory = directory
        self._filename = filename
        self._artifact_type = artifact_type
        self._schema_path = resource_root() / "schemas" / schema_name
        self._identity_field = identity_field
        self._identity_pattern = identity_pattern

    def persist(self, value: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(value)
        self._validate(payload)
        self._validate_identity(payload)
        task_id = str(payload["task_id"])
        identity = str(payload[self._identity_field])
        content = _canonical(payload)
        _reject_credentials(content)
        task_root = self._root / task_id
        _assert_private_directory(task_root, "task root")
        collection = task_root / self._directory
        existed = collection.exists()
        try:
            collection.mkdir(mode=0o700, exist_ok=True)
            if not existed:
                os.chmod(collection, 0o700)
        except OSError as error:
            raise CoordinatorOutcomeError(
                "OUTCOME_STORAGE_UNSAFE",
                "Cannot create the coordinator outcome collection",
            ) from error
        _assert_private_directory(collection, "coordinator outcome collection")
        target = collection / identity
        with FileLock(
            collection / f".{self._directory}.lock",
            error_type=CoordinatorOutcomeError,
            invalid_lock_message="The coordinator outcome lock is unsafe",
        ):
            if target.exists():
                stored, reference = self.load(task_id=task_id, identity=identity)
                if stored != payload:
                    raise CoordinatorOutcomeError(
                        "OUTCOME_ID_COLLISION",
                        "The coordinator outcome ID binds different content",
                    )
                return reference
            staging = Path(tempfile.mkdtemp(prefix=".outcome_staging_", dir=collection))
            os.chmod(staging, 0o700)
            try:
                write_private(staging / self._filename, content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(collection)
            except OSError as error:
                raise CoordinatorOutcomeError(
                    "OUTCOME_PERSISTENCE_FAILED",
                    "Cannot atomically persist the coordinator outcome",
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return artifact_reference(
            artifact_type=self._artifact_type,
            relative_path=(target / self._filename).relative_to(self._root).as_posix(),
            content=content,
        )

    def load(
        self,
        *,
        task_id: str,
        identity: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        _validate_path_identity(task_id, identity, self._identity_pattern)
        task_root = self._root / task_id
        collection = task_root / self._directory
        target = collection / identity
        _assert_private_directory(task_root, "task root")
        _assert_private_directory(collection, "coordinator outcome collection")
        _assert_private_directory(target, "coordinator outcome bundle")
        try:
            names = {path.name for path in target.iterdir()}
        except OSError as error:
            raise CoordinatorOutcomeError(
                "OUTCOME_UNTRUSTED",
                "Cannot enumerate the coordinator outcome bundle",
            ) from error
        if names != {self._filename}:
            raise CoordinatorOutcomeError(
                "OUTCOME_UNTRUSTED",
                "The coordinator outcome bundle has unexpected files",
            )
        path = target / self._filename
        _assert_private_file(path, "coordinator outcome")
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise CoordinatorOutcomeError(
                "OUTCOME_UNTRUSTED",
                "Cannot read the coordinator outcome",
            ) from error
        if not isinstance(payload, dict) or content != _canonical(payload):
            raise CoordinatorOutcomeError(
                "OUTCOME_UNTRUSTED",
                "The coordinator outcome is not canonical JSON",
            )
        _reject_credentials(content)
        self._validate(payload)
        self._validate_identity(payload)
        if payload["task_id"] != task_id or payload[self._identity_field] != identity:
            raise CoordinatorOutcomeError(
                "OUTCOME_UNTRUSTED",
                "The coordinator outcome identity differs from its path",
            )
        return payload, artifact_reference(
            artifact_type=self._artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )

    def _validate(self, payload: Mapping[str, Any]) -> None:
        try:
            schema = json.loads(self._schema_path.read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(dict(payload))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, SchemaError) as error:
            raise CoordinatorOutcomeError(
                "OUTCOME_SCHEMA_UNAVAILABLE",
                "The coordinator outcome Schema cannot be loaded",
            ) from error
        except ValidationError as error:
            raise CoordinatorOutcomeError(
                "OUTCOME_INVALID",
                f"The coordinator outcome is invalid: {error.message}",
            ) from error

    def _validate_identity(self, payload: Mapping[str, Any]) -> None:
        identity = str(payload.get(self._identity_field, ""))
        expected_prefix = identity.rsplit("_", 1)[0] + "_"
        expected = expected_prefix + _identity_sha256(
            payload,
            self._identity_field,
        )[:16]
        if not self._identity_pattern.fullmatch(identity) or identity != expected:
            raise CoordinatorOutcomeError(
                "OUTCOME_IDENTITY_MISMATCH",
                "The coordinator outcome identity failed deterministic replay",
            )


def _identity_sha256(payload: Mapping[str, Any], identity_field: str) -> str:
    identity = dict(payload)
    identity[identity_field] = ""
    return _sha256(identity)


def _sha256(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _canonical(payload: Mapping[str, Any]) -> bytes:
    try:
        return canonical_json_bytes(
            payload,
            error_type=ValueError,
            error_message="Cannot canonicalize coordinator outcome",
        )
    except ValueError as error:
        raise CoordinatorOutcomeError(
            "OUTCOME_INVALID",
            "Cannot canonicalize coordinator outcome",
        ) from error


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=CoordinatorOutcomeError,
        invalid_json_message="The coordinator outcome is not valid JSON",
        sensitive_field_message="The coordinator outcome contains a credential field",
        nesting_message="The coordinator outcome nesting is too deep",
    )


def _validate_path_identity(
    task_id: str,
    identity: str,
    identity_pattern: re.Pattern[str],
) -> None:
    if (
        not _TASK_ID_PATTERN.fullmatch(task_id)
        or ".." in task_id
        or not identity_pattern.fullmatch(identity)
    ):
        raise CoordinatorOutcomeError(
            "OUTCOME_IDENTITY_INVALID",
            "The coordinator outcome path identity is invalid",
        )


def _assert_private_directory(path: Path, label: str) -> None:
    if path.is_symlink():
        raise CoordinatorOutcomeError(
            "OUTCOME_STORAGE_UNSAFE",
            f"The {label} cannot be a symlink",
        )
    try:
        metadata = path.stat()
    except OSError as error:
        raise CoordinatorOutcomeError(
            "OUTCOME_STORAGE_UNSAFE",
            f"The {label} is absent",
        ) from error
    if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) & 0o077:
        raise CoordinatorOutcomeError(
            "OUTCOME_STORAGE_UNSAFE",
            f"The {label} is not a private directory",
        )


def _assert_private_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise CoordinatorOutcomeError(
            "OUTCOME_STORAGE_UNSAFE",
            f"The {label} cannot be a symlink",
        )
    try:
        metadata = path.stat()
    except OSError as error:
        raise CoordinatorOutcomeError(
            "OUTCOME_STORAGE_UNSAFE",
            f"The {label} is absent",
        ) from error
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise CoordinatorOutcomeError(
            "OUTCOME_STORAGE_UNSAFE",
            f"The {label} is not a private regular file",
        )


def _validate_utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise CoordinatorOutcomeError(
            "RETRY_DECISION_INVALID",
            "decided_at_utc must be an ISO 8601 datetime",
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise CoordinatorOutcomeError(
            "RETRY_DECISION_INVALID",
            "decided_at_utc must be UTC",
        )


def _required_text(value: str, field: str, max_length: int) -> str:
    normalized = " ".join(str(value).split())
    if not normalized or len(normalized) > max_length:
        raise CoordinatorOutcomeError(
            "RETRY_DECISION_INVALID",
            f"{field} is invalid",
        )
    return normalized
