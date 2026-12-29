"""Receipt-free hard-block terminal for unrecoverable M4k Host actions."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import ControlAction, ControlEvent, ControlEventKind
from pca_research_agent.coordinator.store import control_event_sha256
from pca_research_agent.evidence.managed_claim_direction_attempts import (
    ClaimDirectionRejectedAttemptBundle,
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

CLAIM_DIRECTION_FAILURE_CLASSES = (
    "ATTEMPT_ENVELOPE_EXHAUSTED",
    "OUTPUT_ATTRIBUTION_LOST",
    "CONFLICTING_BYTES",
    "HOST_RESULT_UNRECOVERABLE",
)
CLAIM_DIRECTION_FAILURE_CONFIRMATIONS = (
    "FAILURE_APPLIES_TO_EXACT_PENDING_HOST_ACTION",
    "NO_VALID_SUCCESS_RECEIPT_EXISTS",
    "NO_SCIENTIFIC_DIRECTION_CONCLUSION_IS_CREATED",
    "SAME_ENTRY_CANNOT_RETRY",
    "NEW_PLAN_AND_CONTRACT_REQUIRE_RESEARCHER_APPROVAL",
)

_HOST_ACTIONS = {
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
}
_TERMINAL_ID = re.compile(r"^claim_direction_failure_terminal_[0-9a-f]{16}$")


class ClaimDirectionFailureTerminalError(RuntimeError):
    """Raised when an M4k failure terminal cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ClaimDirectionFailureTerminalBundle:
    terminal: dict[str, Any]
    terminal_artifact: dict[str, Any]


def build_claim_direction_failure_terminal(
    *,
    source_action_intent: ControlEvent,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    inner_direction_workflow_ids: Sequence[str],
    rejected_attempts: Sequence[ClaimDirectionRejectedAttemptBundle],
    failure_class: str,
    failure_reason: str,
    confirmation: Mapping[str, bool],
    recorded_at_utc: str,
) -> dict[str, Any]:
    """Build one immutable failure terminal without a model success receipt."""

    action = source_action_intent.action_type
    if (
        source_action_intent.event_kind is not ControlEventKind.ACTION_INTENT
        or source_action_intent.schema_version != "9.0.0"
        or action not in _HOST_ACTIONS
    ):
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction failure requires one pending v9 Host action"
        )
    if failure_class not in CLAIM_DIRECTION_FAILURE_CLASSES:
        raise ClaimDirectionFailureTerminalError("Unsupported Claim Direction Host failure class")
    reason = " ".join(failure_reason.split())
    if not reason or len(reason) > 2_000:
        raise ClaimDirectionFailureTerminalError("Claim Direction failure reason is invalid")
    if set(confirmation) != set(CLAIM_DIRECTION_FAILURE_CONFIRMATIONS) or any(
        value is not True for value in confirmation.values()
    ):
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction failure requires every exact confirmation"
        )
    _utc(recorded_at_utc)
    assert action is not None
    expected = {
        "task_id": source_action_intent.task_id,
        "action_type": action.value,
        "action_key_sha256": source_action_intent.action_key_sha256,
        "model_executor_identity_sha256": (source_action_intent.model_executor_identity_sha256),
        "claim_direction_entry_id": source_action_intent.claim_direction_entry_id,
        "claim_direction_access_decision_id": (
            source_action_intent.claim_direction_access_decision_id
        ),
        "claim_direction_attempt_id": source_action_intent.claim_direction_attempt_id,
        "claim_direction_execution_release_sha256": (
            source_action_intent.claim_direction_execution_release_sha256
        ),
        "batch_digest": source_action_intent.claim_direction_batch_digest,
    }
    if any(value is None for value in expected.values()) or any(
        request.get(key) != value for key, value in expected.items()
    ):
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction Host request differs from its failure intent"
        )
    if (
        source_action_intent.model_action_request_artifact != dict(request_artifact)
        or request_artifact.get("artifact_type") != "research_task_model_action_request"
    ):
        raise ClaimDirectionFailureTerminalError("Claim Direction failure request Artifact drifted")
    proposal_id = source_action_intent.claim_direction_proposal_bundle_id
    if (
        action is ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL and proposal_id is not None
    ) or (action is ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW and proposal_id is None):
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction failure predecessor differs from its stage"
        )
    rejection_index = []
    for expected_index, item in enumerate(rejected_attempts, start=1):
        rejection = item.rejection
        if (
            rejection.get("task_id") != source_action_intent.task_id
            or rejection.get("action_type") != action.value
            or rejection.get("claim_direction_attempt_id")
            != source_action_intent.claim_direction_attempt_id
            or rejection.get("model_action_request_id") != request.get("model_action_request_id")
            or rejection.get("attempt_index") != expected_index
        ):
            raise ClaimDirectionFailureTerminalError(
                "Claim Direction rejected attempt chain drifted"
            )
        rejection_index.append(
            {
                "attempt_index": expected_index,
                "claim_direction_rejected_attempt_id": rejection[
                    "claim_direction_rejected_attempt_id"
                ],
                "rejection_artifact": item.rejection_artifact,
                "output_artifact": item.output_artifact,
                "failure_code": rejection["failure_code"],
                "can_retry": rejection["can_retry"],
            }
        )
    if failure_class == "ATTEMPT_ENVELOPE_EXHAUSTED" and (
        not rejection_index or rejection_index[-1]["can_retry"] is not False
    ):
        raise ClaimDirectionFailureTerminalError(
            "Attempt exhaustion requires a final non-retryable rejected attempt"
        )
    if failure_class == "OUTPUT_ATTRIBUTION_LOST" and (
        not rejection_index or rejection_index[-1]["failure_code"] != "OUTPUT_ATTRIBUTION_LOST"
    ):
        raise ClaimDirectionFailureTerminalError(
            "Attribution failure requires its exact rejected output"
        )
    workflow_ids = [str(item) for item in inner_direction_workflow_ids]
    if (
        not workflow_ids
        or len(workflow_ids) != len(set(workflow_ids))
        or any(not re.fullmatch(r"^direction_[0-9a-f]{16}$", item) for item in workflow_ids)
    ):
        raise ClaimDirectionFailureTerminalError("Claim Direction failure workflow IDs are invalid")
    identity = {
        "task_id": source_action_intent.task_id,
        "control_session_id": str(request["control_session_id"]),
        "source_action_type": action.value,
        "source_action_intent_event_id": source_action_intent.event_id,
        "source_action_intent_sha256": control_event_sha256(source_action_intent),
        "source_action_key_sha256": str(source_action_intent.action_key_sha256),
        "claim_direction_entry_id": str(source_action_intent.claim_direction_entry_id),
        "claim_direction_access_decision_id": str(
            source_action_intent.claim_direction_access_decision_id
        ),
        "claim_direction_attempt_id": str(source_action_intent.claim_direction_attempt_id),
        "claim_direction_execution_release_sha256": str(
            source_action_intent.claim_direction_execution_release_sha256
        ),
        "claim_direction_proposal_bundle_id": proposal_id,
        "batch_digest": str(source_action_intent.claim_direction_batch_digest),
        "inner_direction_workflow_ids": workflow_ids,
        "model_action_request_id": str(request["model_action_request_id"]),
        "model_action_request_artifact": dict(request_artifact),
        "model_executor_identity_sha256": str(source_action_intent.model_executor_identity_sha256),
        "rejected_attempt_index": rejection_index,
        "failure_code": "CLAIM_DIRECTION_HOST_ACTION_UNRECOVERABLE",
        "failure_class": failure_class,
        "failure_reason": reason,
        "confirmation": {key: True for key in CLAIM_DIRECTION_FAILURE_CONFIRMATIONS},
        "retry_same_entry": False,
        "requires_new_plan_and_contract": True,
        "claim_direction_executed": False,
        "can_prepare_evidence_appraisal_entry": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
    }
    terminal_id = f"claim_direction_failure_terminal_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_failure_terminal_id": terminal_id,
        **identity,
        "recorded_at_utc": recorded_at_utc,
    }
    terminal = {**body, "failure_terminal_sha256": _sha(body)}
    _validate_schema(terminal)
    return terminal


class ClaimDirectionFailureTerminalStore:
    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist(
        self,
        *,
        terminal: Mapping[str, Any],
        source_action_intent: ControlEvent,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
        inner_direction_workflow_ids: Sequence[str],
        rejected_attempts: Sequence[ClaimDirectionRejectedAttemptBundle],
    ) -> ClaimDirectionFailureTerminalBundle:
        expected = build_claim_direction_failure_terminal(
            source_action_intent=source_action_intent,
            request=request,
            request_artifact=request_artifact,
            inner_direction_workflow_ids=inner_direction_workflow_ids,
            rejected_attempts=rejected_attempts,
            failure_class=str(terminal["failure_class"]),
            failure_reason=str(terminal["failure_reason"]),
            confirmation=dict(terminal["confirmation"]),
            recorded_at_utc=str(terminal["recorded_at_utc"]),
        )
        if dict(terminal) != expected:
            raise ClaimDirectionFailureTerminalError(
                "Claim Direction failure terminal identity drifted"
            )
        path = self._path(
            task_id=str(terminal["task_id"]),
            action_key=str(terminal["source_action_key_sha256"]),
            terminal_id=str(terminal["claim_direction_failure_terminal_id"]),
        )
        content = _canonical(terminal)
        _reject_sensitive(content)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ClaimDirectionFailureTerminalError,
            invalid_directory_message="Claim Direction failure Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=ClaimDirectionFailureTerminalError,
            invalid_lock_message="Claim Direction failure Store lock is unsafe",
        ):
            if path.exists():
                stored = _read(path)
                if stored != dict(terminal):
                    raise ClaimDirectionFailureTerminalError(
                        "Claim Direction failure terminal identity collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return ClaimDirectionFailureTerminalBundle(
            dict(terminal),
            artifact_reference(
                artifact_type="claim_direction_attempt_failure_terminal",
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
        inner_direction_workflow_ids: Sequence[str],
        rejected_attempts: Sequence[ClaimDirectionRejectedAttemptBundle],
    ) -> ClaimDirectionFailureTerminalBundle:
        directory = (
            self._root
            / source_action_intent.task_id
            / "claim_direction"
            / "failure_terminals"
            / str(source_action_intent.action_key_sha256)
        )
        matches = list(directory.glob("claim_direction_failure_terminal_*.json"))
        if len(matches) != 1:
            raise ClaimDirectionFailureTerminalError(
                "Claim Direction failure terminal is unavailable or ambiguous"
            )
        terminal = _read(matches[0])
        return self.persist(
            terminal=terminal,
            source_action_intent=source_action_intent,
            request=request,
            request_artifact=request_artifact,
            inner_direction_workflow_ids=inner_direction_workflow_ids,
            rejected_attempts=rejected_attempts,
        )

    def _path(self, *, task_id: str, action_key: str, terminal_id: str) -> Path:
        if (
            not re.fullmatch(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$", task_id)
            or not re.fullmatch(r"^[0-9a-f]{64}$", action_key)
            or not _TERMINAL_ID.fullmatch(terminal_id)
        ):
            raise ClaimDirectionFailureTerminalError(
                "Claim Direction failure terminal path is invalid"
            )
        return (
            self._root
            / task_id
            / "claim_direction"
            / "failure_terminals"
            / action_key
            / f"{terminal_id}.json"
        )


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ClaimDirectionFailureTerminalError,
        error_message="Claim Direction failure JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction failure JSON is unavailable"
        ) from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ClaimDirectionFailureTerminalError("Claim Direction failure JSON is not canonical")
    return payload


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction failure timestamp is invalid"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction failure timestamp requires an offset"
        )


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ClaimDirectionFailureTerminalError,
        invalid_json_message="Claim Direction failure JSON is invalid",
        sensitive_field_message="Claim Direction failure contains a credential",
        nesting_message="Claim Direction failure nesting is unsafe",
    )


def _validate_schema(payload: Mapping[str, Any]) -> None:
    path = (
        resource_root()
        / "schemas"
        / "claim_direction_attempt_failure_terminal.schema.json"
    )
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ClaimDirectionFailureTerminalError(
            "Claim Direction failure terminal failed schema validation"
        ) from error
