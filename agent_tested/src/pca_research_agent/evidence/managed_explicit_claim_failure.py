"""Immutable hard-block terminal for an unrecoverable M4j Host action."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import (
    ControlAction,
    ControlEvent,
    ControlEventKind,
)
from pca_research_agent.coordinator.store import control_event_sha256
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

EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS = (
    "confirms_host_output_cannot_be_safely_adopted",
    "confirms_same_task_must_not_retry",
)
EXPLICIT_CLAIM_FAILURE_CLASSES = (
    "OUTPUT_ATTRIBUTION_LOST",
    "CONFLICTING_BYTES",
    "OUTPUT_VALIDATION_FAILED",
)

_HOST_ACTIONS = {
    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
}
_TERMINAL_ID = re.compile(r"^explicit_claim_failure_terminal_[0-9a-f]{16}$")


class ExplicitClaimFailureTerminalError(RuntimeError):
    """Raised when an M4j hard-block terminal cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ExplicitClaimFailureTerminalBundle:
    terminal: dict[str, Any]
    terminal_artifact: dict[str, Any]


def build_explicit_claim_failure_terminal(
    *,
    source_action_intent: ControlEvent,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    failure_class: str,
    failure_reason: str,
    confirmation: Mapping[str, bool],
    recorded_at_utc: str,
) -> dict[str, Any]:
    if (
        source_action_intent.event_kind is not ControlEventKind.ACTION_INTENT
        or source_action_intent.schema_version != "8.0.0"
        or source_action_intent.action_type not in _HOST_ACTIONS
    ):
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim failure requires one pending v8 Host action"
        )
    if failure_class not in EXPLICIT_CLAIM_FAILURE_CLASSES:
        raise ExplicitClaimFailureTerminalError("Unsupported Explicit Claim Host failure class")
    reason = " ".join(failure_reason.split())
    if not reason or len(reason) > 2000:
        raise ExplicitClaimFailureTerminalError("Explicit Claim failure reason is invalid")
    if set(confirmation) != set(EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS) or any(
        item is not True for item in confirmation.values()
    ):
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim failure requires every exact confirmation"
        )
    _utc(recorded_at_utc)
    action = source_action_intent.action_type
    assert action is not None
    expected = {
        "task_id": source_action_intent.task_id,
        "action_type": action.value,
        "action_key_sha256": source_action_intent.action_key_sha256,
        "model_executor_identity_sha256": (source_action_intent.model_executor_identity_sha256),
        "explicit_claim_entry_id": source_action_intent.explicit_claim_entry_id,
        "explicit_claim_access_decision_id": (
            source_action_intent.explicit_claim_access_decision_id
        ),
        "explicit_claim_execution_release_sha256": (
            source_action_intent.explicit_claim_execution_release_sha256
        ),
        "inner_explicit_claim_workflow_id": (source_action_intent.explicit_claim_inner_workflow_id),
    }
    if any(value is None for value in expected.values()) or any(
        request.get(key) != value for key, value in expected.items()
    ):
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim Host request differs from its failure intent"
        )
    if (
        source_action_intent.model_action_request_artifact != dict(request_artifact)
        or request_artifact.get("artifact_type") != "research_task_model_action_request"
    ):
        raise ExplicitClaimFailureTerminalError("Explicit Claim failure request Artifact drifted")
    proposal_id = source_action_intent.explicit_claim_proposal_bundle_id
    if (action is ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL and proposal_id is not None) or (
        action is ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW and proposal_id is None
    ):
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim failure predecessor differs from its stage"
        )
    identity = {
        "task_id": source_action_intent.task_id,
        "control_session_id": str(request["control_session_id"]),
        "source_action_type": action.value,
        "source_action_intent_event_id": source_action_intent.event_id,
        "source_action_intent_sha256": control_event_sha256(source_action_intent),
        "source_action_key_sha256": str(source_action_intent.action_key_sha256),
        "explicit_claim_entry_id": str(source_action_intent.explicit_claim_entry_id),
        "explicit_claim_access_decision_id": str(
            source_action_intent.explicit_claim_access_decision_id
        ),
        "explicit_claim_attempt_id": str(source_action_intent.explicit_claim_attempt_id),
        "explicit_claim_execution_release_sha256": str(
            source_action_intent.explicit_claim_execution_release_sha256
        ),
        "inner_explicit_claim_workflow_id": str(
            source_action_intent.explicit_claim_inner_workflow_id
        ),
        "explicit_claim_proposal_bundle_id": proposal_id,
        "model_action_request_id": str(request["model_action_request_id"]),
        "model_action_request_artifact": dict(request_artifact),
        "model_executor_identity_sha256": str(source_action_intent.model_executor_identity_sha256),
        "failure_code": "EXPLICIT_CLAIM_HOST_ACTION_UNRECOVERABLE",
        "failure_class": failure_class,
        "failure_reason": reason,
        "confirmation": {key: True for key in EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS},
        "retry_same_task": False,
        "requires_new_task": True,
        "claims_formulated": False,
        "can_prepare_claim_direction_entry": False,
        "can_execute_claim_direction": False,
        "can_enter_claim_ledger": False,
    }
    terminal_id = f"explicit_claim_failure_terminal_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "explicit_claim_failure_terminal_id": terminal_id,
        **identity,
        "recorded_at_utc": recorded_at_utc,
    }
    terminal = {**body, "failure_terminal_sha256": _sha(body)}
    _validate_schema(terminal)
    return terminal


class ExplicitClaimFailureTerminalStore:
    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist(
        self,
        *,
        terminal: Mapping[str, Any],
        source_action_intent: ControlEvent,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
    ) -> ExplicitClaimFailureTerminalBundle:
        expected = build_explicit_claim_failure_terminal(
            source_action_intent=source_action_intent,
            request=request,
            request_artifact=request_artifact,
            failure_class=str(terminal["failure_class"]),
            failure_reason=str(terminal["failure_reason"]),
            confirmation=dict(terminal["confirmation"]),
            recorded_at_utc=str(terminal["recorded_at_utc"]),
        )
        if dict(terminal) != expected:
            raise ExplicitClaimFailureTerminalError(
                "Explicit Claim failure terminal identity drifted"
            )
        terminal_id = str(terminal["explicit_claim_failure_terminal_id"])
        path = self._path(
            str(terminal["task_id"]),
            str(terminal["source_action_key_sha256"]),
            terminal_id,
        )
        content = _canonical(terminal)
        _reject_sensitive(content)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ExplicitClaimFailureTerminalError,
            invalid_directory_message="Explicit Claim failure Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=ExplicitClaimFailureTerminalError,
            invalid_lock_message="Explicit Claim failure Store lock is unsafe",
        ):
            if path.exists():
                stored = _read(path)
                if stored != dict(terminal):
                    raise ExplicitClaimFailureTerminalError(
                        "Explicit Claim failure terminal identity collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return ExplicitClaimFailureTerminalBundle(
            dict(terminal),
            artifact_reference(
                artifact_type="explicit_claim_attempt_failure_terminal",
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
    ) -> ExplicitClaimFailureTerminalBundle:
        directory = (
            self._root
            / source_action_intent.task_id
            / "explicit_claim"
            / "failure_terminals"
            / str(source_action_intent.action_key_sha256)
        )
        matches = list(directory.glob("explicit_claim_failure_terminal_*.json"))
        if len(matches) != 1:
            raise ExplicitClaimFailureTerminalError(
                "Explicit Claim failure terminal is unavailable or ambiguous"
            )
        terminal = _read(matches[0])
        return self.persist(
            terminal=terminal,
            source_action_intent=source_action_intent,
            request=request,
            request_artifact=request_artifact,
        )

    def _path(self, task_id: str, action_key: str, terminal_id: str) -> Path:
        if not re.fullmatch(r"^[0-9a-f]{64}$", action_key) or not _TERMINAL_ID.fullmatch(
            terminal_id
        ):
            raise ExplicitClaimFailureTerminalError(
                "Explicit Claim failure terminal path is invalid"
            )
        return (
            self._root
            / task_id
            / "explicit_claim"
            / "failure_terminals"
            / action_key
            / f"{terminal_id}.json"
        )


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ExplicitClaimFailureTerminalError,
        error_message="Explicit Claim failure JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim failure JSON is unavailable"
        ) from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ExplicitClaimFailureTerminalError("Explicit Claim failure JSON is not canonical")
    return payload


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim failure timestamp is invalid"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim failure timestamp requires an offset"
        )


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ExplicitClaimFailureTerminalError,
        invalid_json_message="Explicit Claim failure JSON is invalid",
        sensitive_field_message="Explicit Claim failure contains a credential",
        nesting_message="Explicit Claim failure nesting is unsafe",
    )


def _validate_schema(payload: Mapping[str, Any]) -> None:
    path = (
        resource_root()
        / "schemas"
        / "explicit_claim_attempt_failure_terminal.schema.json"
    )
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ExplicitClaimFailureTerminalError(
            "Explicit Claim failure terminal failed schema validation"
        ) from error
