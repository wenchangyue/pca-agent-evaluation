"""Closed M5 task-completion vocabulary and bounded workflow adapters."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import ActionOwner, ControlAction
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
from pca_research_agent.task_completion.focused_delivery_scope import (
    FocusedDeliveryScopeAdapter,
    FocusedDeliveryScopeAdapterError,
)

M5_COORDINATOR_CONTRACT_VERSION = "m5-0.1.0"
M5_SEMANTIC_DISPATCH_CONTRACT_VERSION = "m5-0.2.0"
M5_ROUTE_A_CONTRACT_VERSION = "m5-0.3.0"
M5_EVIDENCE_COMPLETION_CONTRACT_VERSION = "m5-0.4.0"
M5_ROUTE_A_CONTRACT_VERSIONS = frozenset(
    {M5_ROUTE_A_CONTRACT_VERSION, M5_EVIDENCE_COMPLETION_CONTRACT_VERSION}
)
M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS = frozenset(
    {M5_SEMANTIC_DISPATCH_CONTRACT_VERSION, *M5_ROUTE_A_CONTRACT_VERSIONS}
)
M5_COORDINATOR_CONTRACT_VERSIONS = frozenset(
    {M5_COORDINATOR_CONTRACT_VERSION, *M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS}
)
HISTORICAL_COORDINATOR_CONTRACT_VERSION = "m4a-0.1.0"
CLAIM_GATED_COORDINATOR_CONTRACT_VERSION = "claim-gated-0.1.0"
SUPPORTED_COORDINATOR_CONTRACT_VERSIONS = frozenset(
    {HISTORICAL_COORDINATOR_CONTRACT_VERSION, *M5_COORDINATOR_CONTRACT_VERSIONS,
     CLAIM_GATED_COORDINATOR_CONTRACT_VERSION}
)

M5_TASK_COMPLETION_ACTIONS = frozenset(
    {
        ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING,
        ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL,
        ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW,
        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
        ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
        ControlAction.SELECT_COVERAGE_EPOCH,
        ControlAction.ADJUDICATE_EXECUTION_COVERAGE,
        ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
        ControlAction.CAPTURE_REPORT_WRITING_INPUTS,
        ControlAction.SUBMIT_REPORT_PROPOSAL,
        ControlAction.FINALIZE_REPORT_REVIEW,
        ControlAction.DECIDE_REPORT_RESULT,
        ControlAction.SELECT_APPROVED_REPORT,
        ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
        ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
        ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
    }
)

M5_TASK_COMPLETION_PERMISSION_BY_ACTION = {
    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: (
        "control_submit_evidence_delivery_scope_proposal"
    ),
    ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING: (
        "control_prepare_focused_delivery_scope_authoring"
    ),
    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: (
        "control_submit_focused_delivery_scope_proposal"
    ),
    ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW: "control_prepare_delivery_scope_review",
    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: "control_finalize_delivery_scope_review",
    ControlAction.DECIDE_DELIVERY_SCOPE_RESULT: "control_decide_delivery_scope_result",
    ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH: ("control_capture_execution_coverage_epoch"),
    ControlAction.SELECT_COVERAGE_EPOCH: "control_select_coverage_epoch",
    ControlAction.ADJUDICATE_EXECUTION_COVERAGE: ("control_adjudicate_execution_coverage"),
    ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION: (
        "control_decide_replan_or_resolve_execution"
    ),
    ControlAction.CAPTURE_REPORT_WRITING_INPUTS: "control_capture_report_writing_inputs",
    ControlAction.SUBMIT_REPORT_PROPOSAL: "control_submit_report_proposal",
    ControlAction.FINALIZE_REPORT_REVIEW: "control_finalize_report_review",
    ControlAction.DECIDE_REPORT_RESULT: "control_decide_report_result",
    ControlAction.SELECT_APPROVED_REPORT: "control_select_approved_report",
    ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION: (
        "control_prepare_research_task_terminal_decision"
    ),
    ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION: (
        "control_prepare_blocked_research_task_terminal_decision"
    ),
    ControlAction.DECIDE_RESEARCH_TASK_TERMINAL: "control_decide_research_task_terminal",
}

M5_TASK_COMPLETION_ADOPTION_PERMISSIONS = (
    "control_adopt_evidence_delivery_scope_proposal",
    "control_adopt_focused_delivery_scope_proposal",
    "control_adopt_delivery_scope_review",
    "control_adopt_report_proposal",
    "control_adopt_report_review",
)

M5_TASK_COMPLETION_CANCELLATION_PERMISSION = "control_cancel_pending_task_completion_model_action"

M5_F2_SEQUENCE = (
    ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING,
    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
    ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW,
    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
    ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
)
M5_EVIDENCE_F2_SEQUENCE = (
    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL,
    *M5_F2_SEQUENCE[2:],
)
M5_F2_ACTIONS = frozenset((*M5_F2_SEQUENCE, *M5_EVIDENCE_F2_SEQUENCE))


def m5_f2_sequence(contract_version: str) -> tuple[ControlAction, ...]:
    """The opt-in Evidence contract does not reinterpret old focused sessions."""
    return (M5_EVIDENCE_F2_SEQUENCE
            if contract_version == M5_EVIDENCE_COMPLETION_CONTRACT_VERSION
            else M5_F2_SEQUENCE)

M5_F2_MODEL_ACTIONS = frozenset(
    {
        ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL,
        ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
    }
)

M5_F3_ACTIONS = frozenset(
    {
        ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
        ControlAction.SELECT_COVERAGE_EPOCH,
        ControlAction.ADJUDICATE_EXECUTION_COVERAGE,
        ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
    }
)

M5_F4_SEQUENCE = (
    ControlAction.CAPTURE_REPORT_WRITING_INPUTS,
    ControlAction.SUBMIT_REPORT_PROPOSAL,
    ControlAction.FINALIZE_REPORT_REVIEW,
    ControlAction.DECIDE_REPORT_RESULT,
)
M5_F4_ACTIONS = frozenset((*M5_F4_SEQUENCE, ControlAction.SELECT_APPROVED_REPORT))
M5_F4_MODEL_ACTIONS = frozenset(
    {
        ControlAction.SUBMIT_REPORT_PROPOSAL,
        ControlAction.FINALIZE_REPORT_REVIEW,
    }
)

M5_F5_ACTIONS = frozenset(
    {
        ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
        ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
        ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
    }
)

_OWNER_BY_ACTION = {
    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: ActionOwner.MODEL,
    ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING: ActionOwner.RUNTIME,
    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: ActionOwner.MODEL,
    ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW: ActionOwner.RUNTIME,
    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: ActionOwner.MODEL,
    ControlAction.DECIDE_DELIVERY_SCOPE_RESULT: ActionOwner.RESEARCHER,
    ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH: ActionOwner.RUNTIME,
    ControlAction.SELECT_COVERAGE_EPOCH: ActionOwner.RESEARCHER,
    ControlAction.ADJUDICATE_EXECUTION_COVERAGE: ActionOwner.RUNTIME,
    ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION: ActionOwner.RESEARCHER,
    ControlAction.CAPTURE_REPORT_WRITING_INPUTS: ActionOwner.RUNTIME,
    ControlAction.SUBMIT_REPORT_PROPOSAL: ActionOwner.MODEL,
    ControlAction.FINALIZE_REPORT_REVIEW: ActionOwner.MODEL,
    ControlAction.DECIDE_REPORT_RESULT: ActionOwner.RESEARCHER,
    ControlAction.SELECT_APPROVED_REPORT: ActionOwner.RESEARCHER,
    ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION: ActionOwner.RUNTIME,
    ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION: ActionOwner.RUNTIME,
    ControlAction.DECIDE_RESEARCH_TASK_TERMINAL: ActionOwner.RESEARCHER,
}


def task_completion_action_owner(action: ControlAction | str) -> ActionOwner:
    """Return the frozen M5 owner for one task-completion action."""

    try:
        normalized = ControlAction(action)
        return _OWNER_BY_ACTION[normalized]
    except (KeyError, ValueError) as error:
        raise TaskCompletionActionError(
            "Action is outside the M5 task-completion vocabulary"
        ) from error


_DELEGATED_ACTION_MAP = {
    "PROPOSE_INITIAL_DELIVERY_SCOPE": ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING,
    "COMPLETE_DELIVERY_SCOPE_APPROVAL": ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW,
    "RESOLVE_DELIVERY_SCOPE": ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
    "CAPTURE_EXECUTION_COVERAGE_EPOCH": ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
    "SELECT_COVERAGE_EPOCH": ControlAction.SELECT_COVERAGE_EPOCH,
    "ADJUDICATE_EXECUTION_COVERAGE": ControlAction.ADJUDICATE_EXECUTION_COVERAGE,
    "REPLAN_OR_RESOLVE_EXECUTION": ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
    "CAPTURE_REPORT_WRITING_INPUTS": ControlAction.CAPTURE_REPORT_WRITING_INPUTS,
    "SELECT_APPROVED_REPORT": ControlAction.SELECT_APPROVED_REPORT,
    "PREPARE_RESEARCH_TASK_TERMINAL_DECISION": (
        ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION
    ),
}


class TaskCompletionFrontierError(RuntimeError):
    """Raised when a completion frontier cannot be mapped without guessing."""


class TaskCompletionActionError(RuntimeError):
    """Raised when a bounded M5 task-completion Artifact cannot be trusted."""


def _canonical(value: Any, message: str) -> bytes:
    return canonical_json_bytes(
        value,
        error_type=TaskCompletionActionError,
        error_message=message,
    )


@dataclass(frozen=True, slots=True)
class FocusedDeliveryScopeAuthoringPacketBundle:
    task_id: str
    packet_id: str
    packet: dict[str, Any]
    artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class TaskCompletionModelActionCancellationBundle:
    task_id: str
    cancellation_id: str
    cancellation: dict[str, Any]
    artifact: dict[str, Any]


class FocusedDeliveryScopeAuthoringPacketStore:
    """Persist a minimal source lock for one focused E2n authoring request."""

    _TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
    _PACKET_PATTERN = re.compile(r"^delivery_scope_authoring_packet_[0-9a-f]{16}$")

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_path = (
            resource_root()
            / "schemas"
            / "focused_delivery_scope_authoring_packet.schema.json"
        )

    def persist(self, prepared: Mapping[str, Any]) -> FocusedDeliveryScopeAuthoringPacketBundle:
        value = dict(prepared)
        task_id = self._task_id(value.get("task_id"))
        try:
            focused_artifact = dict(value["focused_plan_compilation_artifact"])
            locked_scope_seed = list(value["locked_scope_seed"])
            model_request = dict(value["model_request"])
        except (KeyError, TypeError, ValueError) as error:
            raise TaskCompletionActionError(
                "Focused delivery-scope preparation is incomplete"
            ) from error
        packet: dict[str, Any] = {
            "schema_version": "1.0.0",
            "packet_id": "",
            "task_id": task_id,
            "focused_plan_compilation_id": value.get("focused_plan_compilation_id"),
            "focused_plan_compilation_artifact": focused_artifact,
            "source_decomposition_bundle_id": value.get("source_decomposition_bundle_id"),
            "source_graph_id": value.get("source_graph_id"),
            "execution_graph_id": value.get("execution_graph_id"),
            "execution_review_id": value.get("execution_review_id"),
            "root_plan_id": value.get("root_plan_id"),
            "task_completion_route": value.get("task_completion_route", "NORMAL"),
            "parent_delivery_scope_contract_id": value.get("parent_delivery_scope_contract_id"),
            "parent_delivery_scope_contract_artifact": value.get(
                "parent_delivery_scope_contract_artifact"
            ),
            "parent_delivery_scope_approval_id": value.get("parent_delivery_scope_approval_id"),
            "parent_delivery_scope_approval_artifact": value.get(
                "parent_delivery_scope_approval_artifact"
            ),
            "source_replan_decision_id": value.get("source_replan_decision_id"),
            "source_replan_decision_artifact": value.get("source_replan_decision_artifact"),
            "locked_scope_seed_sha256": self._sha256(locked_scope_seed),
            "model_request_sha256": self._sha256(model_request),
            "prepared_context_sha256": self._sha256(value),
        }
        packet["packet_id"] = self._content_id(packet)
        self._validate(packet)
        content = _canonical(packet, "Cannot canonicalize authoring packet")
        self._reject_sensitive(content)
        directory = self._directory(task_id, create=True)
        target = directory / f"{packet['packet_id']}.json"
        with FileLock(
            directory / ".authoring_packets.lock",
            error_type=TaskCompletionActionError,
            invalid_lock_message="Authoring packet lock is unsafe",
        ):
            if target.exists():
                existing = self.load(task_id=task_id, packet_id=str(packet["packet_id"]))
                if existing.packet != packet:
                    raise TaskCompletionActionError("Authoring packet ID binds different content")
                return existing
            write_private(target, content)
            fsync_directory(directory)
        return self.load(task_id=task_id, packet_id=str(packet["packet_id"]))

    def load(
        self,
        *,
        task_id: str,
        packet_id: str,
    ) -> FocusedDeliveryScopeAuthoringPacketBundle:
        normalized_task = self._task_id(task_id)
        if not self._PACKET_PATTERN.fullmatch(packet_id):
            raise TaskCompletionActionError("Authoring packet ID is invalid")
        path = self._directory(normalized_task, create=False) / f"{packet_id}.json"
        try:
            metadata = path.lstat()
            content = path.read_bytes()
            packet = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise TaskCompletionActionError("Cannot load authoring packet") from error
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise TaskCompletionActionError("Authoring packet file is unsafe")
        if not isinstance(packet, dict) or content != _canonical(
            packet,
            "Cannot canonicalize authoring packet",
        ):
            raise TaskCompletionActionError("Authoring packet is not canonical JSON")
        self._validate(packet)
        self._reject_sensitive(content)
        if (
            packet.get("task_id") != normalized_task
            or packet.get("packet_id") != packet_id
            or self._content_id(packet) != packet_id
        ):
            raise TaskCompletionActionError("Authoring packet identity failed verification")
        return FocusedDeliveryScopeAuthoringPacketBundle(
            task_id=normalized_task,
            packet_id=packet_id,
            packet=packet,
            artifact=artifact_reference(
                artifact_type="focused_delivery_scope_authoring_packet",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def verify_prepared_context(
        self,
        *,
        bundle: FocusedDeliveryScopeAuthoringPacketBundle,
        prepared: Mapping[str, Any],
    ) -> None:
        value = dict(prepared)
        checks = {
            "task_id": value.get("task_id"),
            "focused_plan_compilation_id": value.get("focused_plan_compilation_id"),
            "focused_plan_compilation_artifact": value.get("focused_plan_compilation_artifact"),
            "source_decomposition_bundle_id": value.get("source_decomposition_bundle_id"),
            "source_graph_id": value.get("source_graph_id"),
            "execution_graph_id": value.get("execution_graph_id"),
            "execution_review_id": value.get("execution_review_id"),
            "root_plan_id": value.get("root_plan_id"),
            "task_completion_route": value.get("task_completion_route", "NORMAL"),
            "parent_delivery_scope_contract_id": value.get("parent_delivery_scope_contract_id"),
            "parent_delivery_scope_contract_artifact": value.get(
                "parent_delivery_scope_contract_artifact"
            ),
            "parent_delivery_scope_approval_id": value.get("parent_delivery_scope_approval_id"),
            "parent_delivery_scope_approval_artifact": value.get(
                "parent_delivery_scope_approval_artifact"
            ),
            "source_replan_decision_id": value.get("source_replan_decision_id"),
            "source_replan_decision_artifact": value.get("source_replan_decision_artifact"),
            "locked_scope_seed_sha256": self._sha256(value.get("locked_scope_seed")),
            "model_request_sha256": self._sha256(value.get("model_request")),
            "prepared_context_sha256": self._sha256(value),
        }
        if any(bundle.packet.get(name) != expected for name, expected in checks.items()):
            raise TaskCompletionActionError(
                "Current focused authoring context differs from its immutable packet"
            )

    def _directory(self, task_id: str, *, create: bool) -> Path:
        directory = (
            self._root
            / task_id
            / "coordinator"
            / "task_completion"
            / "focused_delivery_scope_authoring"
        )
        ensure_private_directory_chain(
            self._root,
            directory,
            error_type=TaskCompletionActionError,
            invalid_directory_message="Authoring packet directory is unsafe",
            create=create,
        )
        return directory

    def _validate(self, packet: Mapping[str, Any]) -> None:
        try:
            schema = json.loads(self._schema_path.read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(dict(packet))
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise TaskCompletionActionError("Authoring packet failed schema validation") from error

    @classmethod
    def _task_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not cls._TASK_PATTERN.fullmatch(value):
            raise TaskCompletionActionError("task_id is invalid")
        return value

    @staticmethod
    def _sha256(value: Any) -> str:
        return hashlib.sha256(
            _canonical(value, "Cannot canonicalize authoring packet input")
        ).hexdigest()

    @staticmethod
    def _content_id(packet: Mapping[str, Any]) -> str:
        identity = dict(packet)
        identity["packet_id"] = ""
        return (
            "delivery_scope_authoring_packet_"
            + hashlib.sha256(
                _canonical(identity, "Cannot canonicalize authoring packet identity")
            ).hexdigest()[:16]
        )

    @staticmethod
    def _reject_sensitive(content: bytes) -> None:
        reject_sensitive_json_fields(
            content,
            error_type=TaskCompletionActionError,
            invalid_json_message="Authoring packet credential scan could not parse JSON",
            sensitive_field_message="Authoring packet contains credential-like fields",
            nesting_message="Authoring packet exceeds the credential-scan nesting limit",
        )


class TaskCompletionModelActionCancellationStore:
    """Persist the sole researcher-owned closure for one pending M5 model request."""

    _TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
    _ID_PATTERN = re.compile(r"^task_completion_model_action_cancellation_[0-9a-f]{16}$")

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_path = (
            resource_root()
            / "schemas"
            / "task_completion_model_action_cancellation.schema.json"
        )

    def persist(
        self,
        *,
        task_id: str,
        action_type: ControlAction,
        source_action_intent_event_id: str,
        source_action_key_sha256: str,
        model_action_request_artifact: Mapping[str, Any],
        researcher_id: str,
        cancellation_reason: str,
        confirmation: Mapping[str, Any],
        cancelled_at_utc: str,
    ) -> TaskCompletionModelActionCancellationBundle:
        if action_type not in M5_F2_MODEL_ACTIONS:
            raise TaskCompletionActionError("Only an open M5 F2 model action can be cancelled")
        normalized_task = self._task_id(task_id)
        stable = {
            "task_id": normalized_task,
            "action_type": action_type.value,
            "source_action_intent_event_id": source_action_intent_event_id,
            "source_action_key_sha256": source_action_key_sha256,
            "model_action_request_artifact": dict(model_action_request_artifact),
            "researcher_id": researcher_id,
            "cancellation_reason": cancellation_reason,
            "confirmation": dict(confirmation),
        }
        cancellation_id = (
            "task_completion_model_action_cancellation_"
            + hashlib.sha256(
                _canonical(stable, "Cannot canonicalize model-action cancellation identity")
            ).hexdigest()[:16]
        )
        cancellation: dict[str, Any] = {
            "schema_version": "1.0.0",
            "cancellation_id": cancellation_id,
            **stable,
            "cancelled_at_utc": cancelled_at_utc,
            "cancellation_sha256": "",
        }
        cancellation["cancellation_sha256"] = self._content_sha256(cancellation)
        self._validate(cancellation)
        content = _canonical(
            cancellation,
            "Cannot canonicalize model-action cancellation",
        )
        self._reject_sensitive(content)
        directory = self._directory(normalized_task, create=True)
        target = directory / f"{cancellation_id}.json"
        with FileLock(
            directory / ".cancellations.lock",
            error_type=TaskCompletionActionError,
            invalid_lock_message="Model-action cancellation lock is unsafe",
        ):
            for existing_path in directory.glob("*.json"):
                existing = self._load_path(existing_path, task_id=normalized_task)
                if (
                    existing.cancellation.get("source_action_intent_event_id")
                    == source_action_intent_event_id
                ):
                    if existing.cancellation_id != cancellation_id:
                        raise TaskCompletionActionError(
                            "Pending model request already has a different cancellation record"
                        )
                    return existing
            write_private(target, content)
            fsync_directory(directory)
        return self.load(task_id=normalized_task, cancellation_id=cancellation_id)

    def load(
        self,
        *,
        task_id: str,
        cancellation_id: str,
    ) -> TaskCompletionModelActionCancellationBundle:
        normalized_task = self._task_id(task_id)
        if not self._ID_PATTERN.fullmatch(cancellation_id):
            raise TaskCompletionActionError("Model-action cancellation ID is invalid")
        return self._load_path(
            self._directory(normalized_task, create=False) / f"{cancellation_id}.json",
            task_id=normalized_task,
        )

    def _load_path(
        self,
        path: Path,
        *,
        task_id: str,
    ) -> TaskCompletionModelActionCancellationBundle:
        try:
            metadata = path.lstat()
            content = path.read_bytes()
            cancellation = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise TaskCompletionActionError("Cannot load model-action cancellation") from error
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise TaskCompletionActionError("Model-action cancellation file is unsafe")
        if not isinstance(cancellation, dict) or content != _canonical(
            cancellation,
            "Cannot canonicalize model-action cancellation",
        ):
            raise TaskCompletionActionError("Model-action cancellation is not canonical JSON")
        self._validate(cancellation)
        self._reject_sensitive(content)
        cancellation_id = str(cancellation.get("cancellation_id"))
        stable = {
            field: cancellation[field]
            for field in (
                "task_id",
                "action_type",
                "source_action_intent_event_id",
                "source_action_key_sha256",
                "model_action_request_artifact",
                "researcher_id",
                "cancellation_reason",
                "confirmation",
            )
        }
        expected_id = (
            "task_completion_model_action_cancellation_"
            + hashlib.sha256(
                _canonical(stable, "Cannot canonicalize model-action cancellation identity")
            ).hexdigest()[:16]
        )
        if (
            cancellation.get("task_id") != task_id
            or path.stem != cancellation_id
            or cancellation_id != expected_id
            or cancellation.get("cancellation_sha256") != self._content_sha256(cancellation)
        ):
            raise TaskCompletionActionError(
                "Model-action cancellation identity failed verification"
            )
        return TaskCompletionModelActionCancellationBundle(
            task_id=task_id,
            cancellation_id=cancellation_id,
            cancellation=cancellation,
            artifact=artifact_reference(
                artifact_type="task_completion_model_action_cancellation",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def _directory(self, task_id: str, *, create: bool) -> Path:
        directory = (
            self._root / task_id / "coordinator" / "task_completion" / "model_action_cancellations"
        )
        ensure_private_directory_chain(
            self._root,
            directory,
            error_type=TaskCompletionActionError,
            invalid_directory_message="Model-action cancellation directory is unsafe",
            create=create,
        )
        return directory

    def _validate(self, cancellation: Mapping[str, Any]) -> None:
        try:
            schema = json.loads(self._schema_path.read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(dict(cancellation))
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise TaskCompletionActionError(
                "Model-action cancellation failed schema validation"
            ) from error

    @classmethod
    def _task_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not cls._TASK_PATTERN.fullmatch(value):
            raise TaskCompletionActionError("task_id is invalid")
        return value

    @staticmethod
    def _content_sha256(cancellation: Mapping[str, Any]) -> str:
        payload = dict(cancellation)
        payload["cancellation_sha256"] = ""
        return hashlib.sha256(
            _canonical(payload, "Cannot canonicalize model-action cancellation digest")
        ).hexdigest()

    @staticmethod
    def _reject_sensitive(content: bytes) -> None:
        reject_sensitive_json_fields(
            content,
            error_type=TaskCompletionActionError,
            invalid_json_message="Model-action cancellation scan could not parse JSON",
            sensitive_field_message="Model-action cancellation contains credential-like fields",
            nesting_message="Model-action cancellation exceeds the scan nesting limit",
        )


class M5FocusedDeliveryScopeService:
    """Execute the F2 domain mutations without introducing a second workflow."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: Any,
        workflow_registry: Any,
    ) -> None:
        self._adapter = FocusedDeliveryScopeAdapter(
            runs_root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._packets = FocusedDeliveryScopeAuthoringPacketStore(runs_root)

    def prepare_authoring(
        self,
        *,
        task_id: str,
        focused_plan_compilation_id: str,
        replan_context: Mapping[str, Any] | None = None,
    ) -> tuple[FocusedDeliveryScopeAuthoringPacketBundle, dict[str, Any]]:
        try:
            prepared = self._adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=focused_plan_compilation_id,
            )
            prepared = {
                **prepared,
                "task_completion_route": ("REPLAN" if replan_context is not None else "NORMAL"),
                "parent_delivery_scope_contract_id": (
                    replan_context.get("delivery_scope_contract_id")
                    if replan_context is not None
                    else None
                ),
                "parent_delivery_scope_contract_artifact": (
                    replan_context.get("delivery_scope_contract_artifact")
                    if replan_context is not None
                    else None
                ),
                "parent_delivery_scope_approval_id": (
                    replan_context.get("delivery_scope_approval_id")
                    if replan_context is not None
                    else None
                ),
                "parent_delivery_scope_approval_artifact": (
                    replan_context.get("delivery_scope_approval_artifact")
                    if replan_context is not None
                    else None
                ),
                "source_replan_decision_id": (
                    replan_context.get("decision_id") if replan_context is not None else None
                ),
                "source_replan_decision_artifact": (
                    replan_context.get("decision_artifact") if replan_context is not None else None
                ),
            }
            bundle = self._packets.persist(prepared)
            self._packets.verify_prepared_context(bundle=bundle, prepared=prepared)
            return bundle, prepared
        except FocusedDeliveryScopeAdapterError as error:
            raise TaskCompletionActionError(str(error)) from error

    def load_authoring_context(
        self,
        *,
        task_id: str,
        packet_id: str,
    ) -> tuple[FocusedDeliveryScopeAuthoringPacketBundle, dict[str, Any]]:
        bundle = self._packets.load(task_id=task_id, packet_id=packet_id)
        try:
            prepared = self._adapter.prepare(
                task_id=task_id,
                focused_plan_compilation_id=str(bundle.packet["focused_plan_compilation_id"]),
            )
            prepared = {
                **prepared,
                "task_completion_route": bundle.packet["task_completion_route"],
                "parent_delivery_scope_contract_id": bundle.packet[
                    "parent_delivery_scope_contract_id"
                ],
                "parent_delivery_scope_contract_artifact": bundle.packet[
                    "parent_delivery_scope_contract_artifact"
                ],
                "parent_delivery_scope_approval_id": bundle.packet[
                    "parent_delivery_scope_approval_id"
                ],
                "parent_delivery_scope_approval_artifact": bundle.packet[
                    "parent_delivery_scope_approval_artifact"
                ],
                "source_replan_decision_id": bundle.packet["source_replan_decision_id"],
                "source_replan_decision_artifact": bundle.packet["source_replan_decision_artifact"],
            }
        except FocusedDeliveryScopeAdapterError as error:
            raise TaskCompletionActionError(str(error)) from error
        self._packets.verify_prepared_context(bundle=bundle, prepared=prepared)
        return bundle, prepared

    def compile_contract(
        self,
        *,
        task_id: str,
        packet_id: str,
        authoring: Mapping[str, Any],
        created_at_utc: str,
    ) -> dict[str, Any]:
        bundle, _ = self.load_authoring_context(task_id=task_id, packet_id=packet_id)
        try:
            return self._adapter.compile_contract(
                task_id=task_id,
                focused_plan_compilation_id=str(bundle.packet["focused_plan_compilation_id"]),
                authoring=authoring,
                created_at_utc=created_at_utc,
                parent_delivery_scope_contract_id=(
                    str(bundle.packet["parent_delivery_scope_contract_id"])
                    if bundle.packet["parent_delivery_scope_contract_id"] is not None
                    else None
                ),
            )
        except FocusedDeliveryScopeAdapterError as error:
            raise TaskCompletionActionError(str(error)) from error


@dataclass(frozen=True, slots=True)
class TaskCompletionFrontier:
    action: ControlAction
    owner: ActionOwner
    permission: str
    status: str

    def to_dict(self) -> dict[str, str]:
        return {
            "action": self.action.value,
            "owner": self.owner.value,
            "permission": self.permission,
            "status": self.status,
        }


def project_task_completion_frontier(
    delegated: Mapping[str, Any],
) -> TaskCompletionFrontier:
    """Map one verified E2n-E2q state to one closed M5 control action."""

    status = delegated.get("status")
    next_action = delegated.get("next_action")
    if not isinstance(status, str) or not isinstance(next_action, str):
        raise TaskCompletionFrontierError("Completion state omitted status or next_action")
    if next_action == "PREPARE_RESEARCH_TASK_TERMINAL_DECISION" and status == (
        "TERMINAL_DECISION_REQUIRED"
    ):
        coverage = delegated.get("coverage_matrix")
        if isinstance(coverage, Mapping) and coverage.get("status") == "BLOCKED":
            action = ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION
        else:
            action = ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION
    else:
        action = _DELEGATED_ACTION_MAP.get(next_action)
    if action is None:
        raise TaskCompletionFrontierError(
            f"Completion frontier {status}/{next_action} has no closed M5 action"
        )
    return TaskCompletionFrontier(
        action=action,
        owner=_OWNER_BY_ACTION[action],
        permission=M5_TASK_COMPLETION_PERMISSION_BY_ACTION[action],
        status=status,
    )
