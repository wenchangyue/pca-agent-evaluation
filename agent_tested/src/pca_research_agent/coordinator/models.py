"""Typed records for the task control plane."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

_CONTROL_EVENT_BASE_FIELDS = (
    "schema_version",
    "event_id",
    "task_id",
    "control_revision",
    "event_kind",
    "occurred_at_utc",
    "previous_event_id",
    "previous_event_sha256",
    "session_artifact",
    "action_type",
    "action_key_sha256",
    "payload_sha256",
    "provider_config_identity_sha256",
    "child_attempt_label",
    "decision_recorded_at_utc",
    "source_action_intent_event_id",
    "child_result_type",
    "child_result_id",
    "child_artifact",
)
_CONTROL_EVENT_ANALYSIS_FIELDS = (
    "plan_id",
    "work_node_id",
    "attempt_number",
    "execution_release_sha256",
    "prior_outcome_id",
)
_CONTROL_EVENT_HOST_FIELDS = (
    "model_executor_identity_sha256",
    "model_action_request_artifact",
    "model_action_receipt_artifact",
)
_CONTROL_EVENT_EVIDENCE_FIELDS = (
    "evidence_entry_bundle_id",
    "evidence_network_decision_id",
    "evidence_network_attempt_id",
    "evidence_attempt_generation",
    "evidence_execution_release_sha256",
)
_CONTROL_EVENT_RELEVANCE_FIELDS = (
    "relevance_entry_id",
    "relevance_access_decision_id",
    "relevance_access_cancellation_id",
    "relevance_attempt_id",
    "relevance_execution_release_sha256",
    "relevance_proposal_bundle_id",
    "relevance_result_bundle_id",
    "relevance_result_decision_id",
)
_CONTROL_EVENT_EXPLICIT_CLAIM_FIELDS = (
    "explicit_claim_entry_id",
    "explicit_claim_access_decision_id",
    "explicit_claim_access_cancellation_id",
    "explicit_claim_attempt_id",
    "explicit_claim_execution_release_sha256",
    "explicit_claim_inner_workflow_id",
    "explicit_claim_proposal_bundle_id",
    "explicit_claim_result_bundle_id",
    "explicit_claim_result_decision_id",
    "explicit_claim_failure_terminal_id",
)
_CONTROL_EVENT_CLAIM_DIRECTION_FIELDS = (
    "claim_direction_entry_id",
    "claim_direction_access_decision_id",
    "claim_direction_access_cancellation_id",
    "claim_direction_attempt_id",
    "claim_direction_execution_release_sha256",
    "claim_direction_inner_workflow_ids_sha256",
    "claim_direction_proposal_bundle_id",
    "claim_direction_result_bundle_id",
    "claim_direction_result_decision_id",
    "claim_direction_failure_terminal_id",
    "claim_direction_batch_digest",
)
_CONTROL_EVENT_TASK_COMPLETION_FIELDS = (
    "model_executor_identity_sha256",
    "model_action_request_artifact",
    "model_action_receipt_artifact",
    "task_completion_route",
    "focused_plan_compilation_id",
    "delivery_scope_authoring_packet_id",
    "delivery_scope_contract_id",
    "delivery_scope_approval_workflow_id",
    "coverage_epoch_id",
    "coverage_matrix_id",
    "report_writing_packet_id",
    "report_workflow_id",
    "approved_report_result_id",
    "terminal_workflow_id",
    "terminal_decision_id",
    "task_completion_selection_id",
    "task_completion_replan_decision_id",
)
_CONTROL_EVENT_FIELDS_BY_VERSION = {
    "1.0.0": _CONTROL_EVENT_BASE_FIELDS,
    "2.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_ANALYSIS_FIELDS,
    "3.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_ANALYSIS_FIELDS,
    "4.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_HOST_FIELDS,
    "5.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_HOST_FIELDS,
    "6.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_EVIDENCE_FIELDS,
    "7.0.0": (
        _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_HOST_FIELDS + _CONTROL_EVENT_RELEVANCE_FIELDS
    ),
    "8.0.0": (
        _CONTROL_EVENT_BASE_FIELDS
        + _CONTROL_EVENT_HOST_FIELDS
        + _CONTROL_EVENT_EXPLICIT_CLAIM_FIELDS
    ),
    "9.0.0": (
        _CONTROL_EVENT_BASE_FIELDS
        + _CONTROL_EVENT_HOST_FIELDS
        + _CONTROL_EVENT_CLAIM_DIRECTION_FIELDS
    ),
    "10.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_TASK_COMPLETION_FIELDS,
    "11.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_HOST_FIELDS,
    "12.0.0": _CONTROL_EVENT_BASE_FIELDS + _CONTROL_EVENT_HOST_FIELDS,
}


class ControlEventKind(StrEnum):
    SESSION_STARTED = "SESSION_STARTED"
    ACTION_INTENT = "ACTION_INTENT"
    ACTION_BINDING = "ACTION_BINDING"


class ControlAction(StrEnum):
    BIND_TASK_MODEL_ENVELOPE = "BIND_TASK_MODEL_ENVELOPE"
    CONFIRM_TASK_BOUNDARY = "CONFIRM_TASK_BOUNDARY"
    EXECUTE_TASK_MODEL_CALL = "EXECUTE_TASK_MODEL_CALL"
    EXECUTE_TASK_NETWORK_CALL = "EXECUTE_TASK_NETWORK_CALL"
    BIND_TASK_LITERATURE_ADMISSION = "BIND_TASK_LITERATURE_ADMISSION"
    BIND_TASK_LITERATURE_OUTCOME = "BIND_TASK_LITERATURE_OUTCOME"
    CLASSIFY_REQUEST = "CLASSIFY_REQUEST"
    DECOMPOSE = "DECOMPOSE"
    AUTHOR_EVIDENCE_ENTRY = "AUTHOR_EVIDENCE_ENTRY"
    FOCUS_SELECT = "FOCUS_SELECT"
    COMPILE_FOCUSED_PLAN = "COMPILE_FOCUSED_PLAN"
    EXECUTE_NEXT_WORK_NODE = "EXECUTE_NEXT_WORK_NODE"
    FINALIZE_WORK_NODE_REVIEW = "FINALIZE_WORK_NODE_REVIEW"
    RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT = "RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT"
    DECIDE_WORK_NODE_RETRY = "DECIDE_WORK_NODE_RETRY"
    BIND_DEPENDENT_WORK_NODE_INPUTS = "BIND_DEPENDENT_WORK_NODE_INPUTS"
    DECIDE_EVIDENCE_NETWORK_ACCESS = "DECIDE_EVIDENCE_NETWORK_ACCESS"
    EXECUTE_EVIDENCE_SEARCH_CITATION = "EXECUTE_EVIDENCE_SEARCH_CITATION"
    PREPARE_RELEVANCE_ENTRY = "PREPARE_RELEVANCE_ENTRY"
    DECIDE_RELEVANCE_MODEL_ACCESS = "DECIDE_RELEVANCE_MODEL_ACCESS"
    CANCEL_RELEVANCE_MODEL_ACCESS = "CANCEL_RELEVANCE_MODEL_ACCESS"
    EXECUTE_RELEVANCE_PROPOSAL = "EXECUTE_RELEVANCE_PROPOSAL"
    EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW = "EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW"
    DECIDE_RELEVANCE_RESULT = "DECIDE_RELEVANCE_RESULT"
    PREPARE_EXPLICIT_CLAIM_ENTRY = "PREPARE_EXPLICIT_CLAIM_ENTRY"
    DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS = "DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS"
    CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS = "CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS"
    EXECUTE_EXPLICIT_CLAIM_PROPOSAL = "EXECUTE_EXPLICIT_CLAIM_PROPOSAL"
    EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW = "EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW"
    DECIDE_EXPLICIT_CLAIM_RESULT = "DECIDE_EXPLICIT_CLAIM_RESULT"
    PREPARE_CLAIM_DIRECTION_ENTRY = "PREPARE_CLAIM_DIRECTION_ENTRY"
    DECIDE_CLAIM_DIRECTION_MODEL_ACCESS = "DECIDE_CLAIM_DIRECTION_MODEL_ACCESS"
    CANCEL_CLAIM_DIRECTION_MODEL_ACCESS = "CANCEL_CLAIM_DIRECTION_MODEL_ACCESS"
    EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL = "EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL"
    EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW = "EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW"
    DECIDE_CLAIM_DIRECTION_RESULT = "DECIDE_CLAIM_DIRECTION_RESULT"
    PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING = "PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING"
    SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL = "SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL"
    SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL = "SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL"
    PREPARE_DELIVERY_SCOPE_REVIEW = "PREPARE_DELIVERY_SCOPE_REVIEW"
    FINALIZE_DELIVERY_SCOPE_REVIEW = "FINALIZE_DELIVERY_SCOPE_REVIEW"
    DECIDE_DELIVERY_SCOPE_RESULT = "DECIDE_DELIVERY_SCOPE_RESULT"
    CAPTURE_EXECUTION_COVERAGE_EPOCH = "CAPTURE_EXECUTION_COVERAGE_EPOCH"
    SELECT_COVERAGE_EPOCH = "SELECT_COVERAGE_EPOCH"
    ADJUDICATE_EXECUTION_COVERAGE = "ADJUDICATE_EXECUTION_COVERAGE"
    DECIDE_REPLAN_OR_RESOLVE_EXECUTION = "DECIDE_REPLAN_OR_RESOLVE_EXECUTION"
    CAPTURE_REPORT_WRITING_INPUTS = "CAPTURE_REPORT_WRITING_INPUTS"
    SUBMIT_REPORT_PROPOSAL = "SUBMIT_REPORT_PROPOSAL"
    FINALIZE_REPORT_REVIEW = "FINALIZE_REPORT_REVIEW"
    DECIDE_REPORT_RESULT = "DECIDE_REPORT_RESULT"
    SELECT_APPROVED_REPORT = "SELECT_APPROVED_REPORT"
    PREPARE_RESEARCH_TASK_TERMINAL_DECISION = "PREPARE_RESEARCH_TASK_TERMINAL_DECISION"
    PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION = (
        "PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION"
    )
    DECIDE_RESEARCH_TASK_TERMINAL = "DECIDE_RESEARCH_TASK_TERMINAL"


class CoordinatorPhase(StrEnum):
    SESSION_DISPATCH = "SESSION_DISPATCH"
    DECOMPOSITION = "DECOMPOSITION"
    FOCUS_SELECTION = "FOCUS_SELECTION"
    EVIDENCE_ENTRY = "EVIDENCE_ENTRY"
    RESEARCHER_DECISION = "RESEARCHER_DECISION"
    EXECUTION = "EXECUTION"
    TASK_COMPLETION = "TASK_COMPLETION"


class ActionOwner(StrEnum):
    RUNTIME = "RUNTIME"
    MODEL = "MODEL"
    RESEARCHER = "RESEARCHER"
    EXTERNAL_SYSTEM = "EXTERNAL_SYSTEM"
    NONE = "NONE"


@dataclass(frozen=True, slots=True)
class ResearchTaskSession:
    schema_version: str
    coordinator_contract_version: str
    control_session_id: str
    task_id: str
    normalized_request: str
    request_sha256: str
    input_mode: str
    conversation_context: str
    created_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ResearchTaskSession:
        return cls(
            schema_version=str(payload["schema_version"]),
            coordinator_contract_version=str(payload["coordinator_contract_version"]),
            control_session_id=str(payload["control_session_id"]),
            task_id=str(payload["task_id"]),
            normalized_request=str(payload["normalized_request"]),
            request_sha256=str(payload["request_sha256"]),
            input_mode=str(payload["input_mode"]),
            conversation_context=str(payload["conversation_context"]),
            created_at_utc=str(payload["created_at_utc"]),
        )


@dataclass(frozen=True, slots=True)
class ControlEvent:
    schema_version: str
    event_id: str
    task_id: str
    control_revision: int
    event_kind: ControlEventKind
    occurred_at_utc: str
    previous_event_id: str | None
    previous_event_sha256: str | None
    session_artifact: dict[str, Any] | None
    action_type: ControlAction | None
    action_key_sha256: str | None
    payload_sha256: str | None
    provider_config_identity_sha256: str | None
    child_attempt_label: str | None
    decision_recorded_at_utc: str | None
    source_action_intent_event_id: str | None
    child_result_type: str | None
    child_result_id: str | None
    child_artifact: dict[str, Any] | None
    plan_id: str | None = None
    work_node_id: str | None = None
    attempt_number: int | None = None
    execution_release_sha256: str | None = None
    prior_outcome_id: str | None = None
    model_executor_identity_sha256: str | None = None
    model_action_request_artifact: dict[str, Any] | None = None
    model_action_receipt_artifact: dict[str, Any] | None = None
    evidence_entry_bundle_id: str | None = None
    evidence_network_decision_id: str | None = None
    evidence_network_attempt_id: str | None = None
    evidence_attempt_generation: int | None = None
    evidence_execution_release_sha256: str | None = None
    relevance_entry_id: str | None = None
    relevance_access_decision_id: str | None = None
    relevance_access_cancellation_id: str | None = None
    relevance_attempt_id: str | None = None
    relevance_execution_release_sha256: str | None = None
    relevance_proposal_bundle_id: str | None = None
    relevance_result_bundle_id: str | None = None
    relevance_result_decision_id: str | None = None
    explicit_claim_entry_id: str | None = None
    explicit_claim_access_decision_id: str | None = None
    explicit_claim_access_cancellation_id: str | None = None
    explicit_claim_attempt_id: str | None = None
    explicit_claim_execution_release_sha256: str | None = None
    explicit_claim_inner_workflow_id: str | None = None
    explicit_claim_proposal_bundle_id: str | None = None
    explicit_claim_result_bundle_id: str | None = None
    explicit_claim_result_decision_id: str | None = None
    explicit_claim_failure_terminal_id: str | None = None
    claim_direction_entry_id: str | None = None
    claim_direction_access_decision_id: str | None = None
    claim_direction_access_cancellation_id: str | None = None
    claim_direction_attempt_id: str | None = None
    claim_direction_execution_release_sha256: str | None = None
    claim_direction_inner_workflow_ids_sha256: str | None = None
    claim_direction_proposal_bundle_id: str | None = None
    claim_direction_result_bundle_id: str | None = None
    claim_direction_result_decision_id: str | None = None
    claim_direction_failure_terminal_id: str | None = None
    claim_direction_batch_digest: str | None = None
    task_completion_route: str | None = None
    focused_plan_compilation_id: str | None = None
    delivery_scope_authoring_packet_id: str | None = None
    delivery_scope_contract_id: str | None = None
    delivery_scope_approval_workflow_id: str | None = None
    coverage_epoch_id: str | None = None
    coverage_matrix_id: str | None = None
    report_writing_packet_id: str | None = None
    report_workflow_id: str | None = None
    approved_report_result_id: str | None = None
    terminal_workflow_id: str | None = None
    terminal_decision_id: str | None = None
    task_completion_selection_id: str | None = None
    task_completion_replan_decision_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["event_kind"] = self.event_kind.value
        payload["action_type"] = self.action_type.value if self.action_type is not None else None
        fields = _CONTROL_EVENT_FIELDS_BY_VERSION.get(self.schema_version)
        if fields is None:
            raise ValueError("Unsupported ControlEvent schema version")
        return {field_name: payload[field_name] for field_name in fields}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ControlEvent:
        action_type = payload.get("action_type")
        return cls(
            schema_version=str(payload["schema_version"]),
            event_id=str(payload["event_id"]),
            task_id=str(payload["task_id"]),
            control_revision=int(payload["control_revision"]),
            event_kind=ControlEventKind(str(payload["event_kind"])),
            occurred_at_utc=str(payload["occurred_at_utc"]),
            previous_event_id=_optional_string(payload.get("previous_event_id")),
            previous_event_sha256=_optional_string(payload.get("previous_event_sha256")),
            session_artifact=_optional_object(payload.get("session_artifact")),
            action_type=(ControlAction(str(action_type)) if action_type is not None else None),
            action_key_sha256=_optional_string(payload.get("action_key_sha256")),
            payload_sha256=_optional_string(payload.get("payload_sha256")),
            provider_config_identity_sha256=_optional_string(
                payload.get("provider_config_identity_sha256")
            ),
            child_attempt_label=_optional_string(payload.get("child_attempt_label")),
            decision_recorded_at_utc=_optional_string(payload.get("decision_recorded_at_utc")),
            source_action_intent_event_id=_optional_string(
                payload.get("source_action_intent_event_id")
            ),
            child_result_type=_optional_string(payload.get("child_result_type")),
            child_result_id=_optional_string(payload.get("child_result_id")),
            child_artifact=_optional_object(payload.get("child_artifact")),
            plan_id=_optional_string(payload.get("plan_id")),
            work_node_id=_optional_string(payload.get("work_node_id")),
            attempt_number=_optional_integer(payload.get("attempt_number")),
            execution_release_sha256=_optional_string(payload.get("execution_release_sha256")),
            prior_outcome_id=_optional_string(payload.get("prior_outcome_id")),
            model_executor_identity_sha256=_optional_string(
                payload.get("model_executor_identity_sha256")
            ),
            model_action_request_artifact=_optional_object(
                payload.get("model_action_request_artifact")
            ),
            model_action_receipt_artifact=_optional_object(
                payload.get("model_action_receipt_artifact")
            ),
            evidence_entry_bundle_id=_optional_string(payload.get("evidence_entry_bundle_id")),
            evidence_network_decision_id=_optional_string(
                payload.get("evidence_network_decision_id")
            ),
            evidence_network_attempt_id=_optional_string(
                payload.get("evidence_network_attempt_id")
            ),
            evidence_attempt_generation=_optional_integer(
                payload.get("evidence_attempt_generation")
            ),
            evidence_execution_release_sha256=_optional_string(
                payload.get("evidence_execution_release_sha256")
            ),
            relevance_entry_id=_optional_string(payload.get("relevance_entry_id")),
            relevance_access_decision_id=_optional_string(
                payload.get("relevance_access_decision_id")
            ),
            relevance_access_cancellation_id=_optional_string(
                payload.get("relevance_access_cancellation_id")
            ),
            relevance_attempt_id=_optional_string(payload.get("relevance_attempt_id")),
            relevance_execution_release_sha256=_optional_string(
                payload.get("relevance_execution_release_sha256")
            ),
            relevance_proposal_bundle_id=_optional_string(
                payload.get("relevance_proposal_bundle_id")
            ),
            relevance_result_bundle_id=_optional_string(payload.get("relevance_result_bundle_id")),
            relevance_result_decision_id=_optional_string(
                payload.get("relevance_result_decision_id")
            ),
            explicit_claim_entry_id=_optional_string(payload.get("explicit_claim_entry_id")),
            explicit_claim_access_decision_id=_optional_string(
                payload.get("explicit_claim_access_decision_id")
            ),
            explicit_claim_access_cancellation_id=_optional_string(
                payload.get("explicit_claim_access_cancellation_id")
            ),
            explicit_claim_attempt_id=_optional_string(payload.get("explicit_claim_attempt_id")),
            explicit_claim_execution_release_sha256=_optional_string(
                payload.get("explicit_claim_execution_release_sha256")
            ),
            explicit_claim_inner_workflow_id=_optional_string(
                payload.get("explicit_claim_inner_workflow_id")
            ),
            explicit_claim_proposal_bundle_id=_optional_string(
                payload.get("explicit_claim_proposal_bundle_id")
            ),
            explicit_claim_result_bundle_id=_optional_string(
                payload.get("explicit_claim_result_bundle_id")
            ),
            explicit_claim_result_decision_id=_optional_string(
                payload.get("explicit_claim_result_decision_id")
            ),
            explicit_claim_failure_terminal_id=_optional_string(
                payload.get("explicit_claim_failure_terminal_id")
            ),
            claim_direction_entry_id=_optional_string(payload.get("claim_direction_entry_id")),
            claim_direction_access_decision_id=_optional_string(
                payload.get("claim_direction_access_decision_id")
            ),
            claim_direction_access_cancellation_id=_optional_string(
                payload.get("claim_direction_access_cancellation_id")
            ),
            claim_direction_attempt_id=_optional_string(payload.get("claim_direction_attempt_id")),
            claim_direction_execution_release_sha256=_optional_string(
                payload.get("claim_direction_execution_release_sha256")
            ),
            claim_direction_inner_workflow_ids_sha256=_optional_string(
                payload.get("claim_direction_inner_workflow_ids_sha256")
            ),
            claim_direction_proposal_bundle_id=_optional_string(
                payload.get("claim_direction_proposal_bundle_id")
            ),
            claim_direction_result_bundle_id=_optional_string(
                payload.get("claim_direction_result_bundle_id")
            ),
            claim_direction_result_decision_id=_optional_string(
                payload.get("claim_direction_result_decision_id")
            ),
            claim_direction_failure_terminal_id=_optional_string(
                payload.get("claim_direction_failure_terminal_id")
            ),
            claim_direction_batch_digest=_optional_string(
                payload.get("claim_direction_batch_digest")
            ),
            task_completion_route=_optional_string(payload.get("task_completion_route")),
            focused_plan_compilation_id=_optional_string(
                payload.get("focused_plan_compilation_id")
            ),
            delivery_scope_authoring_packet_id=_optional_string(
                payload.get("delivery_scope_authoring_packet_id")
            ),
            delivery_scope_contract_id=_optional_string(payload.get("delivery_scope_contract_id")),
            delivery_scope_approval_workflow_id=_optional_string(
                payload.get("delivery_scope_approval_workflow_id")
            ),
            coverage_epoch_id=_optional_string(payload.get("coverage_epoch_id")),
            coverage_matrix_id=_optional_string(payload.get("coverage_matrix_id")),
            report_writing_packet_id=_optional_string(payload.get("report_writing_packet_id")),
            report_workflow_id=_optional_string(payload.get("report_workflow_id")),
            approved_report_result_id=_optional_string(payload.get("approved_report_result_id")),
            terminal_workflow_id=_optional_string(payload.get("terminal_workflow_id")),
            terminal_decision_id=_optional_string(payload.get("terminal_decision_id")),
            task_completion_selection_id=_optional_string(
                payload.get("task_completion_selection_id")
            ),
            task_completion_replan_decision_id=_optional_string(
                payload.get("task_completion_replan_decision_id")
            ),
        )


@dataclass(frozen=True, slots=True)
class ControlState:
    session: ResearchTaskSession
    events: tuple[ControlEvent, ...]
    control_revision: int
    pending_action_intent: ControlEvent | None
    latest_binding: ControlEvent | None


def _optional_string(value: object) -> str | None:
    return str(value) if value is not None else None


def _optional_object(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError("Control event object field must be an object")
    return dict(value)


def _optional_integer(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("Control event integer field must be an integer")
    return value
