"""Durable append-only control records for one research task."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import (
    ControlAction,
    ControlEvent,
    ControlEventKind,
    ControlState,
    ResearchTaskSession,
)
from pca_research_agent.coordinator.task_completion_actions import (
    CLAIM_GATED_COORDINATOR_CONTRACT_VERSION,
    HISTORICAL_COORDINATOR_CONTRACT_VERSION,
    M5_COORDINATOR_CONTRACT_VERSIONS,
    M5_EVIDENCE_COMPLETION_CONTRACT_VERSION,
    M5_F2_ACTIONS,
    M5_F2_MODEL_ACTIONS,
    M5_F3_ACTIONS,
    M5_F4_ACTIONS,
    M5_F4_MODEL_ACTIONS,
    M5_F4_SEQUENCE,
    M5_F5_ACTIONS,
    M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS,
    M5_TASK_COMPLETION_ACTIONS,
    SUPPORTED_COORDINATOR_CONTRACT_VERSIONS,
    m5_f2_sequence,
)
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
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_EVENT_ID_PATTERN = re.compile(r"^control_event_[0-9a-f]{16}$")
_CONTROL_FILES = frozenset({".control.lock", "events.jsonl", "session.json"})
_ACTION_ORDER = (
    ControlAction.DECOMPOSE,
    ControlAction.FOCUS_SELECT,
    ControlAction.COMPILE_FOCUSED_PLAN,
)
_M4B_ACTIONS = frozenset(
    {
        ControlAction.EXECUTE_NEXT_WORK_NODE,
        ControlAction.FINALIZE_WORK_NODE_REVIEW,
        ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
        ControlAction.DECIDE_WORK_NODE_RETRY,
    }
)
_M4C_ACTIONS = frozenset({ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS})
_HOST_BOOTSTRAP_ACTIONS = frozenset({ControlAction.DECOMPOSE, ControlAction.FOCUS_SELECT})
_HOST_SCHEMA_VERSIONS = frozenset({"4.0.0", "5.0.0"})
_GENERIC_RESUME_EXCLUSION_SCHEMA_VERSIONS = frozenset(
    {"4.0.0", "5.0.0", "6.0.0", "7.0.0", "8.0.0", "9.0.0", "10.0.0", "11.0.0"}
)
_EVIDENCE_ENTRY_ACTIONS = frozenset({ControlAction.AUTHOR_EVIDENCE_ENTRY})
_EVIDENCE_NETWORK_ACTIONS = frozenset(
    {
        ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
        ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
    }
)
_RELEVANCE_ACTIONS = frozenset(
    {
        ControlAction.PREPARE_RELEVANCE_ENTRY,
        ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS,
        ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
        ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
        ControlAction.DECIDE_RELEVANCE_RESULT,
    }
)
_RELEVANCE_HOST_ACTIONS = frozenset(
    {
        ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
    }
)
_EXPLICIT_CLAIM_ACTIONS = frozenset(
    {
        ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
        ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS,
        ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS,
        ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
        ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT,
    }
)
_EXPLICIT_CLAIM_HOST_ACTIONS = frozenset(
    {
        ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
    }
)
_CLAIM_DIRECTION_ACTIONS = frozenset(
    {
        ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY,
        ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS,
        ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS,
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
        ControlAction.DECIDE_CLAIM_DIRECTION_RESULT,
    }
)
_CLAIM_DIRECTION_HOST_ACTIONS = frozenset(
    {
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
    }
)
_M5_F2_RUNTIME_ACTIONS = M5_F2_ACTIONS - M5_F2_MODEL_ACTIONS
_M5_MODEL_ACTIONS = M5_F2_MODEL_ACTIONS | M5_F4_MODEL_ACTIONS
_M5_RUNTIME_ACTIONS = (
    _M5_F2_RUNTIME_ACTIONS | M5_F3_ACTIONS | (M5_F4_ACTIONS - M5_F4_MODEL_ACTIONS) | M5_F5_ACTIONS
)
_M5_OPEN_ACTIONS = M5_F2_ACTIONS | M5_F3_ACTIONS | M5_F4_ACTIONS | M5_F5_ACTIONS
_M5_SEMANTIC_DISPATCH_ACTIONS = frozenset({ControlAction.CLASSIFY_REQUEST})
_PROVIDER_EXECUTION_MODE = "PROVIDER"
_HOST_EXECUTION_MODE = "CODEX_HOST_HANDOFF"
_EVIDENCE_NETWORK_EXECUTION_MODE = "EVIDENCE_NETWORK"
_RELEVANCE_EXECUTION_MODE = "RELEVANCE_RUNTIME"
_EXPLICIT_CLAIM_EXECUTION_MODE = "EXPLICIT_CLAIM_RUNTIME"
_CLAIM_DIRECTION_EXECUTION_MODE = "CLAIM_DIRECTION_RUNTIME"
_TASK_COMPLETION_EXECUTION_MODE = "TASK_COMPLETION_RUNTIME"
_INPUT_MODES = frozenset({"TEXT", "VOICE"})
_CONVERSATION_CONTEXTS = frozenset({"RESEARCH_SESSION", "PRODUCT_DEVELOPMENT"})
_SESSION_KEYS = frozenset(
    {
        "schema_version",
        "coordinator_contract_version",
        "control_session_id",
        "task_id",
        "normalized_request",
        "request_sha256",
        "input_mode",
        "conversation_context",
        "created_at_utc",
    }
)


class ResearchTaskControlStoreError(RuntimeError):
    """Raised when a task control record cannot be trusted or persisted."""


class ResearchTaskControlTransaction:
    """One exclusive transaction held across intent, child work, and binding."""

    def __init__(self, store: ResearchTaskControlStore, task_id: str) -> None:
        self._store = store
        self._task_id = task_id

    def state(self) -> ControlState:
        """Reload the exact control state while the exclusive lock is held."""

        return self._store._load_state_unlocked(self._task_id)

    def append_action_intent(
        self,
        *,
        action_type: ControlAction,
        payload_sha256: str,
        provider_config_identity_sha256: str | None = None,
        decision_recorded_at_utc: str | None = None,
        expected_action: ControlAction | None = None,
        plan_id: str | None = None,
        work_node_id: str | None = None,
        attempt_number: int | None = None,
        execution_release_sha256: str | None = None,
        prior_outcome_id: str | None = None,
        execution_mode: str = _PROVIDER_EXECUTION_MODE,
        model_executor_identity_sha256: str | None = None,
        model_action_request_artifact: Mapping[str, Any] | None = None,
        evidence_entry_bundle_id: str | None = None,
        evidence_network_decision_id: str | None = None,
        evidence_network_attempt_id: str | None = None,
        evidence_attempt_generation: int | None = None,
        evidence_execution_release_sha256: str | None = None,
        relevance_entry_id: str | None = None,
        relevance_access_decision_id: str | None = None,
        relevance_access_cancellation_id: str | None = None,
        relevance_attempt_id: str | None = None,
        relevance_execution_release_sha256: str | None = None,
        relevance_proposal_bundle_id: str | None = None,
        relevance_result_bundle_id: str | None = None,
        relevance_result_decision_id: str | None = None,
        explicit_claim_entry_id: str | None = None,
        explicit_claim_access_decision_id: str | None = None,
        explicit_claim_access_cancellation_id: str | None = None,
        explicit_claim_attempt_id: str | None = None,
        explicit_claim_execution_release_sha256: str | None = None,
        explicit_claim_inner_workflow_id: str | None = None,
        explicit_claim_proposal_bundle_id: str | None = None,
        explicit_claim_result_bundle_id: str | None = None,
        explicit_claim_result_decision_id: str | None = None,
        explicit_claim_failure_terminal_id: str | None = None,
        claim_direction_entry_id: str | None = None,
        claim_direction_access_decision_id: str | None = None,
        claim_direction_access_cancellation_id: str | None = None,
        claim_direction_attempt_id: str | None = None,
        claim_direction_execution_release_sha256: str | None = None,
        claim_direction_inner_workflow_ids_sha256: str | None = None,
        claim_direction_proposal_bundle_id: str | None = None,
        claim_direction_result_bundle_id: str | None = None,
        claim_direction_result_decision_id: str | None = None,
        claim_direction_failure_terminal_id: str | None = None,
        claim_direction_batch_digest: str | None = None,
        task_completion_route: str | None = None,
        focused_plan_compilation_id: str | None = None,
        delivery_scope_authoring_packet_id: str | None = None,
        delivery_scope_contract_id: str | None = None,
        delivery_scope_approval_workflow_id: str | None = None,
        coverage_epoch_id: str | None = None,
        coverage_matrix_id: str | None = None,
        report_writing_packet_id: str | None = None,
        report_workflow_id: str | None = None,
        approved_report_result_id: str | None = None,
        terminal_workflow_id: str | None = None,
        terminal_decision_id: str | None = None,
        task_completion_selection_id: str | None = None,
        task_completion_replan_decision_id: str | None = None,
    ) -> ControlEvent:
        """Durably record an action before any child side effect."""

        state = self.state()
        if action_type in M5_TASK_COMPLETION_ACTIONS:
            if state.session.coordinator_contract_version not in M5_COORDINATOR_CONTRACT_VERSIONS:
                raise ResearchTaskControlStoreError(
                    "M5 task-completion action cannot mutate a historical coordinator session"
                )
            if action_type not in _M5_OPEN_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "M5 task-completion mutation is unavailable before its workflow gate"
                )
        if execution_mode not in {
            _PROVIDER_EXECUTION_MODE,
            _HOST_EXECUTION_MODE,
            _EVIDENCE_NETWORK_EXECUTION_MODE,
            _RELEVANCE_EXECUTION_MODE,
            _EXPLICIT_CLAIM_EXECUTION_MODE,
            _CLAIM_DIRECTION_EXECUTION_MODE,
            _TASK_COMPLETION_EXECUTION_MODE,
        }:
            raise ResearchTaskControlStoreError("Control action execution_mode is unsupported")
        if action_type in _EVIDENCE_ENTRY_ACTIONS | _M5_SEMANTIC_DISPATCH_ACTIONS and (
            execution_mode != _HOST_EXECUTION_MODE
        ):
            raise ResearchTaskControlStoreError("This model action requires CODEX_HOST_HANDOFF")
        if (action_type in _EVIDENCE_NETWORK_ACTIONS) is not (
            execution_mode == _EVIDENCE_NETWORK_EXECUTION_MODE
        ):
            raise ResearchTaskControlStoreError(
                "Evidence network actions require EVIDENCE_NETWORK execution mode"
            )
        if (action_type in _RELEVANCE_ACTIONS) is not (execution_mode == _RELEVANCE_EXECUTION_MODE):
            raise ResearchTaskControlStoreError(
                "Relevance actions require RELEVANCE_RUNTIME execution mode"
            )
        if (action_type in _EXPLICIT_CLAIM_ACTIONS) is not (
            execution_mode == _EXPLICIT_CLAIM_EXECUTION_MODE
        ):
            raise ResearchTaskControlStoreError(
                "Explicit Claim actions require EXPLICIT_CLAIM_RUNTIME execution mode"
            )
        if (action_type in _CLAIM_DIRECTION_ACTIONS) is not (
            execution_mode == _CLAIM_DIRECTION_EXECUTION_MODE
        ):
            raise ResearchTaskControlStoreError(
                "Claim Direction actions require CLAIM_DIRECTION_RUNTIME execution mode"
            )
        if action_type in _M5_MODEL_ACTIONS:
            if execution_mode != _HOST_EXECUTION_MODE:
                raise ResearchTaskControlStoreError("M5 model actions require CODEX_HOST_HANDOFF")
        elif action_type in _M5_RUNTIME_ACTIONS:
            if execution_mode != _TASK_COMPLETION_EXECUTION_MODE:
                raise ResearchTaskControlStoreError(
                    "M5 non-model actions require TASK_COMPLETION_RUNTIME"
                )
        elif execution_mode == _TASK_COMPLETION_EXECUTION_MODE:
            raise ResearchTaskControlStoreError(
                "TASK_COMPLETION_RUNTIME permits only open M5 actions"
            )
        requested_schema_version = (
            "11.0.0"
            if action_type in _M5_SEMANTIC_DISPATCH_ACTIONS
            else "10.0.0"
            if action_type in _M5_OPEN_ACTIONS
            else "9.0.0"
            if execution_mode == _CLAIM_DIRECTION_EXECUTION_MODE
            else "8.0.0"
            if execution_mode == _EXPLICIT_CLAIM_EXECUTION_MODE
            else "7.0.0"
            if execution_mode == _RELEVANCE_EXECUTION_MODE
            else "6.0.0"
            if execution_mode == _EVIDENCE_NETWORK_EXECUTION_MODE
            else ("5.0.0" if action_type is ControlAction.AUTHOR_EVIDENCE_ENTRY else "4.0.0")
            if execution_mode == _HOST_EXECUTION_MODE
            else None
        )
        request_artifact = (
            dict(model_action_request_artifact)
            if model_action_request_artifact is not None
            else None
        )
        if state.pending_action_intent is not None:
            return self._store._match_pending_intent(
                state.pending_action_intent,
                action_type=action_type,
                payload_sha256=payload_sha256,
                provider_config_identity_sha256=provider_config_identity_sha256,
                decision_recorded_at_utc=decision_recorded_at_utc,
                plan_id=plan_id,
                work_node_id=work_node_id,
                attempt_number=attempt_number,
                execution_release_sha256=execution_release_sha256,
                prior_outcome_id=prior_outcome_id,
                schema_version=requested_schema_version,
                model_executor_identity_sha256=(model_executor_identity_sha256),
                model_action_request_artifact=request_artifact,
                evidence_entry_bundle_id=evidence_entry_bundle_id,
                evidence_network_decision_id=evidence_network_decision_id,
                evidence_network_attempt_id=evidence_network_attempt_id,
                evidence_attempt_generation=evidence_attempt_generation,
                evidence_execution_release_sha256=(evidence_execution_release_sha256),
                relevance_entry_id=relevance_entry_id,
                relevance_access_decision_id=relevance_access_decision_id,
                relevance_access_cancellation_id=(relevance_access_cancellation_id),
                relevance_attempt_id=relevance_attempt_id,
                relevance_execution_release_sha256=(relevance_execution_release_sha256),
                relevance_proposal_bundle_id=relevance_proposal_bundle_id,
                relevance_result_bundle_id=relevance_result_bundle_id,
                relevance_result_decision_id=relevance_result_decision_id,
                explicit_claim_entry_id=explicit_claim_entry_id,
                explicit_claim_access_decision_id=(explicit_claim_access_decision_id),
                explicit_claim_access_cancellation_id=(explicit_claim_access_cancellation_id),
                explicit_claim_attempt_id=explicit_claim_attempt_id,
                explicit_claim_execution_release_sha256=(explicit_claim_execution_release_sha256),
                explicit_claim_inner_workflow_id=(explicit_claim_inner_workflow_id),
                explicit_claim_proposal_bundle_id=(explicit_claim_proposal_bundle_id),
                explicit_claim_result_bundle_id=(explicit_claim_result_bundle_id),
                explicit_claim_result_decision_id=(explicit_claim_result_decision_id),
                explicit_claim_failure_terminal_id=(explicit_claim_failure_terminal_id),
                claim_direction_entry_id=claim_direction_entry_id,
                claim_direction_access_decision_id=(claim_direction_access_decision_id),
                claim_direction_access_cancellation_id=(claim_direction_access_cancellation_id),
                claim_direction_attempt_id=claim_direction_attempt_id,
                claim_direction_execution_release_sha256=(claim_direction_execution_release_sha256),
                claim_direction_inner_workflow_ids_sha256=(
                    claim_direction_inner_workflow_ids_sha256
                ),
                claim_direction_proposal_bundle_id=(claim_direction_proposal_bundle_id),
                claim_direction_result_bundle_id=(claim_direction_result_bundle_id),
                claim_direction_result_decision_id=(claim_direction_result_decision_id),
                claim_direction_failure_terminal_id=(claim_direction_failure_terminal_id),
                claim_direction_batch_digest=claim_direction_batch_digest,
                task_completion_route=task_completion_route,
                focused_plan_compilation_id=focused_plan_compilation_id,
                delivery_scope_authoring_packet_id=(delivery_scope_authoring_packet_id),
                delivery_scope_contract_id=delivery_scope_contract_id,
                delivery_scope_approval_workflow_id=(delivery_scope_approval_workflow_id),
                coverage_epoch_id=coverage_epoch_id,
                coverage_matrix_id=coverage_matrix_id,
                report_writing_packet_id=report_writing_packet_id,
                report_workflow_id=report_workflow_id,
                approved_report_result_id=approved_report_result_id,
                terminal_workflow_id=terminal_workflow_id,
                terminal_decision_id=terminal_decision_id,
                task_completion_selection_id=task_completion_selection_id,
                task_completion_replan_decision_id=(task_completion_replan_decision_id),
            )
        route_state = self._store._route_state(state)
        evidence_expected = {
            "EVIDENCE_ENTRY_BRANCH_BOUND_DECISION_REQUIRED": (
                ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS
            ),
            "EVIDENCE_NETWORK_APPROVED": (ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION),
        }.get(route_state)
        relevance_expected: dict[str, frozenset[ControlAction]] = {
            "M4H_PROSPECTIVE_TERMINAL": frozenset({ControlAction.PREPARE_RELEVANCE_ENTRY}),
            "RELEVANCE_MODEL_ACCESS_DECISION_REQUIRED": frozenset(
                {ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS}
            ),
            "RELEVANCE_SCREENING_APPROVED": frozenset(
                {
                    ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
                    ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                }
            ),
            "RELEVANCE_PROPOSAL_BOUND": frozenset(
                {ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW}
            ),
            "RELEVANCE_RESULT_DECISION_REQUIRED": frozenset(
                {ControlAction.DECIDE_RELEVANCE_RESULT}
            ),
        }
        expected_relevance_actions = relevance_expected.get(route_state)
        explicit_claim_expected: dict[str, frozenset[ControlAction]] = {
            "RELEVANCE_RESULT_ACCEPTED": frozenset({ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY}),
            "EXPLICIT_CLAIM_MODEL_ACCESS_DECISION_REQUIRED": frozenset(
                {ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS}
            ),
            "EXPLICIT_CLAIM_ACCESS_APPROVED": frozenset(
                {
                    ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS,
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                }
            ),
            "EXPLICIT_CLAIM_PROPOSAL_BOUND": frozenset(
                {ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW}
            ),
            "EXPLICIT_CLAIM_RESULT_DECISION_REQUIRED": frozenset(
                {ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT}
            ),
        }
        expected_explicit_claim_actions = explicit_claim_expected.get(route_state)
        claim_direction_expected: dict[str, frozenset[ControlAction]] = {
            "EXPLICIT_CLAIM_RESULT_ACCEPTED": frozenset(
                {ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY}
            ),
            "CLAIM_DIRECTION_MODEL_ACCESS_DECISION_REQUIRED": frozenset(
                {ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS}
            ),
            "CLAIM_DIRECTION_ACCESS_APPROVED": frozenset(
                {
                    ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS,
                    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                }
            ),
            "CLAIM_DIRECTION_PROPOSAL_BOUND": frozenset(
                {ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW}
            ),
            "CLAIM_DIRECTION_RESULT_DECISION_REQUIRED": frozenset(
                {ControlAction.DECIDE_CLAIM_DIRECTION_RESULT}
            ),
        }
        expected_claim_direction_actions = claim_direction_expected.get(route_state)
        m5_dispatch_action = action_type in _M5_SEMANTIC_DISPATCH_ACTIONS
        m5_action = action_type in _M5_OPEN_ACTIONS
        if m5_dispatch_action:
            if (
                state.session.coordinator_contract_version
                not in M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS
            ):
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch action requires coordinator contract m5-0.2.0"
                )
            if expected_action is not ControlAction.CLASSIFY_REQUEST:
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch action must match the verified frontier"
                )
            schema_version = "11.0.0"
        elif m5_action:
            if (action_type is ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL
                    and state.session.coordinator_contract_version
                    != M5_EVIDENCE_COMPLETION_CONTRACT_VERSION):
                raise ResearchTaskControlStoreError("Evidence proposal requires m5-0.4.0")
            if state.session.coordinator_contract_version not in M5_COORDINATOR_CONTRACT_VERSIONS:
                raise ResearchTaskControlStoreError(
                    "M5 action requires a supported M5 coordinator contract"
                )
            if expected_action is None or expected_action is not action_type:
                raise ResearchTaskControlStoreError(
                    "M5 action must match the fully verified current frontier"
                )
            schema_version = "10.0.0"
        if (
            not m5_dispatch_action
            and not m5_action
            and route_state
            in {
                "EVIDENCE_NETWORK_REJECTED",
                "EVIDENCE_NETWORK_TERMINAL_BOUND",
                "RELEVANCE_MODEL_ACCESS_REJECTED",
                "RELEVANCE_MODEL_ACCESS_CANCELLED",
                "RELEVANCE_ATTEMPT_HARD_BLOCKED",
                "RELEVANCE_RESULT_REJECTED",
                "EXPLICIT_CLAIM_MODEL_ACCESS_REJECTED",
                "EXPLICIT_CLAIM_MODEL_ACCESS_CANCELLED",
                "EXPLICIT_CLAIM_ATTEMPT_HARD_BLOCKED",
                "EXPLICIT_CLAIM_RESULT_REJECTED",
                "CLAIM_DIRECTION_MODEL_ACCESS_REJECTED",
                "CLAIM_DIRECTION_MODEL_ACCESS_CANCELLED",
                "CLAIM_DIRECTION_ATTEMPT_HARD_BLOCKED",
                "CLAIM_DIRECTION_RESULT_ACCEPTED",
                "CLAIM_DIRECTION_RESULT_ACCEPTED_NO_ELIGIBLE_OUTPUT",
                "CLAIM_DIRECTION_RESULT_REJECTED",
            }
        ):
            raise ResearchTaskControlStoreError(
                "Current control branch has no further automatic action"
            )
        if m5_dispatch_action or m5_action:
            pass
        elif expected_claim_direction_actions is not None:
            if action_type not in expected_claim_direction_actions:
                expected = ", ".join(
                    item.value
                    for item in sorted(
                        expected_claim_direction_actions,
                        key=lambda item: item.value,
                    )
                )
                raise ResearchTaskControlStoreError(
                    "Current prior control branch has no further automatic action; "
                    f"expected one of {expected}, got {action_type.value}"
                )
            schema_version = "9.0.0"
        elif expected_explicit_claim_actions is not None:
            if action_type not in expected_explicit_claim_actions:
                expected = ", ".join(
                    item.value
                    for item in sorted(
                        expected_explicit_claim_actions,
                        key=lambda item: item.value,
                    )
                )
                raise ResearchTaskControlStoreError(
                    f"Expected one of {expected}, got {action_type.value}"
                )
            schema_version = "8.0.0"
        elif expected_relevance_actions is not None:
            if action_type not in expected_relevance_actions:
                expected = ", ".join(
                    item.value
                    for item in sorted(
                        expected_relevance_actions,
                        key=lambda item: item.value,
                    )
                )
                raise ResearchTaskControlStoreError(
                    f"Expected one of {expected}, got {action_type.value}"
                )
            schema_version = "7.0.0"
        elif evidence_expected is not None:
            if action_type is not evidence_expected:
                raise ResearchTaskControlStoreError(
                    "Evidence-entry branch is terminal for legacy actions; "
                    f"expected {evidence_expected.value}, got {action_type.value}"
                )
            schema_version = "6.0.0"
        bootstrap_complete = route_state == "ANALYSIS_BOOTSTRAP_COMPLETE"
        if (
            m5_dispatch_action
            or m5_action
            or expected_claim_direction_actions is not None
            or expected_explicit_claim_actions is not None
            or expected_relevance_actions is not None
            or evidence_expected is not None
        ):
            pass
        elif bootstrap_complete:
            if execution_mode == _HOST_EXECUTION_MODE:
                raise ResearchTaskControlStoreError(
                    "Host model handoff is permitted only during coordinator bootstrap"
                )
            if action_type not in _M4B_ACTIONS | _M4C_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "Only approved post-bootstrap actions may follow the coordinator bootstrap"
                )
            if expected_action is None or action_type is not expected_action:
                raise ResearchTaskControlStoreError(
                    "Post-bootstrap action must match the fully verified snapshot"
                )
            schema_version = "3.0.0" if action_type in _M4C_ACTIONS else "2.0.0"
        else:
            inferred_action = self._store._expected_action(state)
            if (
                action_type is ControlAction.AUTHOR_EVIDENCE_ENTRY
                and self._store._bootstrap_binding_count(state) == 1
            ):
                inferred_action = ControlAction.AUTHOR_EVIDENCE_ENTRY
            if expected_action is not None and expected_action is not inferred_action:
                raise ResearchTaskControlStoreError(
                    "Bootstrap expected_action does not match the fixed prefix"
                )
            if action_type is not inferred_action:
                raise ResearchTaskControlStoreError(
                    f"Expected control action {inferred_action.value}, got {action_type.value}"
                )
            if execution_mode == _HOST_EXECUTION_MODE:
                if action_type not in _HOST_BOOTSTRAP_ACTIONS | _EVIDENCE_ENTRY_ACTIONS:
                    raise ResearchTaskControlStoreError(
                        "Host model handoff permits only DECOMPOSE, FOCUS_SELECT, "
                        "or AUTHOR_EVIDENCE_ENTRY"
                    )
                schema_version = (
                    "5.0.0" if action_type is ControlAction.AUTHOR_EVIDENCE_ENTRY else "4.0.0"
                )
            else:
                schema_version = "1.0.0"
        if expected_action is not None and action_type is not expected_action:
            raise ResearchTaskControlStoreError(
                f"Expected control action {expected_action.value}, got {action_type.value}"
            )
        _validate_sha256(payload_sha256, "payload_sha256")
        self._store._validate_intent_options(
            action_type=action_type,
            provider_config_identity_sha256=provider_config_identity_sha256,
            decision_recorded_at_utc=decision_recorded_at_utc,
            schema_version=schema_version,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
            execution_release_sha256=execution_release_sha256,
            prior_outcome_id=prior_outcome_id,
            model_executor_identity_sha256=model_executor_identity_sha256,
            model_action_request_artifact=request_artifact,
            model_action_receipt_artifact=None,
            evidence_entry_bundle_id=evidence_entry_bundle_id,
            evidence_network_decision_id=evidence_network_decision_id,
            evidence_network_attempt_id=evidence_network_attempt_id,
            evidence_attempt_generation=evidence_attempt_generation,
            evidence_execution_release_sha256=evidence_execution_release_sha256,
            relevance_entry_id=relevance_entry_id,
            relevance_access_decision_id=relevance_access_decision_id,
            relevance_access_cancellation_id=relevance_access_cancellation_id,
            relevance_attempt_id=relevance_attempt_id,
            relevance_execution_release_sha256=(relevance_execution_release_sha256),
            relevance_proposal_bundle_id=relevance_proposal_bundle_id,
            relevance_result_bundle_id=relevance_result_bundle_id,
            relevance_result_decision_id=relevance_result_decision_id,
            explicit_claim_entry_id=explicit_claim_entry_id,
            explicit_claim_access_decision_id=(explicit_claim_access_decision_id),
            explicit_claim_access_cancellation_id=(explicit_claim_access_cancellation_id),
            explicit_claim_attempt_id=explicit_claim_attempt_id,
            explicit_claim_execution_release_sha256=(explicit_claim_execution_release_sha256),
            explicit_claim_inner_workflow_id=explicit_claim_inner_workflow_id,
            explicit_claim_proposal_bundle_id=explicit_claim_proposal_bundle_id,
            explicit_claim_result_bundle_id=explicit_claim_result_bundle_id,
            explicit_claim_result_decision_id=explicit_claim_result_decision_id,
            explicit_claim_failure_terminal_id=explicit_claim_failure_terminal_id,
            claim_direction_entry_id=claim_direction_entry_id,
            claim_direction_access_decision_id=claim_direction_access_decision_id,
            claim_direction_access_cancellation_id=(claim_direction_access_cancellation_id),
            claim_direction_attempt_id=claim_direction_attempt_id,
            claim_direction_execution_release_sha256=(claim_direction_execution_release_sha256),
            claim_direction_inner_workflow_ids_sha256=(claim_direction_inner_workflow_ids_sha256),
            claim_direction_proposal_bundle_id=claim_direction_proposal_bundle_id,
            claim_direction_result_bundle_id=claim_direction_result_bundle_id,
            claim_direction_result_decision_id=claim_direction_result_decision_id,
            claim_direction_failure_terminal_id=claim_direction_failure_terminal_id,
            claim_direction_batch_digest=claim_direction_batch_digest,
            task_completion_route=task_completion_route,
            focused_plan_compilation_id=focused_plan_compilation_id,
            delivery_scope_authoring_packet_id=delivery_scope_authoring_packet_id,
            delivery_scope_contract_id=delivery_scope_contract_id,
            delivery_scope_approval_workflow_id=delivery_scope_approval_workflow_id,
            coverage_epoch_id=coverage_epoch_id,
            coverage_matrix_id=coverage_matrix_id,
            report_writing_packet_id=report_writing_packet_id,
            report_workflow_id=report_workflow_id,
            approved_report_result_id=approved_report_result_id,
            terminal_workflow_id=terminal_workflow_id,
            terminal_decision_id=terminal_decision_id,
            task_completion_selection_id=task_completion_selection_id,
            task_completion_replan_decision_id=task_completion_replan_decision_id,
        )
        if request_artifact is not None:
            if request_artifact.get("artifact_type") != ("research_task_model_action_request"):
                raise ResearchTaskControlStoreError(
                    "Host action intent requires a model action request Artifact"
                )
            self._store._verify_child_artifact(
                request_artifact,
                task_id=self._task_id,
            )
        action_key_sha256, attempt_label = self._store.action_identity(
            state=state,
            action_type=action_type,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=provider_config_identity_sha256,
            decision_recorded_at_utc=decision_recorded_at_utc,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
            execution_release_sha256=execution_release_sha256,
            prior_outcome_id=prior_outcome_id,
            execution_mode=execution_mode,
            model_executor_identity_sha256=model_executor_identity_sha256,
            evidence_entry_bundle_id=evidence_entry_bundle_id,
            evidence_network_decision_id=evidence_network_decision_id,
            evidence_network_attempt_id=evidence_network_attempt_id,
            evidence_attempt_generation=evidence_attempt_generation,
            evidence_execution_release_sha256=evidence_execution_release_sha256,
            relevance_entry_id=relevance_entry_id,
            relevance_access_decision_id=relevance_access_decision_id,
            relevance_access_cancellation_id=relevance_access_cancellation_id,
            relevance_attempt_id=relevance_attempt_id,
            relevance_execution_release_sha256=(relevance_execution_release_sha256),
            relevance_proposal_bundle_id=relevance_proposal_bundle_id,
            relevance_result_bundle_id=relevance_result_bundle_id,
            relevance_result_decision_id=relevance_result_decision_id,
            explicit_claim_entry_id=explicit_claim_entry_id,
            explicit_claim_access_decision_id=(explicit_claim_access_decision_id),
            explicit_claim_access_cancellation_id=(explicit_claim_access_cancellation_id),
            explicit_claim_attempt_id=explicit_claim_attempt_id,
            explicit_claim_execution_release_sha256=(explicit_claim_execution_release_sha256),
            explicit_claim_inner_workflow_id=explicit_claim_inner_workflow_id,
            explicit_claim_proposal_bundle_id=explicit_claim_proposal_bundle_id,
            explicit_claim_result_bundle_id=explicit_claim_result_bundle_id,
            explicit_claim_result_decision_id=explicit_claim_result_decision_id,
            explicit_claim_failure_terminal_id=explicit_claim_failure_terminal_id,
            claim_direction_entry_id=claim_direction_entry_id,
            claim_direction_access_decision_id=claim_direction_access_decision_id,
            claim_direction_access_cancellation_id=(claim_direction_access_cancellation_id),
            claim_direction_attempt_id=claim_direction_attempt_id,
            claim_direction_execution_release_sha256=(claim_direction_execution_release_sha256),
            claim_direction_inner_workflow_ids_sha256=(claim_direction_inner_workflow_ids_sha256),
            claim_direction_proposal_bundle_id=claim_direction_proposal_bundle_id,
            claim_direction_result_bundle_id=claim_direction_result_bundle_id,
            claim_direction_result_decision_id=claim_direction_result_decision_id,
            claim_direction_failure_terminal_id=claim_direction_failure_terminal_id,
            claim_direction_batch_digest=claim_direction_batch_digest,
            task_completion_route=task_completion_route,
            focused_plan_compilation_id=focused_plan_compilation_id,
            delivery_scope_authoring_packet_id=delivery_scope_authoring_packet_id,
            delivery_scope_contract_id=delivery_scope_contract_id,
            delivery_scope_approval_workflow_id=delivery_scope_approval_workflow_id,
            coverage_epoch_id=coverage_epoch_id,
            coverage_matrix_id=coverage_matrix_id,
            report_writing_packet_id=report_writing_packet_id,
            report_workflow_id=report_workflow_id,
            approved_report_result_id=approved_report_result_id,
            terminal_workflow_id=terminal_workflow_id,
            terminal_decision_id=terminal_decision_id,
            task_completion_selection_id=task_completion_selection_id,
            task_completion_replan_decision_id=task_completion_replan_decision_id,
        )
        event = self._store._new_event(
            state=state,
            schema_version=schema_version,
            event_kind=ControlEventKind.ACTION_INTENT,
            session_artifact=None,
            action_type=action_type,
            action_key_sha256=action_key_sha256,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=provider_config_identity_sha256,
            child_attempt_label=attempt_label,
            decision_recorded_at_utc=decision_recorded_at_utc,
            source_action_intent_event_id=None,
            child_result_type=None,
            child_result_id=None,
            child_artifact=None,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
            execution_release_sha256=execution_release_sha256,
            prior_outcome_id=prior_outcome_id,
            model_executor_identity_sha256=model_executor_identity_sha256,
            model_action_request_artifact=request_artifact,
            model_action_receipt_artifact=None,
            evidence_entry_bundle_id=evidence_entry_bundle_id,
            evidence_network_decision_id=evidence_network_decision_id,
            evidence_network_attempt_id=evidence_network_attempt_id,
            evidence_attempt_generation=evidence_attempt_generation,
            evidence_execution_release_sha256=evidence_execution_release_sha256,
            relevance_entry_id=relevance_entry_id,
            relevance_access_decision_id=relevance_access_decision_id,
            relevance_access_cancellation_id=relevance_access_cancellation_id,
            relevance_attempt_id=relevance_attempt_id,
            relevance_execution_release_sha256=(relevance_execution_release_sha256),
            relevance_proposal_bundle_id=relevance_proposal_bundle_id,
            relevance_result_bundle_id=relevance_result_bundle_id,
            relevance_result_decision_id=relevance_result_decision_id,
            explicit_claim_entry_id=explicit_claim_entry_id,
            explicit_claim_access_decision_id=(explicit_claim_access_decision_id),
            explicit_claim_access_cancellation_id=(explicit_claim_access_cancellation_id),
            explicit_claim_attempt_id=explicit_claim_attempt_id,
            explicit_claim_execution_release_sha256=(explicit_claim_execution_release_sha256),
            explicit_claim_inner_workflow_id=explicit_claim_inner_workflow_id,
            explicit_claim_proposal_bundle_id=explicit_claim_proposal_bundle_id,
            explicit_claim_result_bundle_id=explicit_claim_result_bundle_id,
            explicit_claim_result_decision_id=explicit_claim_result_decision_id,
            explicit_claim_failure_terminal_id=explicit_claim_failure_terminal_id,
            claim_direction_entry_id=claim_direction_entry_id,
            claim_direction_access_decision_id=claim_direction_access_decision_id,
            claim_direction_access_cancellation_id=(claim_direction_access_cancellation_id),
            claim_direction_attempt_id=claim_direction_attempt_id,
            claim_direction_execution_release_sha256=(claim_direction_execution_release_sha256),
            claim_direction_inner_workflow_ids_sha256=(claim_direction_inner_workflow_ids_sha256),
            claim_direction_proposal_bundle_id=claim_direction_proposal_bundle_id,
            claim_direction_result_bundle_id=claim_direction_result_bundle_id,
            claim_direction_result_decision_id=claim_direction_result_decision_id,
            claim_direction_failure_terminal_id=claim_direction_failure_terminal_id,
            claim_direction_batch_digest=claim_direction_batch_digest,
            task_completion_route=task_completion_route,
            focused_plan_compilation_id=focused_plan_compilation_id,
            delivery_scope_authoring_packet_id=delivery_scope_authoring_packet_id,
            delivery_scope_contract_id=delivery_scope_contract_id,
            delivery_scope_approval_workflow_id=delivery_scope_approval_workflow_id,
            coverage_epoch_id=coverage_epoch_id,
            coverage_matrix_id=coverage_matrix_id,
            report_writing_packet_id=report_writing_packet_id,
            report_workflow_id=report_workflow_id,
            approved_report_result_id=approved_report_result_id,
            terminal_workflow_id=terminal_workflow_id,
            terminal_decision_id=terminal_decision_id,
            task_completion_selection_id=task_completion_selection_id,
            task_completion_replan_decision_id=task_completion_replan_decision_id,
        )
        self._store._append_event_unlocked(event)
        return event

    def append_action_binding(
        self,
        *,
        source_action_intent_event_id: str,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        model_action_receipt_artifact: Mapping[str, Any] | None = None,
    ) -> ControlEvent:
        """Bind the exact immutable child artifact to its preceding intent."""

        state = self.state()
        receipt_artifact = (
            dict(model_action_receipt_artifact)
            if model_action_receipt_artifact is not None
            else None
        )
        intent = state.pending_action_intent
        if intent is None:
            existing = self._store._binding_for_intent(
                state,
                source_action_intent_event_id,
            )
            if existing is not None:
                self._store._assert_binding_matches(
                    existing,
                    child_result_type=child_result_type,
                    child_result_id=child_result_id,
                    child_artifact=child_artifact,
                    model_action_receipt_artifact=receipt_artifact,
                )
                return existing
            raise ResearchTaskControlStoreError(
                "Cannot bind a child result without a pending action intent"
            )
        if intent.event_id != source_action_intent_event_id:
            raise ResearchTaskControlStoreError(
                "Child result does not match the pending action intent"
            )
        artifact = dict(child_artifact)
        if intent.schema_version in _HOST_SCHEMA_VERSIONS:
            if (
                receipt_artifact is None
                or receipt_artifact.get("artifact_type") != "research_task_model_action_receipt"
            ):
                raise ResearchTaskControlStoreError(
                    "Host action binding requires a model action receipt Artifact"
                )
            self._store._verify_child_artifact(
                receipt_artifact,
                task_id=self._task_id,
            )
        elif intent.schema_version == "11.0.0":
            failure_terminal = child_result_type == "semantic_dispatch_failure_terminal"
            if failure_terminal and receipt_artifact is not None:
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch failure terminal cannot carry a model receipt"
                )
            if not failure_terminal and (
                receipt_artifact is None
                or receipt_artifact.get("artifact_type") != "research_task_model_action_receipt"
            ):
                raise ResearchTaskControlStoreError(
                    "Successful semantic dispatch binding requires a model receipt"
                )
            if receipt_artifact is not None:
                self._store._verify_child_artifact(
                    receipt_artifact,
                    task_id=self._task_id,
                )
        elif intent.schema_version == "7.0.0" and intent.action_type in _RELEVANCE_HOST_ACTIONS:
            failure_terminal = child_result_type == ("relevance_attempt_failure_terminal")
            if not failure_terminal and (
                receipt_artifact is None
                or receipt_artifact.get("artifact_type") != "research_task_model_action_receipt"
            ):
                raise ResearchTaskControlStoreError(
                    "Successful Relevance Host binding requires a model receipt"
                )
            if receipt_artifact is not None:
                if receipt_artifact.get("artifact_type") != "research_task_model_action_receipt":
                    raise ResearchTaskControlStoreError(
                        "Relevance Host receipt Artifact type is invalid"
                    )
                self._store._verify_child_artifact(
                    receipt_artifact,
                    task_id=self._task_id,
                )
        elif (
            intent.schema_version == "8.0.0" and intent.action_type in _EXPLICIT_CLAIM_HOST_ACTIONS
        ):
            failure_terminal = child_result_type == ("explicit_claim_attempt_failure_terminal")
            if not failure_terminal and (
                receipt_artifact is None
                or receipt_artifact.get("artifact_type") != "research_task_model_action_receipt"
            ):
                raise ResearchTaskControlStoreError(
                    "Successful Explicit Claim Host binding requires a model receipt"
                )
            if receipt_artifact is not None:
                if receipt_artifact.get("artifact_type") != "research_task_model_action_receipt":
                    raise ResearchTaskControlStoreError(
                        "Explicit Claim Host receipt Artifact type is invalid"
                    )
                self._store._verify_child_artifact(
                    receipt_artifact,
                    task_id=self._task_id,
                )
        elif (
            intent.schema_version == "9.0.0" and intent.action_type in _CLAIM_DIRECTION_HOST_ACTIONS
        ):
            failure_terminal = child_result_type == ("claim_direction_attempt_failure_terminal")
            if not failure_terminal and (
                receipt_artifact is None
                or receipt_artifact.get("artifact_type") != "research_task_model_action_receipt"
            ):
                raise ResearchTaskControlStoreError(
                    "Successful Claim Direction Host binding requires a model receipt"
                )
            if receipt_artifact is not None:
                if receipt_artifact.get("artifact_type") != "research_task_model_action_receipt":
                    raise ResearchTaskControlStoreError(
                        "Claim Direction Host receipt Artifact type is invalid"
                    )
                self._store._verify_child_artifact(
                    receipt_artifact,
                    task_id=self._task_id,
                )
        elif intent.schema_version == "10.0.0" and intent.action_type in _M5_MODEL_ACTIONS:
            cancellation_binding = child_result_type == "task_completion_model_action_cancellation"
            if cancellation_binding and receipt_artifact is not None:
                raise ResearchTaskControlStoreError(
                    "M5 model-action cancellation cannot carry a model receipt"
                )
            if not cancellation_binding and (
                receipt_artifact is None
                or receipt_artifact.get("artifact_type") != "research_task_model_action_receipt"
            ):
                raise ResearchTaskControlStoreError("M5 model binding requires a model receipt")
            if receipt_artifact is not None:
                self._store._verify_child_artifact(
                    receipt_artifact,
                    task_id=self._task_id,
                )
        elif receipt_artifact is not None:
            raise ResearchTaskControlStoreError(
                "Historical control binding cannot set a model action receipt Artifact"
            )
        if intent.schema_version == "3.0.0" and (
            intent.action_type is not ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS
            or child_result_type != "work_node_input_binding"
            or not re.fullmatch(r"input_binding_[0-9a-f]{16}", child_result_id)
            or artifact.get("artifact_type") != "work_node_input_binding"
        ):
            raise ResearchTaskControlStoreError(
                "M4c binding intent requires one exact WorkNodeInputBinding child"
            )
        if intent.schema_version == "5.0.0" and (
            intent.action_type is not ControlAction.AUTHOR_EVIDENCE_ENTRY
            or child_result_type != "evidence_entry_bundle"
            or not re.fullmatch(r"evidence_entry_[0-9a-f]{16}", child_result_id)
            or artifact.get("artifact_type") != "evidence_entry_artifact_index"
        ):
            raise ResearchTaskControlStoreError(
                "M4f binding requires one exact EvidenceEntry bundle child"
            )
        if intent.schema_version == "6.0.0":
            decision_binding = (
                intent.action_type is ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS
                and child_result_type == "evidence_network_researcher_decision"
                and re.fullmatch(r"evidence_network_decision_[0-9a-f]{16}", child_result_id)
                and artifact.get("artifact_type") == "evidence_network_researcher_decision"
            )
            terminal_binding = (
                intent.action_type is ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION
                and child_result_type == "evidence_network_terminal"
                and re.fullmatch(r"evidence_network_terminal_[0-9a-f]{16}", child_result_id)
                and artifact.get("artifact_type") == "evidence_network_terminal"
            )
            if not decision_binding and not terminal_binding:
                raise ResearchTaskControlStoreError(
                    "M4g binding does not match its Evidence network action"
                )
        if intent.schema_version == "7.0.0":
            self._store._validate_relevance_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=artifact,
                task_id=self._task_id,
            )
        if intent.schema_version == "8.0.0":
            self._store._validate_explicit_claim_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=artifact,
                task_id=self._task_id,
            )
        if intent.schema_version == "9.0.0":
            self._store._validate_claim_direction_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=artifact,
                task_id=self._task_id,
            )
        if intent.schema_version == "10.0.0":
            self._store._validate_m5_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=artifact,
                task_id=self._task_id,
            )
        if intent.schema_version == "11.0.0":
            self._store._validate_semantic_dispatch_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=artifact,
                task_id=self._task_id,
            )
        self._store._verify_child_artifact(artifact, task_id=self._task_id)
        event = self._store._new_event(
            state=state,
            schema_version=intent.schema_version,
            event_kind=ControlEventKind.ACTION_BINDING,
            session_artifact=None,
            action_type=None,
            action_key_sha256=None,
            payload_sha256=None,
            provider_config_identity_sha256=None,
            child_attempt_label=None,
            decision_recorded_at_utc=None,
            source_action_intent_event_id=source_action_intent_event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=artifact,
            plan_id=None,
            work_node_id=None,
            attempt_number=None,
            execution_release_sha256=None,
            prior_outcome_id=None,
            model_executor_identity_sha256=None,
            model_action_request_artifact=None,
            model_action_receipt_artifact=receipt_artifact,
            explicit_claim_failure_terminal_id=(
                child_result_id
                if intent.schema_version == "8.0.0"
                and child_result_type == "explicit_claim_attempt_failure_terminal"
                else None
            ),
            claim_direction_failure_terminal_id=(
                child_result_id
                if intent.schema_version == "9.0.0"
                and child_result_type == "claim_direction_attempt_failure_terminal"
                else None
            ),
        )
        self._store._append_event_unlocked(event)
        return event


class ResearchTaskControlStore:
    """Persist and verify the immutable control plane for research tasks."""

    def __init__(
        self,
        runs_root: Path,
        *,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._schema_path = (
            resource_root()
            / "schemas"
            / "research_task_control_event.schema.json"
        )
        self._now = now or (lambda: datetime.now(UTC))

    def start_session(
        self,
        *,
        task_id: str,
        raw_request: str,
        input_mode: str = "TEXT",
        conversation_context: str = "RESEARCH_SESSION",
        coordinator_contract_version: str = HISTORICAL_COORDINATOR_CONTRACT_VERSION,
    ) -> ResearchTaskSession:
        """Create one immutable task session, or return its exact retry."""

        _validate_task_id(task_id)
        normalized_request = _normalize_text(raw_request)
        normalized_context = _normalize_text(conversation_context, allow_empty=True)
        normalized_mode = _normalize_label(input_mode, "input_mode")
        normalized_contract = _normalize_text(coordinator_contract_version)
        if not normalized_request:
            raise ResearchTaskControlStoreError("Research request cannot be empty")
        if normalized_mode not in _INPUT_MODES:
            raise ResearchTaskControlStoreError("input_mode is unsupported")
        if normalized_context not in _CONVERSATION_CONTEXTS:
            raise ResearchTaskControlStoreError("conversation_context is unsupported")
        if normalized_contract not in SUPPORTED_COORDINATOR_CONTRACT_VERSIONS:
            raise ResearchTaskControlStoreError("coordinator_contract_version is unsupported")
        if (normalized_contract == CLAIM_GATED_COORDINATOR_CONTRACT_VERSION
                and not getattr(self, "_supports_task_budget", False)):
            raise ResearchTaskControlStoreError("Use the claim-gated control adapter")
        self._ensure_control_directory(task_id)
        with self._lock(task_id, shared=False):
            session_path = self._session_path(task_id)
            if session_path.exists():
                session = self._load_session_unlocked(task_id)
                if (
                    session.normalized_request != normalized_request
                    or session.input_mode != normalized_mode
                    or session.conversation_context != normalized_context
                    or session.coordinator_contract_version != normalized_contract
                ):
                    raise ResearchTaskControlStoreError(
                        "Task ID already belongs to a different control session"
                    )
                self._ensure_session_started_unlocked(session)
                return session

            request_sha256 = hashlib.sha256(normalized_request.encode("utf-8")).hexdigest()
            created_at_utc = _runtime_timestamp(self._now)
            identity = {
                "conversation_context": normalized_context,
                "created_at_utc": created_at_utc,
                "input_mode": normalized_mode,
                "normalized_request": normalized_request,
                "request_sha256": request_sha256,
                "task_id": task_id,
            }
            if (normalized_contract in M5_COORDINATOR_CONTRACT_VERSIONS
                    or normalized_contract == CLAIM_GATED_COORDINATOR_CONTRACT_VERSION):
                identity["coordinator_contract_version"] = normalized_contract
            session_id = (
                "control_session_"
                + hashlib.sha256(
                    _canonical_bytes(identity, "Cannot canonicalize control session identity")
                ).hexdigest()[:16]
            )
            session = ResearchTaskSession(
                schema_version="1.0.0",
                coordinator_contract_version=normalized_contract,
                control_session_id=session_id,
                task_id=task_id,
                normalized_request=normalized_request,
                request_sha256=request_sha256,
                input_mode=normalized_mode,
                conversation_context=normalized_context,
                created_at_utc=created_at_utc,
            )
            content = _canonical_bytes(
                session.to_dict(),
                "Cannot canonicalize control session",
            )
            _reject_sensitive_fields(content)
            try:
                write_private(session_path, content)
                fsync_directory(session_path.parent)
            except OSError as error:
                raise ResearchTaskControlStoreError("Cannot persist control session") from error
            self._ensure_session_started_unlocked(session)
            return session

    def state(self, task_id: str) -> ControlState:
        """Read and verify the entire hash-chained control record."""

        _validate_task_id(task_id)
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=True, create=False):
            return self._load_state_unlocked(task_id)

    @contextmanager
    def read_state(self, task_id: str) -> Iterator[ControlState]:
        """Hold one shared task lock while authoritative child state is projected."""

        _validate_task_id(task_id)
        self._assert_control_directory(task_id)
        with self._lock(task_id, shared=True, create=False):
            yield self._load_state_unlocked(task_id)

    def action_identity(
        self,
        *,
        state: ControlState,
        action_type: ControlAction,
        payload_sha256: str,
        provider_config_identity_sha256: str | None,
        decision_recorded_at_utc: str | None,
        plan_id: str | None = None,
        work_node_id: str | None = None,
        attempt_number: int | None = None,
        execution_release_sha256: str | None = None,
        prior_outcome_id: str | None = None,
        execution_mode: str = _PROVIDER_EXECUTION_MODE,
        model_executor_identity_sha256: str | None = None,
        evidence_entry_bundle_id: str | None = None,
        evidence_network_decision_id: str | None = None,
        evidence_network_attempt_id: str | None = None,
        evidence_attempt_generation: int | None = None,
        evidence_execution_release_sha256: str | None = None,
        relevance_entry_id: str | None = None,
        relevance_access_decision_id: str | None = None,
        relevance_access_cancellation_id: str | None = None,
        relevance_attempt_id: str | None = None,
        relevance_execution_release_sha256: str | None = None,
        relevance_proposal_bundle_id: str | None = None,
        relevance_result_bundle_id: str | None = None,
        relevance_result_decision_id: str | None = None,
        explicit_claim_entry_id: str | None = None,
        explicit_claim_access_decision_id: str | None = None,
        explicit_claim_access_cancellation_id: str | None = None,
        explicit_claim_attempt_id: str | None = None,
        explicit_claim_execution_release_sha256: str | None = None,
        explicit_claim_inner_workflow_id: str | None = None,
        explicit_claim_proposal_bundle_id: str | None = None,
        explicit_claim_result_bundle_id: str | None = None,
        explicit_claim_result_decision_id: str | None = None,
        explicit_claim_failure_terminal_id: str | None = None,
        claim_direction_entry_id: str | None = None,
        claim_direction_access_decision_id: str | None = None,
        claim_direction_access_cancellation_id: str | None = None,
        claim_direction_attempt_id: str | None = None,
        claim_direction_execution_release_sha256: str | None = None,
        claim_direction_inner_workflow_ids_sha256: str | None = None,
        claim_direction_proposal_bundle_id: str | None = None,
        claim_direction_result_bundle_id: str | None = None,
        claim_direction_result_decision_id: str | None = None,
        claim_direction_failure_terminal_id: str | None = None,
        claim_direction_batch_digest: str | None = None,
        task_completion_route: str | None = None,
        focused_plan_compilation_id: str | None = None,
        delivery_scope_authoring_packet_id: str | None = None,
        delivery_scope_contract_id: str | None = None,
        delivery_scope_approval_workflow_id: str | None = None,
        coverage_epoch_id: str | None = None,
        coverage_matrix_id: str | None = None,
        report_writing_packet_id: str | None = None,
        report_workflow_id: str | None = None,
        approved_report_result_id: str | None = None,
        terminal_workflow_id: str | None = None,
        terminal_decision_id: str | None = None,
        task_completion_selection_id: str | None = None,
        task_completion_replan_decision_id: str | None = None,
    ) -> tuple[str, str]:
        """Derive the stable action key and child attempt label without mutation."""

        _validate_sha256(payload_sha256, "payload_sha256")
        if execution_mode not in {
            _PROVIDER_EXECUTION_MODE,
            _HOST_EXECUTION_MODE,
            _EVIDENCE_NETWORK_EXECUTION_MODE,
            _RELEVANCE_EXECUTION_MODE,
            _EXPLICIT_CLAIM_EXECUTION_MODE,
            _CLAIM_DIRECTION_EXECUTION_MODE,
            _TASK_COMPLETION_EXECUTION_MODE,
        }:
            raise ResearchTaskControlStoreError("Control action execution_mode is unsupported")
        schema_version = (
            "11.0.0"
            if action_type in _M5_SEMANTIC_DISPATCH_ACTIONS
            else "10.0.0"
            if action_type in _M5_OPEN_ACTIONS
            else "9.0.0"
            if execution_mode == _CLAIM_DIRECTION_EXECUTION_MODE
            else "8.0.0"
            if execution_mode == _EXPLICIT_CLAIM_EXECUTION_MODE
            else "7.0.0"
            if execution_mode == _RELEVANCE_EXECUTION_MODE
            else "6.0.0"
            if execution_mode == _EVIDENCE_NETWORK_EXECUTION_MODE
            else ("5.0.0" if action_type is ControlAction.AUTHOR_EVIDENCE_ENTRY else "4.0.0")
            if execution_mode == _HOST_EXECUTION_MODE
            else (
                "3.0.0"
                if action_type in _M4C_ACTIONS
                else "2.0.0"
                if action_type in _M4B_ACTIONS
                else "1.0.0"
            )
        )
        self._validate_intent_options(
            action_type=action_type,
            provider_config_identity_sha256=provider_config_identity_sha256,
            decision_recorded_at_utc=decision_recorded_at_utc,
            schema_version=schema_version,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
            execution_release_sha256=execution_release_sha256,
            prior_outcome_id=prior_outcome_id,
            model_executor_identity_sha256=model_executor_identity_sha256,
            model_action_request_artifact=None,
            model_action_receipt_artifact=None,
            allow_missing_request_artifact=True,
            evidence_entry_bundle_id=evidence_entry_bundle_id,
            evidence_network_decision_id=evidence_network_decision_id,
            evidence_network_attempt_id=evidence_network_attempt_id,
            evidence_attempt_generation=evidence_attempt_generation,
            evidence_execution_release_sha256=evidence_execution_release_sha256,
            relevance_entry_id=relevance_entry_id,
            relevance_access_decision_id=relevance_access_decision_id,
            relevance_access_cancellation_id=relevance_access_cancellation_id,
            relevance_attempt_id=relevance_attempt_id,
            relevance_execution_release_sha256=(relevance_execution_release_sha256),
            relevance_proposal_bundle_id=relevance_proposal_bundle_id,
            relevance_result_bundle_id=relevance_result_bundle_id,
            relevance_result_decision_id=relevance_result_decision_id,
            explicit_claim_entry_id=explicit_claim_entry_id,
            explicit_claim_access_decision_id=(explicit_claim_access_decision_id),
            explicit_claim_access_cancellation_id=(explicit_claim_access_cancellation_id),
            explicit_claim_attempt_id=explicit_claim_attempt_id,
            explicit_claim_execution_release_sha256=(explicit_claim_execution_release_sha256),
            explicit_claim_inner_workflow_id=explicit_claim_inner_workflow_id,
            explicit_claim_proposal_bundle_id=explicit_claim_proposal_bundle_id,
            explicit_claim_result_bundle_id=explicit_claim_result_bundle_id,
            explicit_claim_result_decision_id=explicit_claim_result_decision_id,
            explicit_claim_failure_terminal_id=explicit_claim_failure_terminal_id,
            claim_direction_entry_id=claim_direction_entry_id,
            claim_direction_access_decision_id=claim_direction_access_decision_id,
            claim_direction_access_cancellation_id=(claim_direction_access_cancellation_id),
            claim_direction_attempt_id=claim_direction_attempt_id,
            claim_direction_execution_release_sha256=(claim_direction_execution_release_sha256),
            claim_direction_inner_workflow_ids_sha256=(claim_direction_inner_workflow_ids_sha256),
            claim_direction_proposal_bundle_id=claim_direction_proposal_bundle_id,
            claim_direction_result_bundle_id=claim_direction_result_bundle_id,
            claim_direction_result_decision_id=claim_direction_result_decision_id,
            claim_direction_failure_terminal_id=claim_direction_failure_terminal_id,
            claim_direction_batch_digest=claim_direction_batch_digest,
            task_completion_route=task_completion_route,
            focused_plan_compilation_id=focused_plan_compilation_id,
            delivery_scope_authoring_packet_id=delivery_scope_authoring_packet_id,
            delivery_scope_contract_id=delivery_scope_contract_id,
            delivery_scope_approval_workflow_id=delivery_scope_approval_workflow_id,
            coverage_epoch_id=coverage_epoch_id,
            coverage_matrix_id=coverage_matrix_id,
            report_writing_packet_id=report_writing_packet_id,
            report_workflow_id=report_workflow_id,
            approved_report_result_id=approved_report_result_id,
            terminal_workflow_id=terminal_workflow_id,
            terminal_decision_id=terminal_decision_id,
            task_completion_selection_id=task_completion_selection_id,
            task_completion_replan_decision_id=task_completion_replan_decision_id,
        )
        return _action_identity_for_session(
            session=state.session,
            action_type=action_type,
            payload_sha256=payload_sha256,
            provider_config_identity_sha256=provider_config_identity_sha256,
            decision_recorded_at_utc=decision_recorded_at_utc,
            plan_id=plan_id,
            work_node_id=work_node_id,
            attempt_number=attempt_number,
            execution_release_sha256=execution_release_sha256,
            prior_outcome_id=prior_outcome_id,
            schema_version=schema_version,
            model_executor_identity_sha256=model_executor_identity_sha256,
            evidence_entry_bundle_id=evidence_entry_bundle_id,
            evidence_network_decision_id=evidence_network_decision_id,
            evidence_network_attempt_id=evidence_network_attempt_id,
            evidence_attempt_generation=evidence_attempt_generation,
            evidence_execution_release_sha256=evidence_execution_release_sha256,
            relevance_entry_id=relevance_entry_id,
            relevance_access_decision_id=relevance_access_decision_id,
            relevance_access_cancellation_id=relevance_access_cancellation_id,
            relevance_attempt_id=relevance_attempt_id,
            relevance_execution_release_sha256=(relevance_execution_release_sha256),
            relevance_proposal_bundle_id=relevance_proposal_bundle_id,
            relevance_result_bundle_id=relevance_result_bundle_id,
            relevance_result_decision_id=relevance_result_decision_id,
            explicit_claim_entry_id=explicit_claim_entry_id,
            explicit_claim_access_decision_id=(explicit_claim_access_decision_id),
            explicit_claim_access_cancellation_id=(explicit_claim_access_cancellation_id),
            explicit_claim_attempt_id=explicit_claim_attempt_id,
            explicit_claim_execution_release_sha256=(explicit_claim_execution_release_sha256),
            explicit_claim_inner_workflow_id=explicit_claim_inner_workflow_id,
            explicit_claim_proposal_bundle_id=explicit_claim_proposal_bundle_id,
            explicit_claim_result_bundle_id=explicit_claim_result_bundle_id,
            explicit_claim_result_decision_id=explicit_claim_result_decision_id,
            explicit_claim_failure_terminal_id=explicit_claim_failure_terminal_id,
            claim_direction_entry_id=claim_direction_entry_id,
            claim_direction_access_decision_id=claim_direction_access_decision_id,
            claim_direction_access_cancellation_id=(claim_direction_access_cancellation_id),
            claim_direction_attempt_id=claim_direction_attempt_id,
            claim_direction_execution_release_sha256=(claim_direction_execution_release_sha256),
            claim_direction_inner_workflow_ids_sha256=(claim_direction_inner_workflow_ids_sha256),
            claim_direction_proposal_bundle_id=claim_direction_proposal_bundle_id,
            claim_direction_result_bundle_id=claim_direction_result_bundle_id,
            claim_direction_result_decision_id=claim_direction_result_decision_id,
            claim_direction_failure_terminal_id=claim_direction_failure_terminal_id,
            claim_direction_batch_digest=claim_direction_batch_digest,
            task_completion_route=task_completion_route,
            focused_plan_compilation_id=focused_plan_compilation_id,
            delivery_scope_authoring_packet_id=delivery_scope_authoring_packet_id,
            delivery_scope_contract_id=delivery_scope_contract_id,
            delivery_scope_approval_workflow_id=delivery_scope_approval_workflow_id,
            coverage_epoch_id=coverage_epoch_id,
            coverage_matrix_id=coverage_matrix_id,
            report_writing_packet_id=report_writing_packet_id,
            report_workflow_id=report_workflow_id,
            approved_report_result_id=approved_report_result_id,
            terminal_workflow_id=terminal_workflow_id,
            terminal_decision_id=terminal_decision_id,
            task_completion_selection_id=task_completion_selection_id,
            task_completion_replan_decision_id=task_completion_replan_decision_id,
        )

    @contextmanager
    def transaction(
        self,
        task_id: str,
        *,
        blocking: bool = True,
        timeout_seconds: float | None = None,
        unavailable_lock_message: str | None = None,
    ) -> Iterator[ResearchTaskControlTransaction]:
        """Hold one exclusive task lock across child discovery or execution."""

        _validate_task_id(task_id)
        self._assert_control_directory(task_id)
        with self._lock(
            task_id,
            shared=False,
            create=False,
            blocking=blocking,
            timeout_seconds=timeout_seconds,
            unavailable_lock_message=unavailable_lock_message,
        ):
            self._load_state_unlocked(task_id)
            yield ResearchTaskControlTransaction(self, task_id)

    def _load_state_unlocked(self, task_id: str) -> ControlState:
        session = self._load_session_unlocked(task_id)
        events = self._load_events_unlocked(task_id, session)
        pending = events[-1] if events[-1].event_kind is ControlEventKind.ACTION_INTENT else None
        latest_binding = next(
            (
                event
                for event in reversed(events)
                if event.event_kind is ControlEventKind.ACTION_BINDING
            ),
            None,
        )
        return ControlState(
            session=session,
            events=events,
            control_revision=events[-1].control_revision,
            pending_action_intent=pending,
            latest_binding=latest_binding,
        )

    def _ensure_session_started_unlocked(self, session: ResearchTaskSession) -> None:
        events_path = self._events_path(session.task_id)
        if events_path.exists() and events_path.stat().st_size:
            state = self._load_state_unlocked(session.task_id)
            if state.session != session:
                raise ResearchTaskControlStoreError("Control session does not match its event log")
            return
        if events_path.exists():
            self._assert_private_regular_file(events_path, "control event log")
        else:
            try:
                write_private(events_path, b"")
                fsync_directory(events_path.parent)
            except OSError as error:
                raise ResearchTaskControlStoreError("Cannot create control event log") from error
        session_content = self._session_path(session.task_id).read_bytes()
        session_artifact = artifact_reference(
            artifact_type="research_task_control_session",
            relative_path=self._session_path(session.task_id)
            .relative_to(self._runs_root)
            .as_posix(),
            content=session_content,
        )
        empty_state = ControlState(
            session=session,
            events=(),
            control_revision=0,
            pending_action_intent=None,
            latest_binding=None,
        )
        event = self._new_event(
            state=empty_state,
            schema_version="1.0.0",
            event_kind=ControlEventKind.SESSION_STARTED,
            session_artifact=session_artifact,
            action_type=None,
            action_key_sha256=None,
            payload_sha256=None,
            provider_config_identity_sha256=None,
            child_attempt_label=None,
            decision_recorded_at_utc=None,
            source_action_intent_event_id=None,
            child_result_type=None,
            child_result_id=None,
            child_artifact=None,
            plan_id=None,
            work_node_id=None,
            attempt_number=None,
            execution_release_sha256=None,
            prior_outcome_id=None,
        )
        self._append_event_unlocked(event)

    def _load_session_unlocked(self, task_id: str) -> ResearchTaskSession:
        path = self._session_path(task_id)
        self._assert_private_regular_file(path, "control session")
        try:
            stored_content = path.read_bytes()
            payload = json.loads(stored_content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ResearchTaskControlStoreError("Cannot read control session") from error
        if not isinstance(payload, dict) or frozenset(payload) != _SESSION_KEYS:
            raise ResearchTaskControlStoreError("Control session has invalid fields")
        canonical_content = _canonical_bytes(
            payload,
            "Cannot canonicalize control session",
        )
        if stored_content != canonical_content:
            raise ResearchTaskControlStoreError("Control session is not canonical JSON")
        _reject_sensitive_fields(canonical_content)
        try:
            session = ResearchTaskSession.from_dict(payload)
        except (KeyError, TypeError, ValueError) as error:
            raise ResearchTaskControlStoreError("Control session is invalid") from error
        self._validate_session(session, task_id)
        return session

    def _load_events_unlocked(
        self,
        task_id: str,
        session: ResearchTaskSession,
    ) -> tuple[ControlEvent, ...]:
        path = self._events_path(task_id)
        self._assert_private_regular_file(path, "control event log")
        try:
            content = path.read_bytes()
        except OSError as error:
            raise ResearchTaskControlStoreError("Cannot read control event log") from error
        if not content or not content.endswith(b"\n"):
            raise ResearchTaskControlStoreError("Control event log is empty or truncated")
        lines = content.splitlines(keepends=True)
        events: list[ControlEvent] = []
        previous_line: bytes | None = None
        for revision, line in enumerate(lines, start=1):
            try:
                payload = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ResearchTaskControlStoreError(
                    "Control event log contains invalid JSON"
                ) from error
            if not isinstance(payload, dict):
                raise ResearchTaskControlStoreError("Control event must be a JSON object")
            if line != _canonical_bytes(payload, "Cannot canonicalize control event"):
                raise ResearchTaskControlStoreError("Control event log is not canonical JSON")
            self._validate_event_schema(payload)
            try:
                event = ControlEvent.from_dict(payload)
            except (KeyError, TypeError, ValueError) as error:
                raise ResearchTaskControlStoreError("Control event is invalid") from error
            self._validate_event_identity(
                event,
                task_id=task_id,
                revision=revision,
                previous_event=events[-1] if events else None,
                previous_line=previous_line,
            )
            events.append(event)
            previous_line = line
        self._validate_event_sequence(tuple(events), session)
        return tuple(events)

    def _new_event(
        self,
        *,
        state: ControlState,
        schema_version: str,
        event_kind: ControlEventKind,
        session_artifact: dict[str, Any] | None,
        action_type: ControlAction | None,
        action_key_sha256: str | None,
        payload_sha256: str | None,
        provider_config_identity_sha256: str | None,
        child_attempt_label: str | None,
        decision_recorded_at_utc: str | None,
        source_action_intent_event_id: str | None,
        child_result_type: str | None,
        child_result_id: str | None,
        child_artifact: dict[str, Any] | None,
        plan_id: str | None,
        work_node_id: str | None,
        attempt_number: int | None,
        execution_release_sha256: str | None,
        prior_outcome_id: str | None,
        model_executor_identity_sha256: str | None = None,
        model_action_request_artifact: dict[str, Any] | None = None,
        model_action_receipt_artifact: dict[str, Any] | None = None,
        evidence_entry_bundle_id: str | None = None,
        evidence_network_decision_id: str | None = None,
        evidence_network_attempt_id: str | None = None,
        evidence_attempt_generation: int | None = None,
        evidence_execution_release_sha256: str | None = None,
        relevance_entry_id: str | None = None,
        relevance_access_decision_id: str | None = None,
        relevance_access_cancellation_id: str | None = None,
        relevance_attempt_id: str | None = None,
        relevance_execution_release_sha256: str | None = None,
        relevance_proposal_bundle_id: str | None = None,
        relevance_result_bundle_id: str | None = None,
        relevance_result_decision_id: str | None = None,
        explicit_claim_entry_id: str | None = None,
        explicit_claim_access_decision_id: str | None = None,
        explicit_claim_access_cancellation_id: str | None = None,
        explicit_claim_attempt_id: str | None = None,
        explicit_claim_execution_release_sha256: str | None = None,
        explicit_claim_inner_workflow_id: str | None = None,
        explicit_claim_proposal_bundle_id: str | None = None,
        explicit_claim_result_bundle_id: str | None = None,
        explicit_claim_result_decision_id: str | None = None,
        explicit_claim_failure_terminal_id: str | None = None,
        claim_direction_entry_id: str | None = None,
        claim_direction_access_decision_id: str | None = None,
        claim_direction_access_cancellation_id: str | None = None,
        claim_direction_attempt_id: str | None = None,
        claim_direction_execution_release_sha256: str | None = None,
        claim_direction_inner_workflow_ids_sha256: str | None = None,
        claim_direction_proposal_bundle_id: str | None = None,
        claim_direction_result_bundle_id: str | None = None,
        claim_direction_result_decision_id: str | None = None,
        claim_direction_failure_terminal_id: str | None = None,
        claim_direction_batch_digest: str | None = None,
        task_completion_route: str | None = None,
        focused_plan_compilation_id: str | None = None,
        delivery_scope_authoring_packet_id: str | None = None,
        delivery_scope_contract_id: str | None = None,
        delivery_scope_approval_workflow_id: str | None = None,
        coverage_epoch_id: str | None = None,
        coverage_matrix_id: str | None = None,
        report_writing_packet_id: str | None = None,
        report_workflow_id: str | None = None,
        approved_report_result_id: str | None = None,
        terminal_workflow_id: str | None = None,
        terminal_decision_id: str | None = None,
        task_completion_selection_id: str | None = None,
        task_completion_replan_decision_id: str | None = None,
    ) -> ControlEvent:
        previous = state.events[-1] if state.events else None
        previous_line = (
            _canonical_bytes(previous.to_dict(), "Cannot canonicalize prior event")
            if previous is not None
            else None
        )
        payload: dict[str, Any] = {
            "schema_version": schema_version,
            "event_id": "",
            "task_id": state.session.task_id,
            "control_revision": state.control_revision + 1,
            "event_kind": event_kind.value,
            "occurred_at_utc": _runtime_timestamp(self._now),
            "previous_event_id": previous.event_id if previous is not None else None,
            "previous_event_sha256": (
                hashlib.sha256(previous_line).hexdigest() if previous_line is not None else None
            ),
            "session_artifact": session_artifact,
            "action_type": action_type.value if action_type is not None else None,
            "action_key_sha256": action_key_sha256,
            "payload_sha256": payload_sha256,
            "provider_config_identity_sha256": provider_config_identity_sha256,
            "child_attempt_label": child_attempt_label,
            "decision_recorded_at_utc": decision_recorded_at_utc,
            "source_action_intent_event_id": source_action_intent_event_id,
            "child_result_type": child_result_type,
            "child_result_id": child_result_id,
            "child_artifact": child_artifact,
        }
        if schema_version in {"2.0.0", "3.0.0"}:
            payload.update(
                {
                    "plan_id": plan_id,
                    "work_node_id": work_node_id,
                    "attempt_number": attempt_number,
                    "execution_release_sha256": execution_release_sha256,
                    "prior_outcome_id": prior_outcome_id,
                }
            )
        if schema_version in _HOST_SCHEMA_VERSIONS or schema_version == "12.0.0":
            payload.update(
                {
                    "model_executor_identity_sha256": (model_executor_identity_sha256),
                    "model_action_request_artifact": (model_action_request_artifact),
                    "model_action_receipt_artifact": (model_action_receipt_artifact),
                }
            )
        if schema_version == "6.0.0":
            payload.update(
                {
                    "evidence_entry_bundle_id": evidence_entry_bundle_id,
                    "evidence_network_decision_id": evidence_network_decision_id,
                    "evidence_network_attempt_id": evidence_network_attempt_id,
                    "evidence_attempt_generation": evidence_attempt_generation,
                    "evidence_execution_release_sha256": (evidence_execution_release_sha256),
                }
            )
        if schema_version == "7.0.0":
            payload.update(
                {
                    "model_executor_identity_sha256": (model_executor_identity_sha256),
                    "model_action_request_artifact": (model_action_request_artifact),
                    "model_action_receipt_artifact": (model_action_receipt_artifact),
                    "relevance_entry_id": relevance_entry_id,
                    "relevance_access_decision_id": (relevance_access_decision_id),
                    "relevance_access_cancellation_id": (relevance_access_cancellation_id),
                    "relevance_attempt_id": relevance_attempt_id,
                    "relevance_execution_release_sha256": (relevance_execution_release_sha256),
                    "relevance_proposal_bundle_id": (relevance_proposal_bundle_id),
                    "relevance_result_bundle_id": relevance_result_bundle_id,
                    "relevance_result_decision_id": (relevance_result_decision_id),
                }
            )
        if schema_version == "8.0.0":
            payload.update(
                {
                    "model_executor_identity_sha256": (model_executor_identity_sha256),
                    "model_action_request_artifact": (model_action_request_artifact),
                    "model_action_receipt_artifact": (model_action_receipt_artifact),
                    "explicit_claim_entry_id": explicit_claim_entry_id,
                    "explicit_claim_access_decision_id": (explicit_claim_access_decision_id),
                    "explicit_claim_access_cancellation_id": (
                        explicit_claim_access_cancellation_id
                    ),
                    "explicit_claim_attempt_id": explicit_claim_attempt_id,
                    "explicit_claim_execution_release_sha256": (
                        explicit_claim_execution_release_sha256
                    ),
                    "explicit_claim_inner_workflow_id": (explicit_claim_inner_workflow_id),
                    "explicit_claim_proposal_bundle_id": (explicit_claim_proposal_bundle_id),
                    "explicit_claim_result_bundle_id": (explicit_claim_result_bundle_id),
                    "explicit_claim_result_decision_id": (explicit_claim_result_decision_id),
                    "explicit_claim_failure_terminal_id": (explicit_claim_failure_terminal_id),
                }
            )
        if schema_version == "9.0.0":
            payload.update(
                {
                    "model_executor_identity_sha256": (model_executor_identity_sha256),
                    "model_action_request_artifact": (model_action_request_artifact),
                    "model_action_receipt_artifact": (model_action_receipt_artifact),
                    "claim_direction_entry_id": claim_direction_entry_id,
                    "claim_direction_access_decision_id": (claim_direction_access_decision_id),
                    "claim_direction_access_cancellation_id": (
                        claim_direction_access_cancellation_id
                    ),
                    "claim_direction_attempt_id": claim_direction_attempt_id,
                    "claim_direction_execution_release_sha256": (
                        claim_direction_execution_release_sha256
                    ),
                    "claim_direction_inner_workflow_ids_sha256": (
                        claim_direction_inner_workflow_ids_sha256
                    ),
                    "claim_direction_proposal_bundle_id": (claim_direction_proposal_bundle_id),
                    "claim_direction_result_bundle_id": (claim_direction_result_bundle_id),
                    "claim_direction_result_decision_id": (claim_direction_result_decision_id),
                    "claim_direction_failure_terminal_id": (claim_direction_failure_terminal_id),
                    "claim_direction_batch_digest": claim_direction_batch_digest,
                }
            )
        if schema_version == "11.0.0":
            payload.update(
                {
                    "model_executor_identity_sha256": model_executor_identity_sha256,
                    "model_action_request_artifact": model_action_request_artifact,
                    "model_action_receipt_artifact": model_action_receipt_artifact,
                }
            )
        if schema_version == "10.0.0":
            payload.update(
                {
                    "model_executor_identity_sha256": model_executor_identity_sha256,
                    "model_action_request_artifact": model_action_request_artifact,
                    "model_action_receipt_artifact": model_action_receipt_artifact,
                    "task_completion_route": task_completion_route,
                    "focused_plan_compilation_id": focused_plan_compilation_id,
                    "delivery_scope_authoring_packet_id": (delivery_scope_authoring_packet_id),
                    "delivery_scope_contract_id": delivery_scope_contract_id,
                    "delivery_scope_approval_workflow_id": (delivery_scope_approval_workflow_id),
                    "coverage_epoch_id": coverage_epoch_id,
                    "coverage_matrix_id": coverage_matrix_id,
                    "report_writing_packet_id": report_writing_packet_id,
                    "report_workflow_id": report_workflow_id,
                    "approved_report_result_id": approved_report_result_id,
                    "terminal_workflow_id": terminal_workflow_id,
                    "terminal_decision_id": terminal_decision_id,
                    "task_completion_selection_id": task_completion_selection_id,
                    "task_completion_replan_decision_id": (task_completion_replan_decision_id),
                }
            )
        event_hash = hashlib.sha256(
            _canonical_bytes(payload, "Cannot canonicalize control event identity")
        ).hexdigest()
        payload["event_id"] = f"control_event_{event_hash[:16]}"
        self._validate_event_schema(payload)
        return ControlEvent.from_dict(payload)

    def _append_event_unlocked(self, event: ControlEvent) -> None:
        content = _canonical_bytes(event.to_dict(), "Cannot canonicalize control event")
        _reject_sensitive_fields(content)
        path = self._events_path(event.task_id)
        descriptor: int | None = None
        try:
            descriptor = os.open(
                path,
                os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0),
            )
            metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(metadata.st_mode)
                or metadata.st_nlink != 1
                or stat.S_IMODE(metadata.st_mode) & 0o077
            ):
                raise ResearchTaskControlStoreError(
                    "Control event log is not a private regular file"
                )
            os.lseek(descriptor, 0, os.SEEK_END)
            view = memoryview(content)
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("short write")
                view = view[written:]
            os.fsync(descriptor)
            fsync_directory(path.parent)
        except OSError as error:
            raise ResearchTaskControlStoreError("Cannot append control event") from error
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def _validate_session(
        self,
        session: ResearchTaskSession,
        expected_task_id: str,
    ) -> None:
        if session.schema_version != "1.0.0":
            raise ResearchTaskControlStoreError("Unsupported control session schema version")
        if session.coordinator_contract_version not in SUPPORTED_COORDINATOR_CONTRACT_VERSIONS:
            raise ResearchTaskControlStoreError("Unsupported coordinator contract version")
        if session.task_id != expected_task_id:
            raise ResearchTaskControlStoreError(
                "Control session task identity does not match its path"
            )
        _validate_task_id(session.task_id)
        if not re.fullmatch(r"control_session_[0-9a-f]{16}", session.control_session_id):
            raise ResearchTaskControlStoreError("Control session ID is invalid")
        if not session.normalized_request or session.normalized_request != _normalize_text(
            session.normalized_request
        ):
            raise ResearchTaskControlStoreError("Control session request is not normalized")
        expected_request_hash = hashlib.sha256(
            session.normalized_request.encode("utf-8")
        ).hexdigest()
        if session.request_sha256 != expected_request_hash:
            raise ResearchTaskControlStoreError(
                "Control session request hash failed integrity check"
            )
        if session.input_mode != _normalize_label(session.input_mode, "input_mode"):
            raise ResearchTaskControlStoreError("Control session input mode is not normalized")
        if session.input_mode not in _INPUT_MODES:
            raise ResearchTaskControlStoreError("Control session input mode is unsupported")
        if session.conversation_context != _normalize_text(
            session.conversation_context,
            allow_empty=True,
        ):
            raise ResearchTaskControlStoreError("Control session context is not normalized")
        if session.conversation_context not in _CONVERSATION_CONTEXTS:
            raise ResearchTaskControlStoreError("Control session context is unsupported")
        _validate_utc_datetime(session.created_at_utc, "created_at_utc")
        identity = {
            "conversation_context": session.conversation_context,
            "created_at_utc": session.created_at_utc,
            "input_mode": session.input_mode,
            "normalized_request": session.normalized_request,
            "request_sha256": session.request_sha256,
            "task_id": session.task_id,
        }
        if (session.coordinator_contract_version in M5_COORDINATOR_CONTRACT_VERSIONS
                or session.coordinator_contract_version == CLAIM_GATED_COORDINATOR_CONTRACT_VERSION):
            identity["coordinator_contract_version"] = session.coordinator_contract_version
        expected_session_id = (
            "control_session_"
            + hashlib.sha256(
                _canonical_bytes(identity, "Cannot canonicalize control session identity")
            ).hexdigest()[:16]
        )
        if session.control_session_id != expected_session_id:
            raise ResearchTaskControlStoreError("Control session ID failed integrity check")

    def _validate_event_identity(
        self,
        event: ControlEvent,
        *,
        task_id: str,
        revision: int,
        previous_event: ControlEvent | None,
        previous_line: bytes | None,
    ) -> None:
        if event.task_id != task_id or event.control_revision != revision:
            raise ResearchTaskControlStoreError(
                "Control event identity does not match its log position"
            )
        _validate_utc_datetime(event.occurred_at_utc, "occurred_at_utc")
        payload = event.to_dict()
        stored_id = payload["event_id"]
        payload["event_id"] = ""
        expected_id = (
            "control_event_"
            + hashlib.sha256(
                _canonical_bytes(payload, "Cannot canonicalize control event identity")
            ).hexdigest()[:16]
        )
        if stored_id != expected_id:
            raise ResearchTaskControlStoreError("Control event ID failed integrity check")
        expected_previous_id = previous_event.event_id if previous_event else None
        expected_previous_hash = (
            hashlib.sha256(previous_line).hexdigest() if previous_line is not None else None
        )
        if (
            event.previous_event_id != expected_previous_id
            or event.previous_event_sha256 != expected_previous_hash
        ):
            raise ResearchTaskControlStoreError("Control event hash chain failed integrity check")

    def _validate_event_sequence(
        self,
        events: tuple[ControlEvent, ...],
        session: ResearchTaskSession,
    ) -> None:
        if not events or events[0].event_kind is not ControlEventKind.SESSION_STARTED:
            raise ResearchTaskControlStoreError("Control event log must begin with SESSION_STARTED")
        expected_session_content = _canonical_bytes(
            session.to_dict(),
            "Cannot canonicalize control session",
        )
        expected_session_artifact = artifact_reference(
            artifact_type="research_task_control_session",
            relative_path=self._session_path(session.task_id)
            .relative_to(self._runs_root)
            .as_posix(),
            content=expected_session_content,
        )
        if events[0].session_artifact != expected_session_artifact:
            raise ResearchTaskControlStoreError(
                "SESSION_STARTED does not bind the exact control session"
            )
        pending: ControlEvent | None = None
        completed_bootstrap: list[ControlAction] = []
        semantic_dispatch_bound = False
        semantic_dispatch_failed = False
        evidence_branch_state: str | None = None
        relevance_branch_state: str | None = None
        explicit_claim_branch_state: str | None = None
        claim_direction_branch_state: str | None = None
        task_completion_stage = 0
        f2_sequence = m5_f2_sequence(session.coordinator_contract_version)
        coverage_matrix_bound = False
        report_stage = 0
        terminal_workflow_bound = False
        terminal_decision_bound = False
        last_cancellation_resolution_id: str | None = None
        event_ids: set[str] = set()
        for event in events:
            if event.event_id in event_ids:
                raise ResearchTaskControlStoreError("Duplicate control event ID")
            event_ids.add(event.event_id)
            if event.schema_version == "10.0.0":
                if session.coordinator_contract_version not in M5_COORDINATOR_CONTRACT_VERSIONS:
                    raise ResearchTaskControlStoreError(
                        "Control event v10 requires a supported M5 coordinator contract"
                    )
            elif event.schema_version == "11.0.0":
                if (
                    session.coordinator_contract_version
                    not in M5_SEMANTIC_DISPATCH_CONTRACT_VERSIONS
                ):
                    raise ResearchTaskControlStoreError(
                        "Control event v11 requires coordinator contract m5-0.2.0"
                    )
            elif event.action_type in M5_TASK_COMPLETION_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "M5 task-completion actions require control event v10"
                )
            if event.event_kind is ControlEventKind.SESSION_STARTED:
                if event is not events[0]:
                    raise ResearchTaskControlStoreError("SESSION_STARTED can occur only once")
                if event.schema_version != "1.0.0":
                    raise ResearchTaskControlStoreError(
                        "SESSION_STARTED must retain the historical v1 schema"
                    )
                continue
            if event.event_kind is ControlEventKind.ACTION_INTENT:
                if pending is not None:
                    raise ResearchTaskControlStoreError("Control action sequence is invalid")
                if semantic_dispatch_failed:
                    raise ResearchTaskControlStoreError(
                        "Semantic dispatch failure terminal forbids further actions"
                    )
                if event.schema_version == "11.0.0":
                    if (
                        event.action_type is not ControlAction.CLASSIFY_REQUEST
                        or semantic_dispatch_bound
                        or completed_bootstrap
                    ):
                        raise ResearchTaskControlStoreError(
                            "Semantic dispatch classification is out of order"
                        )
                elif event.schema_version == "10.0.0":
                    if event.action_type in M5_F2_ACTIONS:
                        if (
                            task_completion_stage >= len(f2_sequence)
                            or event.action_type is not f2_sequence[task_completion_stage]
                        ):
                            raise ResearchTaskControlStoreError(
                                "M5 F2 control actions are out of order"
                            )
                    elif event.action_type in M5_F3_ACTIONS:
                        if task_completion_stage != len(f2_sequence):
                            raise ResearchTaskControlStoreError(
                                "M5 F3 action requires one complete E2n round"
                            )
                    elif event.action_type in M5_F4_ACTIONS:
                        if (
                            task_completion_stage != len(f2_sequence)
                            or not coverage_matrix_bound
                        ):
                            raise ResearchTaskControlStoreError(
                                "M5 F4 action requires one complete E2n round and "
                                "one bound E2o coverage matrix"
                            )
                        if event.action_type is not ControlAction.SELECT_APPROVED_REPORT and (
                            report_stage >= len(M5_F4_SEQUENCE)
                            or event.action_type is not M5_F4_SEQUENCE[report_stage]
                        ):
                            raise ResearchTaskControlStoreError(
                                "M5 F4 control actions are out of order"
                            )
                    elif event.action_type in M5_F5_ACTIONS:
                        if (
                            task_completion_stage != len(f2_sequence)
                            or not coverage_matrix_bound
                            or terminal_decision_bound
                        ):
                            raise ResearchTaskControlStoreError(
                                "M5 F5 action requires one complete E2n round, one bound "
                                "E2o matrix, and no prior terminal decision"
                            )
                        if (
                            event.action_type is ControlAction.DECIDE_RESEARCH_TASK_TERMINAL
                        ) is not terminal_workflow_bound:
                            raise ResearchTaskControlStoreError(
                                "M5 F5 terminal decision order is invalid"
                            )
                        if (
                            event.task_completion_replan_decision_id is not None
                            and event.task_completion_replan_decision_id
                            != last_cancellation_resolution_id
                        ):
                            raise ResearchTaskControlStoreError(
                                "M5 F5 cancellation route does not bind the exact execution resolution"
                            )
                    else:
                        raise ResearchTaskControlStoreError("Control event v10 action is not open")
                elif claim_direction_branch_state is not None:
                    expected_claim_direction_actions = {
                        "ENTRY_REQUIRED": frozenset({ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY}),
                        "MODEL_ACCESS_DECISION_REQUIRED": frozenset(
                            {ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS}
                        ),
                        "ACCESS_APPROVED": frozenset(
                            {
                                ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS,
                                ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
                            }
                        ),
                        "PROPOSAL_BOUND": frozenset(
                            {ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW}
                        ),
                        "RESULT_DECISION_REQUIRED": frozenset(
                            {ControlAction.DECIDE_CLAIM_DIRECTION_RESULT}
                        ),
                    }.get(claim_direction_branch_state)
                    if (
                        expected_claim_direction_actions is None
                        or event.schema_version != "9.0.0"
                        or event.action_type not in expected_claim_direction_actions
                    ):
                        raise ResearchTaskControlStoreError(
                            "Claim Direction control actions are out of order"
                        )
                elif explicit_claim_branch_state is not None:
                    expected_explicit_claim_actions = {
                        "ENTRY_REQUIRED": frozenset({ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY}),
                        "MODEL_ACCESS_DECISION_REQUIRED": frozenset(
                            {ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS}
                        ),
                        "ACCESS_APPROVED": frozenset(
                            {
                                ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS,
                                ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
                            }
                        ),
                        "PROPOSAL_BOUND": frozenset(
                            {ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW}
                        ),
                        "RESULT_DECISION_REQUIRED": frozenset(
                            {ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT}
                        ),
                    }.get(explicit_claim_branch_state)
                    if (
                        expected_explicit_claim_actions is None
                        or event.schema_version != "8.0.0"
                        or event.action_type not in expected_explicit_claim_actions
                    ):
                        raise ResearchTaskControlStoreError(
                            "Explicit Claim control actions are out of order"
                        )
                elif relevance_branch_state is not None:
                    expected_relevance_actions = {
                        "ENTRY_REQUIRED": frozenset({ControlAction.PREPARE_RELEVANCE_ENTRY}),
                        "MODEL_ACCESS_DECISION_REQUIRED": frozenset(
                            {ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS}
                        ),
                        "SCREENING_APPROVED": frozenset(
                            {
                                ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
                                ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
                            }
                        ),
                        "PROPOSAL_BOUND": frozenset(
                            {ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW}
                        ),
                        "RESULT_DECISION_REQUIRED": frozenset(
                            {ControlAction.DECIDE_RELEVANCE_RESULT}
                        ),
                    }.get(relevance_branch_state)
                    if (
                        expected_relevance_actions is None
                        or event.schema_version != "7.0.0"
                        or event.action_type not in expected_relevance_actions
                    ):
                        raise ResearchTaskControlStoreError(
                            "Relevance control actions are out of order"
                        )
                elif evidence_branch_state is not None:
                    expected_evidence_action = {
                        "DECISION_REQUIRED": (ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS),
                        "APPROVED": ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
                    }.get(evidence_branch_state)
                    if (
                        expected_evidence_action is None
                        or event.schema_version != "6.0.0"
                        or event.action_type is not expected_evidence_action
                    ):
                        raise ResearchTaskControlStoreError(
                            "Evidence network control actions are out of order"
                        )
                elif (
                    event.action_type is ControlAction.AUTHOR_EVIDENCE_ENTRY
                    and completed_bootstrap == [ControlAction.DECOMPOSE]
                ):
                    if event.schema_version != "5.0.0":
                        raise ResearchTaskControlStoreError(
                            "Evidence-entry authoring requires control event v5"
                        )
                elif len(completed_bootstrap) < len(_ACTION_ORDER):
                    expected_bootstrap_action = _ACTION_ORDER[len(completed_bootstrap)]
                    permitted_schema_versions = (
                        {"1.0.0", "4.0.0"}
                        if expected_bootstrap_action in _HOST_BOOTSTRAP_ACTIONS
                        else {"1.0.0"}
                    )
                    if (
                        event.schema_version not in permitted_schema_versions
                        or event.action_type is not expected_bootstrap_action
                    ):
                        raise ResearchTaskControlStoreError(
                            "Control bootstrap actions are out of order"
                        )
                elif not (
                    (event.schema_version == "2.0.0" and event.action_type in _M4B_ACTIONS)
                    or (event.schema_version == "3.0.0" and event.action_type in _M4C_ACTIONS)
                ):
                    raise ResearchTaskControlStoreError(
                        "Post-bootstrap control action version is invalid"
                    )
                self._validate_intent_options(
                    action_type=event.action_type,
                    provider_config_identity_sha256=(event.provider_config_identity_sha256),
                    decision_recorded_at_utc=event.decision_recorded_at_utc,
                    schema_version=event.schema_version,
                    plan_id=event.plan_id,
                    work_node_id=event.work_node_id,
                    attempt_number=event.attempt_number,
                    execution_release_sha256=event.execution_release_sha256,
                    prior_outcome_id=event.prior_outcome_id,
                    model_executor_identity_sha256=(event.model_executor_identity_sha256),
                    model_action_request_artifact=(event.model_action_request_artifact),
                    model_action_receipt_artifact=(event.model_action_receipt_artifact),
                    evidence_entry_bundle_id=event.evidence_entry_bundle_id,
                    evidence_network_decision_id=event.evidence_network_decision_id,
                    evidence_network_attempt_id=event.evidence_network_attempt_id,
                    evidence_attempt_generation=event.evidence_attempt_generation,
                    evidence_execution_release_sha256=(event.evidence_execution_release_sha256),
                    relevance_entry_id=event.relevance_entry_id,
                    relevance_access_decision_id=(event.relevance_access_decision_id),
                    relevance_access_cancellation_id=(event.relevance_access_cancellation_id),
                    relevance_attempt_id=event.relevance_attempt_id,
                    relevance_execution_release_sha256=(event.relevance_execution_release_sha256),
                    relevance_proposal_bundle_id=(event.relevance_proposal_bundle_id),
                    relevance_result_bundle_id=event.relevance_result_bundle_id,
                    relevance_result_decision_id=(event.relevance_result_decision_id),
                    explicit_claim_entry_id=event.explicit_claim_entry_id,
                    explicit_claim_access_decision_id=(event.explicit_claim_access_decision_id),
                    explicit_claim_access_cancellation_id=(
                        event.explicit_claim_access_cancellation_id
                    ),
                    explicit_claim_attempt_id=event.explicit_claim_attempt_id,
                    explicit_claim_execution_release_sha256=(
                        event.explicit_claim_execution_release_sha256
                    ),
                    explicit_claim_inner_workflow_id=(event.explicit_claim_inner_workflow_id),
                    explicit_claim_proposal_bundle_id=(event.explicit_claim_proposal_bundle_id),
                    explicit_claim_result_bundle_id=(event.explicit_claim_result_bundle_id),
                    explicit_claim_result_decision_id=(event.explicit_claim_result_decision_id),
                    explicit_claim_failure_terminal_id=(event.explicit_claim_failure_terminal_id),
                    claim_direction_entry_id=event.claim_direction_entry_id,
                    claim_direction_access_decision_id=(event.claim_direction_access_decision_id),
                    claim_direction_access_cancellation_id=(
                        event.claim_direction_access_cancellation_id
                    ),
                    claim_direction_attempt_id=event.claim_direction_attempt_id,
                    claim_direction_execution_release_sha256=(
                        event.claim_direction_execution_release_sha256
                    ),
                    claim_direction_inner_workflow_ids_sha256=(
                        event.claim_direction_inner_workflow_ids_sha256
                    ),
                    claim_direction_proposal_bundle_id=(event.claim_direction_proposal_bundle_id),
                    claim_direction_result_bundle_id=(event.claim_direction_result_bundle_id),
                    claim_direction_result_decision_id=(event.claim_direction_result_decision_id),
                    claim_direction_failure_terminal_id=(event.claim_direction_failure_terminal_id),
                    claim_direction_batch_digest=event.claim_direction_batch_digest,
                    task_completion_route=event.task_completion_route,
                    focused_plan_compilation_id=event.focused_plan_compilation_id,
                    delivery_scope_authoring_packet_id=(event.delivery_scope_authoring_packet_id),
                    delivery_scope_contract_id=event.delivery_scope_contract_id,
                    delivery_scope_approval_workflow_id=(event.delivery_scope_approval_workflow_id),
                    coverage_epoch_id=event.coverage_epoch_id,
                    coverage_matrix_id=event.coverage_matrix_id,
                    report_writing_packet_id=event.report_writing_packet_id,
                    report_workflow_id=event.report_workflow_id,
                    approved_report_result_id=event.approved_report_result_id,
                    terminal_workflow_id=event.terminal_workflow_id,
                    terminal_decision_id=event.terminal_decision_id,
                    task_completion_selection_id=event.task_completion_selection_id,
                    task_completion_replan_decision_id=(event.task_completion_replan_decision_id),
                )
                if event.model_action_request_artifact is not None:
                    self._validate_child_artifact_reference(
                        event.model_action_request_artifact,
                        task_id=event.task_id,
                    )
                    if event.schema_version in {"7.0.0", "8.0.0", "9.0.0"}:
                        self._verify_child_artifact(
                            event.model_action_request_artifact,
                            task_id=event.task_id,
                        )
                expected_action_key, expected_attempt_label = _action_identity_for_session(
                    session=session,
                    action_type=event.action_type,
                    payload_sha256=str(event.payload_sha256),
                    provider_config_identity_sha256=(event.provider_config_identity_sha256),
                    decision_recorded_at_utc=event.decision_recorded_at_utc,
                    plan_id=event.plan_id,
                    work_node_id=event.work_node_id,
                    attempt_number=event.attempt_number,
                    execution_release_sha256=(event.execution_release_sha256),
                    prior_outcome_id=event.prior_outcome_id,
                    schema_version=event.schema_version,
                    model_executor_identity_sha256=(event.model_executor_identity_sha256),
                    evidence_entry_bundle_id=event.evidence_entry_bundle_id,
                    evidence_network_decision_id=event.evidence_network_decision_id,
                    evidence_network_attempt_id=event.evidence_network_attempt_id,
                    evidence_attempt_generation=event.evidence_attempt_generation,
                    evidence_execution_release_sha256=(event.evidence_execution_release_sha256),
                    relevance_entry_id=event.relevance_entry_id,
                    relevance_access_decision_id=(event.relevance_access_decision_id),
                    relevance_access_cancellation_id=(event.relevance_access_cancellation_id),
                    relevance_attempt_id=event.relevance_attempt_id,
                    relevance_execution_release_sha256=(event.relevance_execution_release_sha256),
                    relevance_proposal_bundle_id=(event.relevance_proposal_bundle_id),
                    relevance_result_bundle_id=event.relevance_result_bundle_id,
                    relevance_result_decision_id=(event.relevance_result_decision_id),
                    explicit_claim_entry_id=event.explicit_claim_entry_id,
                    explicit_claim_access_decision_id=(event.explicit_claim_access_decision_id),
                    explicit_claim_access_cancellation_id=(
                        event.explicit_claim_access_cancellation_id
                    ),
                    explicit_claim_attempt_id=event.explicit_claim_attempt_id,
                    explicit_claim_execution_release_sha256=(
                        event.explicit_claim_execution_release_sha256
                    ),
                    explicit_claim_inner_workflow_id=(event.explicit_claim_inner_workflow_id),
                    explicit_claim_proposal_bundle_id=(event.explicit_claim_proposal_bundle_id),
                    explicit_claim_result_bundle_id=(event.explicit_claim_result_bundle_id),
                    explicit_claim_result_decision_id=(event.explicit_claim_result_decision_id),
                    explicit_claim_failure_terminal_id=(event.explicit_claim_failure_terminal_id),
                    claim_direction_entry_id=event.claim_direction_entry_id,
                    claim_direction_access_decision_id=(event.claim_direction_access_decision_id),
                    claim_direction_access_cancellation_id=(
                        event.claim_direction_access_cancellation_id
                    ),
                    claim_direction_attempt_id=event.claim_direction_attempt_id,
                    claim_direction_execution_release_sha256=(
                        event.claim_direction_execution_release_sha256
                    ),
                    claim_direction_inner_workflow_ids_sha256=(
                        event.claim_direction_inner_workflow_ids_sha256
                    ),
                    claim_direction_proposal_bundle_id=(event.claim_direction_proposal_bundle_id),
                    claim_direction_result_bundle_id=(event.claim_direction_result_bundle_id),
                    claim_direction_result_decision_id=(event.claim_direction_result_decision_id),
                    claim_direction_failure_terminal_id=(event.claim_direction_failure_terminal_id),
                    claim_direction_batch_digest=event.claim_direction_batch_digest,
                    task_completion_route=event.task_completion_route,
                    focused_plan_compilation_id=event.focused_plan_compilation_id,
                    delivery_scope_authoring_packet_id=(event.delivery_scope_authoring_packet_id),
                    delivery_scope_contract_id=event.delivery_scope_contract_id,
                    delivery_scope_approval_workflow_id=(event.delivery_scope_approval_workflow_id),
                    coverage_epoch_id=event.coverage_epoch_id,
                    coverage_matrix_id=event.coverage_matrix_id,
                    report_writing_packet_id=event.report_writing_packet_id,
                    report_workflow_id=event.report_workflow_id,
                    approved_report_result_id=event.approved_report_result_id,
                    terminal_workflow_id=event.terminal_workflow_id,
                    terminal_decision_id=event.terminal_decision_id,
                    task_completion_selection_id=event.task_completion_selection_id,
                    task_completion_replan_decision_id=(event.task_completion_replan_decision_id),
                )
                if (
                    event.action_key_sha256 != expected_action_key
                    or event.child_attempt_label != expected_attempt_label
                ):
                    raise ResearchTaskControlStoreError(
                        "Control action identity failed deterministic replay"
                    )
                pending = event
                continue
            if pending is None or event.source_action_intent_event_id != pending.event_id:
                raise ResearchTaskControlStoreError(
                    "Control binding does not match an open action intent"
                )
            if event.child_artifact is None:
                raise ResearchTaskControlStoreError("Control binding is missing its child Artifact")
            if event.schema_version != pending.schema_version:
                raise ResearchTaskControlStoreError(
                    "Control binding schema does not match its action intent"
                )
            if pending.schema_version in _HOST_SCHEMA_VERSIONS:
                if event.model_action_receipt_artifact is None:
                    raise ResearchTaskControlStoreError(
                        "Host control binding is missing its receipt Artifact"
                    )
                self._validate_child_artifact_reference(
                    event.model_action_receipt_artifact,
                    task_id=event.task_id,
                )
            if pending.schema_version == "11.0.0":
                failure_terminal = event.child_result_type == "semantic_dispatch_failure_terminal"
                if failure_terminal and event.model_action_receipt_artifact is not None:
                    raise ResearchTaskControlStoreError(
                        "Semantic dispatch failure binding cannot carry a receipt"
                    )
                if not failure_terminal and event.model_action_receipt_artifact is None:
                    raise ResearchTaskControlStoreError(
                        "Successful semantic dispatch binding is missing its receipt Artifact"
                    )
                if event.model_action_receipt_artifact is not None:
                    self._validate_child_artifact_reference(
                        event.model_action_receipt_artifact,
                        task_id=event.task_id,
                    )
            if pending.schema_version == "10.0.0" and pending.action_type in _M5_MODEL_ACTIONS:
                cancellation_binding = (
                    event.child_result_type == "task_completion_model_action_cancellation"
                )
                if cancellation_binding and event.model_action_receipt_artifact is not None:
                    raise ResearchTaskControlStoreError(
                        "M5 cancellation binding cannot carry a model receipt"
                    )
                if not cancellation_binding and event.model_action_receipt_artifact is None:
                    raise ResearchTaskControlStoreError(
                        "M5 model binding is missing its receipt Artifact"
                    )
                if event.model_action_receipt_artifact is not None:
                    self._verify_child_artifact(
                        event.model_action_receipt_artifact,
                        task_id=event.task_id,
                    )
            if pending.schema_version == "7.0.0" and pending.action_type in _RELEVANCE_HOST_ACTIONS:
                failure_terminal = event.child_result_type == ("relevance_attempt_failure_terminal")
                if not failure_terminal and event.model_action_receipt_artifact is None:
                    raise ResearchTaskControlStoreError(
                        "Relevance Host binding is missing its receipt Artifact"
                    )
            if (
                pending.schema_version == "8.0.0"
                and pending.action_type in _EXPLICIT_CLAIM_HOST_ACTIONS
            ):
                failure_terminal = event.child_result_type == (
                    "explicit_claim_attempt_failure_terminal"
                )
                if not failure_terminal and event.model_action_receipt_artifact is None:
                    raise ResearchTaskControlStoreError(
                        "Explicit Claim Host binding is missing its receipt Artifact"
                    )
                if event.model_action_receipt_artifact is not None:
                    self._verify_child_artifact(
                        event.model_action_receipt_artifact,
                        task_id=event.task_id,
                    )
            if (
                pending.schema_version == "9.0.0"
                and pending.action_type in _CLAIM_DIRECTION_HOST_ACTIONS
            ):
                failure_terminal = event.child_result_type == (
                    "claim_direction_attempt_failure_terminal"
                )
                if not failure_terminal and event.model_action_receipt_artifact is None:
                    raise ResearchTaskControlStoreError(
                        "Claim Direction Host binding is missing its receipt Artifact"
                    )
                if event.model_action_receipt_artifact is not None:
                    self._verify_child_artifact(
                        event.model_action_receipt_artifact,
                        task_id=event.task_id,
                    )
            if pending.schema_version == "3.0.0" and (
                pending.action_type is not ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS
                or event.child_result_type != "work_node_input_binding"
                or not re.fullmatch(
                    r"input_binding_[0-9a-f]{16}",
                    str(event.child_result_id),
                )
                or event.child_artifact.get("artifact_type") != "work_node_input_binding"
            ):
                raise ResearchTaskControlStoreError(
                    "M4c control binding does not bind a WorkNodeInputBinding child"
                )
            if pending.schema_version == "5.0.0" and (
                pending.action_type is not ControlAction.AUTHOR_EVIDENCE_ENTRY
                or event.child_result_type != "evidence_entry_bundle"
                or not re.fullmatch(
                    r"evidence_entry_[0-9a-f]{16}",
                    str(event.child_result_id),
                )
                or event.child_artifact.get("artifact_type") != "evidence_entry_artifact_index"
            ):
                raise ResearchTaskControlStoreError(
                    "M4f control binding does not bind an EvidenceEntry bundle"
                )
            if pending.schema_version == "6.0.0":
                if pending.action_type is ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS:
                    if (
                        event.child_result_type != "evidence_network_researcher_decision"
                        or not re.fullmatch(
                            r"evidence_network_decision_[0-9a-f]{16}",
                            str(event.child_result_id),
                        )
                        or event.child_artifact.get("artifact_type")
                        != "evidence_network_researcher_decision"
                    ):
                        raise ResearchTaskControlStoreError(
                            "M4g decision binding has the wrong child identity"
                        )
                    decision_payload = self._verify_child_artifact(
                        event.child_artifact,
                        task_id=event.task_id,
                    )
                    if (
                        decision_payload.get("decision_id") != event.child_result_id
                        or decision_payload.get("task_id") != event.task_id
                        or decision_payload.get("evidence_entry_bundle_id")
                        != pending.evidence_entry_bundle_id
                        or decision_payload.get("action") not in {"APPROVE", "REJECT"}
                    ):
                        raise ResearchTaskControlStoreError(
                            "M4g decision Artifact differs from its control intent"
                        )
                    evidence_branch_state = (
                        "APPROVED" if decision_payload["action"] == "APPROVE" else "REJECTED"
                    )
                elif pending.action_type is (ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION):
                    if (
                        event.child_result_type != "evidence_network_terminal"
                        or not re.fullmatch(
                            r"evidence_network_terminal_[0-9a-f]{16}",
                            str(event.child_result_id),
                        )
                        or event.child_artifact.get("artifact_type") != "evidence_network_terminal"
                    ):
                        raise ResearchTaskControlStoreError(
                            "M4g terminal binding has the wrong child identity"
                        )
                    terminal_payload = self._verify_child_artifact(
                        event.child_artifact,
                        task_id=event.task_id,
                    )
                    if (
                        terminal_payload.get("terminal_id") != event.child_result_id
                        or terminal_payload.get("task_id") != event.task_id
                        or terminal_payload.get("attempt_id") != pending.evidence_network_attempt_id
                        or terminal_payload.get("execution_release_sha256")
                        != pending.evidence_execution_release_sha256
                        or terminal_payload.get("decision_id")
                        != pending.evidence_network_decision_id
                    ):
                        raise ResearchTaskControlStoreError(
                            "M4g terminal Artifact differs from its control intent"
                        )
                    evidence_branch_state = "TERMINAL_BOUND"
                    if _is_m4h_prospective_terminal(terminal_payload):
                        relevance_branch_state = "ENTRY_REQUIRED"
            if pending.schema_version == "7.0.0":
                relevance_payload = self._validate_relevance_binding(
                    intent=pending,
                    child_result_type=str(event.child_result_type),
                    child_result_id=str(event.child_result_id),
                    child_artifact=event.child_artifact,
                    task_id=event.task_id,
                )
                if event.child_result_type == "relevance_attempt_failure_terminal":
                    relevance_branch_state = "HARD_BLOCKED"
                elif pending.action_type is ControlAction.PREPARE_RELEVANCE_ENTRY:
                    relevance_branch_state = "MODEL_ACCESS_DECISION_REQUIRED"
                elif pending.action_type is (ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS):
                    relevance_branch_state = (
                        "SCREENING_APPROVED"
                        if relevance_payload["action"] == "APPROVE"
                        else "MODEL_ACCESS_REJECTED"
                    )
                elif pending.action_type is (ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS):
                    relevance_branch_state = "MODEL_ACCESS_CANCELLED"
                elif pending.action_type is ControlAction.EXECUTE_RELEVANCE_PROPOSAL:
                    relevance_branch_state = "PROPOSAL_BOUND"
                elif pending.action_type is (ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW):
                    relevance_branch_state = "RESULT_DECISION_REQUIRED"
                elif pending.action_type is ControlAction.DECIDE_RELEVANCE_RESULT:
                    if relevance_payload["action"] == "ACCEPT":
                        relevance_branch_state = None
                        explicit_claim_branch_state = "ENTRY_REQUIRED"
                    else:
                        relevance_branch_state = "RESULT_REJECTED"
            if pending.schema_version == "8.0.0":
                explicit_payload = self._validate_explicit_claim_binding(
                    intent=pending,
                    child_result_type=str(event.child_result_type),
                    child_result_id=str(event.child_result_id),
                    child_artifact=event.child_artifact,
                    task_id=event.task_id,
                )
                if event.child_result_type == ("explicit_claim_attempt_failure_terminal"):
                    explicit_claim_branch_state = "HARD_BLOCKED"
                elif pending.action_type is (ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY):
                    explicit_claim_branch_state = "MODEL_ACCESS_DECISION_REQUIRED"
                elif pending.action_type is (ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS):
                    explicit_claim_branch_state = (
                        "ACCESS_APPROVED"
                        if explicit_payload["action"] == "APPROVE"
                        else "MODEL_ACCESS_REJECTED"
                    )
                elif pending.action_type is (ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS):
                    explicit_claim_branch_state = "MODEL_ACCESS_CANCELLED"
                elif pending.action_type is (ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL):
                    explicit_claim_branch_state = "PROPOSAL_BOUND"
                elif pending.action_type is (
                    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
                ):
                    explicit_claim_branch_state = "RESULT_DECISION_REQUIRED"
                elif pending.action_type is (ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT):
                    if explicit_payload["action"] == "ACCEPT":
                        explicit_claim_branch_state = None
                        claim_direction_branch_state = "ENTRY_REQUIRED"
                    else:
                        explicit_claim_branch_state = "RESULT_REJECTED"
            if pending.schema_version == "9.0.0":
                claim_direction_payload = self._validate_claim_direction_binding(
                    intent=pending,
                    child_result_type=str(event.child_result_type),
                    child_result_id=str(event.child_result_id),
                    child_artifact=event.child_artifact,
                    task_id=event.task_id,
                )
                if event.child_result_type == ("claim_direction_attempt_failure_terminal"):
                    claim_direction_branch_state = "HARD_BLOCKED"
                elif pending.action_type is (ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY):
                    claim_direction_branch_state = "MODEL_ACCESS_DECISION_REQUIRED"
                elif pending.action_type is (ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS):
                    claim_direction_branch_state = (
                        "ACCESS_APPROVED"
                        if claim_direction_payload["action"] == "APPROVE"
                        else "MODEL_ACCESS_REJECTED"
                    )
                elif pending.action_type is (ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS):
                    claim_direction_branch_state = "MODEL_ACCESS_CANCELLED"
                elif pending.action_type is (ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL):
                    claim_direction_branch_state = "PROPOSAL_BOUND"
                elif pending.action_type is (ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW):
                    claim_direction_branch_state = "RESULT_DECISION_REQUIRED"
                elif pending.action_type is (ControlAction.DECIDE_CLAIM_DIRECTION_RESULT):
                    claim_direction_branch_state = {
                        "ACCEPT": "RESULT_ACCEPTED",
                        "ACCEPT_NO_ELIGIBLE_OUTPUT": ("RESULT_ACCEPTED_NO_ELIGIBLE_OUTPUT"),
                        "REJECT": "RESULT_REJECTED",
                    }[claim_direction_payload["action"]]
            if pending.schema_version == "10.0.0":
                task_completion_payload = self._validate_m5_binding(
                    intent=pending,
                    child_result_type=str(event.child_result_type),
                    child_result_id=str(event.child_result_id),
                    child_artifact=event.child_artifact,
                    task_id=event.task_id,
                )
                if (
                    pending.action_type in M5_F2_ACTIONS
                    and event.child_result_type != "task_completion_model_action_cancellation"
                ):
                    task_completion_stage += 1
                elif pending.action_type is ControlAction.ADJUDICATE_EXECUTION_COVERAGE:
                    coverage_matrix_bound = True
                elif (
                    pending.action_type in M5_F4_SEQUENCE
                    and event.child_result_type != "task_completion_model_action_cancellation"
                ):
                    report_stage += 1
                    if (
                        pending.action_type is ControlAction.DECIDE_REPORT_RESULT
                        and task_completion_payload.get("status")
                        != ("FULL_RESEARCH_TASK_REPORT_APPROVED")
                    ):
                        report_stage = 0
                elif (
                    pending.action_type is ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION
                    and task_completion_payload.get("action") == "CREATE_SUCCESSOR_DELIVERY_SCOPE"
                ):
                    task_completion_stage = 0
                    coverage_matrix_bound = False
                    report_stage = 0
                elif (
                    pending.action_type is ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION
                    and task_completion_payload.get("action") == "CANCEL_TASK"
                ):
                    last_cancellation_resolution_id = str(task_completion_payload["decision_id"])
                elif pending.action_type in {
                    ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
                    ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
                }:
                    terminal_workflow_bound = True
                elif pending.action_type is ControlAction.DECIDE_RESEARCH_TASK_TERMINAL:
                    terminal_decision_bound = True
            if pending.schema_version == "11.0.0":
                self._validate_semantic_dispatch_binding(
                    intent=pending,
                    child_result_type=str(event.child_result_type),
                    child_result_id=str(event.child_result_id),
                    child_artifact=event.child_artifact,
                    task_id=event.task_id,
                )
                semantic_dispatch_bound = True
                semantic_dispatch_failed = (
                    event.child_result_type == "semantic_dispatch_failure_terminal"
                )
            self._validate_child_artifact_reference(
                event.child_artifact,
                task_id=event.task_id,
            )
            if pending.action_type is ControlAction.AUTHOR_EVIDENCE_ENTRY:
                evidence_branch_state = "DECISION_REQUIRED"
            elif (
                len(completed_bootstrap) < len(_ACTION_ORDER)
                and pending.action_type
                not in _EVIDENCE_NETWORK_ACTIONS
                | _RELEVANCE_ACTIONS
                | _EXPLICIT_CLAIM_ACTIONS
                | _CLAIM_DIRECTION_ACTIONS
                | _M5_SEMANTIC_DISPATCH_ACTIONS
                | _M5_OPEN_ACTIONS
            ):
                completed_bootstrap.append(pending.action_type)  # type: ignore[arg-type]
            pending = None

    def _validate_intent_options(
        self,
        *,
        action_type: ControlAction,
        provider_config_identity_sha256: str | None,
        decision_recorded_at_utc: str | None,
        schema_version: str,
        plan_id: str | None,
        work_node_id: str | None,
        attempt_number: int | None,
        execution_release_sha256: str | None,
        prior_outcome_id: str | None,
        model_executor_identity_sha256: str | None = None,
        model_action_request_artifact: Mapping[str, Any] | None = None,
        model_action_receipt_artifact: Mapping[str, Any] | None = None,
        allow_missing_request_artifact: bool = False,
        evidence_entry_bundle_id: str | None = None,
        evidence_network_decision_id: str | None = None,
        evidence_network_attempt_id: str | None = None,
        evidence_attempt_generation: int | None = None,
        evidence_execution_release_sha256: str | None = None,
        relevance_entry_id: str | None = None,
        relevance_access_decision_id: str | None = None,
        relevance_access_cancellation_id: str | None = None,
        relevance_attempt_id: str | None = None,
        relevance_execution_release_sha256: str | None = None,
        relevance_proposal_bundle_id: str | None = None,
        relevance_result_bundle_id: str | None = None,
        relevance_result_decision_id: str | None = None,
        explicit_claim_entry_id: str | None = None,
        explicit_claim_access_decision_id: str | None = None,
        explicit_claim_access_cancellation_id: str | None = None,
        explicit_claim_attempt_id: str | None = None,
        explicit_claim_execution_release_sha256: str | None = None,
        explicit_claim_inner_workflow_id: str | None = None,
        explicit_claim_proposal_bundle_id: str | None = None,
        explicit_claim_result_bundle_id: str | None = None,
        explicit_claim_result_decision_id: str | None = None,
        explicit_claim_failure_terminal_id: str | None = None,
        claim_direction_entry_id: str | None = None,
        claim_direction_access_decision_id: str | None = None,
        claim_direction_access_cancellation_id: str | None = None,
        claim_direction_attempt_id: str | None = None,
        claim_direction_execution_release_sha256: str | None = None,
        claim_direction_inner_workflow_ids_sha256: str | None = None,
        claim_direction_proposal_bundle_id: str | None = None,
        claim_direction_result_bundle_id: str | None = None,
        claim_direction_result_decision_id: str | None = None,
        claim_direction_failure_terminal_id: str | None = None,
        claim_direction_batch_digest: str | None = None,
        task_completion_route: str | None = None,
        focused_plan_compilation_id: str | None = None,
        delivery_scope_authoring_packet_id: str | None = None,
        delivery_scope_contract_id: str | None = None,
        delivery_scope_approval_workflow_id: str | None = None,
        coverage_epoch_id: str | None = None,
        coverage_matrix_id: str | None = None,
        report_writing_packet_id: str | None = None,
        report_workflow_id: str | None = None,
        approved_report_result_id: str | None = None,
        terminal_workflow_id: str | None = None,
        terminal_decision_id: str | None = None,
        task_completion_selection_id: str | None = None,
        task_completion_replan_decision_id: str | None = None,
    ) -> None:
        evidence_fields = (
            evidence_entry_bundle_id,
            evidence_network_decision_id,
            evidence_network_attempt_id,
            evidence_attempt_generation,
            evidence_execution_release_sha256,
        )
        relevance_fields = (
            relevance_entry_id,
            relevance_access_decision_id,
            relevance_access_cancellation_id,
            relevance_attempt_id,
            relevance_execution_release_sha256,
            relevance_proposal_bundle_id,
            relevance_result_bundle_id,
            relevance_result_decision_id,
        )
        explicit_claim_fields = (
            explicit_claim_entry_id,
            explicit_claim_access_decision_id,
            explicit_claim_access_cancellation_id,
            explicit_claim_attempt_id,
            explicit_claim_execution_release_sha256,
            explicit_claim_inner_workflow_id,
            explicit_claim_proposal_bundle_id,
            explicit_claim_result_bundle_id,
            explicit_claim_result_decision_id,
            explicit_claim_failure_terminal_id,
        )
        claim_direction_fields = (
            claim_direction_entry_id,
            claim_direction_access_decision_id,
            claim_direction_access_cancellation_id,
            claim_direction_attempt_id,
            claim_direction_execution_release_sha256,
            claim_direction_inner_workflow_ids_sha256,
            claim_direction_proposal_bundle_id,
            claim_direction_result_bundle_id,
            claim_direction_result_decision_id,
            claim_direction_failure_terminal_id,
            claim_direction_batch_digest,
        )
        task_completion_fields = (
            task_completion_route,
            focused_plan_compilation_id,
            delivery_scope_authoring_packet_id,
            delivery_scope_contract_id,
            delivery_scope_approval_workflow_id,
            coverage_epoch_id,
            coverage_matrix_id,
            report_writing_packet_id,
            report_workflow_id,
            approved_report_result_id,
            terminal_workflow_id,
            terminal_decision_id,
            task_completion_selection_id,
            task_completion_replan_decision_id,
        )
        if schema_version == "11.0.0":
            if action_type is not ControlAction.CLASSIFY_REQUEST:
                raise ResearchTaskControlStoreError(
                    "Control event v11 permits only CLASSIFY_REQUEST"
                )
            if any(
                value is not None
                for value in (
                    provider_config_identity_sha256,
                    decision_recorded_at_utc,
                    plan_id,
                    work_node_id,
                    attempt_number,
                    execution_release_sha256,
                    prior_outcome_id,
                    model_action_receipt_artifact,
                )
                + evidence_fields
                + relevance_fields
                + explicit_claim_fields
                + claim_direction_fields
                + task_completion_fields
            ):
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch intent contains fields from another control contract"
                )
            if model_executor_identity_sha256 is None:
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch action requires an executor identity"
                )
            _validate_sha256(
                model_executor_identity_sha256,
                "model_executor_identity_sha256",
            )
            if model_action_request_artifact is None and not allow_missing_request_artifact:
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch action requires a request Artifact"
                )
            return
        elif schema_version == "10.0.0":
            if action_type not in _M5_OPEN_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "Control event v10 action is not open in the current M5 gate"
                )
            if any(
                value is not None
                for value in (
                    provider_config_identity_sha256,
                    plan_id,
                    work_node_id,
                    attempt_number,
                    execution_release_sha256,
                    prior_outcome_id,
                    model_action_receipt_artifact,
                )
                + evidence_fields
                + relevance_fields
                + explicit_claim_fields
                + claim_direction_fields
            ):
                raise ResearchTaskControlStoreError(
                    "M5 F2 intent contains fields from another control contract"
                )
            host_action = action_type in _M5_MODEL_ACTIONS
            if host_action:
                if model_executor_identity_sha256 is None:
                    raise ResearchTaskControlStoreError(
                        "M5 model action requires an executor identity"
                    )
                _validate_sha256(
                    model_executor_identity_sha256,
                    "model_executor_identity_sha256",
                )
                if model_action_request_artifact is None and not allow_missing_request_artifact:
                    raise ResearchTaskControlStoreError(
                        "M5 model action requires a request Artifact"
                    )
            elif any(
                value is not None
                for value in (
                    model_executor_identity_sha256,
                    model_action_request_artifact,
                )
            ):
                raise ResearchTaskControlStoreError("M5 non-model action cannot set model fields")
            if action_type in M5_F2_ACTIONS:
                if task_completion_route not in {"NORMAL", "REPLAN"}:
                    raise ResearchTaskControlStoreError(
                        "M5 F2 action requires NORMAL or REPLAN route"
                    )
                if any(
                    value is not None
                    for value in (
                        coverage_epoch_id,
                        coverage_matrix_id,
                        report_writing_packet_id,
                        report_workflow_id,
                        approved_report_result_id,
                        terminal_workflow_id,
                        terminal_decision_id,
                        task_completion_selection_id,
                    )
                ):
                    raise ResearchTaskControlStoreError("M5 F2 action contains E2o identities")
                normal_presence = {
                    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: (
                        False, True, False, False,
                    ),
                    ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING: (
                        True,
                        False,
                        False,
                        False,
                    ),
                    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: (
                        True,
                        True,
                        False,
                        False,
                    ),
                    ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW: (
                        False,
                        False,
                        True,
                        False,
                    ),
                    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: (
                        False,
                        False,
                        True,
                        True,
                    ),
                    ControlAction.DECIDE_DELIVERY_SCOPE_RESULT: (
                        False,
                        False,
                        True,
                        True,
                    ),
                }[action_type]
                replan_presence = {
                    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: (
                        False, True, False, False,
                    ),
                    ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING: (
                        True,
                        False,
                        True,
                        False,
                    ),
                    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: (
                        True,
                        True,
                        True,
                        False,
                    ),
                    ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW: (
                        False,
                        False,
                        True,
                        False,
                    ),
                    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: (
                        False,
                        False,
                        True,
                        True,
                    ),
                    ControlAction.DECIDE_DELIVERY_SCOPE_RESULT: (
                        False,
                        False,
                        True,
                        True,
                    ),
                }[action_type]
                actual_presence = tuple(
                    value is not None
                    for value in (
                        focused_plan_compilation_id,
                        delivery_scope_authoring_packet_id,
                        delivery_scope_contract_id,
                        delivery_scope_approval_workflow_id,
                    )
                )
                expected_presence = (
                    normal_presence if task_completion_route == "NORMAL" else replan_presence
                )
                if actual_presence != expected_presence:
                    raise ResearchTaskControlStoreError(
                        "M5 F2 action has incomplete or excess source identities"
                    )
                if (task_completion_route == "REPLAN") is (
                    task_completion_replan_decision_id is None
                ):
                    raise ResearchTaskControlStoreError(
                        "Only a REPLAN E2n round binds an execution-resolution decision"
                    )
            elif action_type in M5_F3_ACTIONS:
                if any(
                    value is not None
                    for value in (
                        focused_plan_compilation_id,
                        delivery_scope_authoring_packet_id,
                        delivery_scope_approval_workflow_id,
                        report_writing_packet_id,
                        report_workflow_id,
                        approved_report_result_id,
                        terminal_workflow_id,
                        terminal_decision_id,
                    )
                ):
                    raise ResearchTaskControlStoreError("M5 F3 action contains E2n-only identities")
                expected = {
                    ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH: (
                        "NORMAL",
                        True,
                        False,
                        False,
                        False,
                        False,
                    ),
                    ControlAction.SELECT_COVERAGE_EPOCH: (
                        "AMBIGUITY_SELECTION",
                        True,
                        True,
                        False,
                        False,
                        False,
                    ),
                    ControlAction.ADJUDICATE_EXECUTION_COVERAGE: (
                        task_completion_route,
                        True,
                        True,
                        False,
                        task_completion_route == "AMBIGUITY_SELECTION",
                        False,
                    ),
                    ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION: (
                        "REPLAN",
                        True,
                        True,
                        True,
                        False,
                        False,
                    ),
                }[action_type]
                (
                    expected_route,
                    require_contract,
                    require_epoch,
                    require_matrix,
                    require_selection,
                    require_replan_decision,
                ) = expected
                if (
                    task_completion_route != expected_route
                    or (delivery_scope_contract_id is not None) is not require_contract
                    or (coverage_epoch_id is not None) is not (require_epoch)
                    or (coverage_matrix_id is not None) is not require_matrix
                    or (task_completion_selection_id is not None) is not require_selection
                    or (task_completion_replan_decision_id is not None)
                    is not require_replan_decision
                ):
                    raise ResearchTaskControlStoreError(
                        "M5 F3 action has incomplete or excess source identities"
                    )
            elif action_type in M5_F4_ACTIONS:
                if any(
                    value is not None
                    for value in (
                        focused_plan_compilation_id,
                        delivery_scope_authoring_packet_id,
                        delivery_scope_approval_workflow_id,
                        terminal_workflow_id,
                        terminal_decision_id,
                        task_completion_selection_id,
                        task_completion_replan_decision_id,
                    )
                ):
                    raise ResearchTaskControlStoreError(
                        "M5 F4 action contains identities from another completion family"
                    )
                expected = {
                    ControlAction.CAPTURE_REPORT_WRITING_INPUTS: (
                        "NORMAL",
                        False,
                        False,
                        False,
                    ),
                    ControlAction.SUBMIT_REPORT_PROPOSAL: (
                        "NORMAL",
                        True,
                        False,
                        False,
                    ),
                    ControlAction.FINALIZE_REPORT_REVIEW: (
                        "NORMAL",
                        True,
                        True,
                        False,
                    ),
                    ControlAction.DECIDE_REPORT_RESULT: (
                        "NORMAL",
                        True,
                        True,
                        False,
                    ),
                    ControlAction.SELECT_APPROVED_REPORT: (
                        "AMBIGUITY_SELECTION",
                        False,
                        True,
                        True,
                    ),
                }[action_type]
                expected_route, require_packet, require_workflow, require_result = expected
                if (
                    task_completion_route != expected_route
                    or delivery_scope_contract_id is None
                    or coverage_epoch_id is None
                    or coverage_matrix_id is None
                    or (report_writing_packet_id is not None) is not require_packet
                    or (report_workflow_id is not None) is not require_workflow
                    or (approved_report_result_id is not None) is not require_result
                ):
                    raise ResearchTaskControlStoreError(
                        "M5 F4 action has incomplete or excess source identities"
                    )
            else:
                if any(
                    value is not None
                    for value in (
                        focused_plan_compilation_id,
                        delivery_scope_authoring_packet_id,
                        delivery_scope_approval_workflow_id,
                        task_completion_selection_id,
                        terminal_decision_id,
                    )
                ):
                    raise ResearchTaskControlStoreError(
                        "M5 F5 action contains identities from another completion family"
                    )
                expected = {
                    ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION: (
                        "NORMAL",
                        True,
                        False,
                    ),
                    ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION: (
                        "BLOCKED_NO_REPORT",
                        False,
                        False,
                    ),
                    ControlAction.DECIDE_RESEARCH_TASK_TERMINAL: (
                        task_completion_route,
                        task_completion_route == "NORMAL",
                        True,
                    ),
                }[action_type]
                expected_route, require_report, require_terminal_workflow = expected
                if (
                    task_completion_route != expected_route
                    or task_completion_route not in {"NORMAL", "BLOCKED_NO_REPORT"}
                    or delivery_scope_contract_id is None
                    or coverage_epoch_id is None
                    or coverage_matrix_id is None
                    or (report_writing_packet_id is not None) is not require_report
                    or (report_workflow_id is not None) is not require_report
                    or (approved_report_result_id is not None) is not require_report
                    or (terminal_workflow_id is not None) is not require_terminal_workflow
                    or (
                        task_completion_route == "NORMAL"
                        and task_completion_replan_decision_id is not None
                    )
                ):
                    raise ResearchTaskControlStoreError(
                        "M5 F5 action has incomplete, excess, or route-mismatched identities"
                    )
            for value, field_name in (
                (focused_plan_compilation_id, "focused_plan_compilation_id"),
                (delivery_scope_authoring_packet_id, "delivery_scope_authoring_packet_id"),
                (delivery_scope_contract_id, "delivery_scope_contract_id"),
                (
                    delivery_scope_approval_workflow_id,
                    "delivery_scope_approval_workflow_id",
                ),
                (coverage_epoch_id, "coverage_epoch_id"),
                (coverage_matrix_id, "coverage_matrix_id"),
                (report_writing_packet_id, "report_writing_packet_id"),
                (report_workflow_id, "report_workflow_id"),
                (approved_report_result_id, "approved_report_result_id"),
                (terminal_workflow_id, "terminal_workflow_id"),
                (terminal_decision_id, "terminal_decision_id"),
                (task_completion_selection_id, "task_completion_selection_id"),
                (
                    task_completion_replan_decision_id,
                    "task_completion_replan_decision_id",
                ),
            ):
                if value is not None:
                    _validate_identity_label(value, field_name)
            researcher_action = action_type in {
                ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
                ControlAction.SELECT_COVERAGE_EPOCH,
                ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
                ControlAction.DECIDE_REPORT_RESULT,
                ControlAction.SELECT_APPROVED_REPORT,
                ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
            }
            if researcher_action is (decision_recorded_at_utc is None):
                raise ResearchTaskControlStoreError(
                    "M5 researcher decision requires its exact decision time"
                )
            return
        if any(value is not None for value in task_completion_fields):
            raise ResearchTaskControlStoreError(
                "Historical control actions cannot set task-completion fields"
            )
        if schema_version == "9.0.0":
            if action_type not in _CLAIM_DIRECTION_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "Control event v9 permits only Claim Direction actions"
                )
            if any(
                value is not None
                for value in evidence_fields + relevance_fields + explicit_claim_fields
            ):
                raise ResearchTaskControlStoreError(
                    "Claim Direction action cannot set earlier-stage fields"
                )
            if any(
                value is not None
                for value in (
                    provider_config_identity_sha256,
                    decision_recorded_at_utc,
                    plan_id,
                    work_node_id,
                    attempt_number,
                    execution_release_sha256,
                    prior_outcome_id,
                    model_action_receipt_artifact,
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Claim Direction action has unsupported legacy intent options"
                )
            host_action = action_type in _CLAIM_DIRECTION_HOST_ACTIONS
            if host_action:
                if model_executor_identity_sha256 is None:
                    raise ResearchTaskControlStoreError(
                        "Claim Direction Host action requires an executor identity"
                    )
                _validate_sha256(
                    model_executor_identity_sha256,
                    "model_executor_identity_sha256",
                )
                if model_action_request_artifact is None and not allow_missing_request_artifact:
                    raise ResearchTaskControlStoreError(
                        "Claim Direction Host action requires a request Artifact"
                    )
            elif any(
                value is not None
                for value in (
                    model_executor_identity_sha256,
                    model_action_request_artifact,
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Non-Host Claim Direction action cannot set model fields"
                )
            _validate_claim_direction_intent_identity(
                action_type=action_type,
                claim_direction_entry_id=claim_direction_entry_id,
                claim_direction_access_decision_id=(claim_direction_access_decision_id),
                claim_direction_access_cancellation_id=(claim_direction_access_cancellation_id),
                claim_direction_attempt_id=claim_direction_attempt_id,
                claim_direction_execution_release_sha256=(claim_direction_execution_release_sha256),
                claim_direction_inner_workflow_ids_sha256=(
                    claim_direction_inner_workflow_ids_sha256
                ),
                claim_direction_proposal_bundle_id=(claim_direction_proposal_bundle_id),
                claim_direction_result_bundle_id=claim_direction_result_bundle_id,
                claim_direction_result_decision_id=(claim_direction_result_decision_id),
                claim_direction_failure_terminal_id=(claim_direction_failure_terminal_id),
                claim_direction_batch_digest=claim_direction_batch_digest,
            )
            return
        if schema_version == "8.0.0":
            if action_type not in _EXPLICIT_CLAIM_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "Control event v8 permits only Explicit Claim actions"
                )
            if any(
                value is not None
                for value in evidence_fields + relevance_fields + claim_direction_fields
            ):
                raise ResearchTaskControlStoreError(
                    "Explicit Claim action cannot set earlier-stage fields"
                )
            if any(
                value is not None
                for value in (
                    provider_config_identity_sha256,
                    decision_recorded_at_utc,
                    plan_id,
                    work_node_id,
                    attempt_number,
                    execution_release_sha256,
                    prior_outcome_id,
                    model_action_receipt_artifact,
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Explicit Claim action has unsupported legacy intent options"
                )
            host_action = action_type in _EXPLICIT_CLAIM_HOST_ACTIONS
            if host_action:
                if model_executor_identity_sha256 is None:
                    raise ResearchTaskControlStoreError(
                        "Explicit Claim Host action requires an executor identity"
                    )
                _validate_sha256(
                    model_executor_identity_sha256,
                    "model_executor_identity_sha256",
                )
                if model_action_request_artifact is None and not allow_missing_request_artifact:
                    raise ResearchTaskControlStoreError(
                        "Explicit Claim Host action requires a request Artifact"
                    )
            elif any(
                value is not None
                for value in (
                    model_executor_identity_sha256,
                    model_action_request_artifact,
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Non-Host Explicit Claim action cannot set model fields"
                )
            _validate_explicit_claim_intent_identity(
                action_type=action_type,
                explicit_claim_entry_id=explicit_claim_entry_id,
                explicit_claim_access_decision_id=(explicit_claim_access_decision_id),
                explicit_claim_access_cancellation_id=(explicit_claim_access_cancellation_id),
                explicit_claim_attempt_id=explicit_claim_attempt_id,
                explicit_claim_execution_release_sha256=(explicit_claim_execution_release_sha256),
                explicit_claim_inner_workflow_id=(explicit_claim_inner_workflow_id),
                explicit_claim_proposal_bundle_id=(explicit_claim_proposal_bundle_id),
                explicit_claim_result_bundle_id=explicit_claim_result_bundle_id,
                explicit_claim_result_decision_id=(explicit_claim_result_decision_id),
                explicit_claim_failure_terminal_id=(explicit_claim_failure_terminal_id),
            )
            return
        if schema_version == "7.0.0":
            if action_type not in _RELEVANCE_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "Control event v7 permits only Relevance actions"
                )
            if any(value is not None for value in evidence_fields):
                raise ResearchTaskControlStoreError(
                    "Relevance action cannot set Evidence network fields"
                )
            if any(
                value is not None
                for value in (
                    provider_config_identity_sha256,
                    decision_recorded_at_utc,
                    plan_id,
                    work_node_id,
                    attempt_number,
                    execution_release_sha256,
                    prior_outcome_id,
                    model_action_receipt_artifact,
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Relevance action has unsupported legacy intent options"
                )
            host_action = action_type in _RELEVANCE_HOST_ACTIONS
            if host_action:
                if model_executor_identity_sha256 is None:
                    raise ResearchTaskControlStoreError(
                        "Relevance Host action requires an executor identity"
                    )
                _validate_sha256(
                    model_executor_identity_sha256,
                    "model_executor_identity_sha256",
                )
                if model_action_request_artifact is None and not allow_missing_request_artifact:
                    raise ResearchTaskControlStoreError(
                        "Relevance Host action requires a request Artifact"
                    )
            elif any(
                value is not None
                for value in (
                    model_executor_identity_sha256,
                    model_action_request_artifact,
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Non-Host Relevance action cannot set model fields"
                )
            _validate_relevance_intent_identity(
                action_type=action_type,
                relevance_entry_id=relevance_entry_id,
                relevance_access_decision_id=relevance_access_decision_id,
                relevance_access_cancellation_id=(relevance_access_cancellation_id),
                relevance_attempt_id=relevance_attempt_id,
                relevance_execution_release_sha256=(relevance_execution_release_sha256),
                relevance_proposal_bundle_id=relevance_proposal_bundle_id,
                relevance_result_bundle_id=relevance_result_bundle_id,
                relevance_result_decision_id=relevance_result_decision_id,
            )
            return
        if schema_version == "6.0.0":
            if action_type not in _EVIDENCE_NETWORK_ACTIONS:
                raise ResearchTaskControlStoreError(
                    "Control event v6 permits only Evidence network actions"
                )
            if any(
                value is not None
                for value in (
                    provider_config_identity_sha256,
                    decision_recorded_at_utc,
                    plan_id,
                    work_node_id,
                    attempt_number,
                    execution_release_sha256,
                    prior_outcome_id,
                    model_executor_identity_sha256,
                    model_action_request_artifact,
                    model_action_receipt_artifact,
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Evidence network action has unsupported legacy intent options"
                )
            if not re.fullmatch(r"evidence_entry_[0-9a-f]{16}", str(evidence_entry_bundle_id)):
                raise ResearchTaskControlStoreError(
                    "Evidence network action requires an exact entry bundle"
                )
            if action_type is ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS:
                if any(value is not None for value in evidence_fields[1:]):
                    raise ResearchTaskControlStoreError(
                        "Evidence network decision intent may bind only the entry bundle"
                    )
                return
            if (
                not re.fullmatch(
                    r"evidence_network_decision_[0-9a-f]{16}",
                    str(evidence_network_decision_id),
                )
                or not re.fullmatch(
                    r"evidence_network_attempt_[0-9a-f]{16}",
                    str(evidence_network_attempt_id),
                )
                or evidence_attempt_generation != 1
                or evidence_execution_release_sha256 is None
            ):
                raise ResearchTaskControlStoreError(
                    "Evidence network execution intent is missing exact identity"
                )
            _validate_sha256(
                evidence_execution_release_sha256,
                "evidence_execution_release_sha256",
            )
            return
        if any(value is not None for value in explicit_claim_fields):
            raise ResearchTaskControlStoreError(
                "Historical control actions cannot set Explicit Claim fields"
            )
        if any(value is not None for value in relevance_fields):
            raise ResearchTaskControlStoreError(
                "Historical control actions cannot set Relevance fields"
            )
        if any(value is not None for value in evidence_fields):
            raise ResearchTaskControlStoreError(
                "Historical control actions cannot set Evidence network fields"
            )
        if schema_version in _HOST_SCHEMA_VERSIONS:
            allowed_actions = (
                _EVIDENCE_ENTRY_ACTIONS if schema_version == "5.0.0" else _HOST_BOOTSTRAP_ACTIONS
            )
            if action_type not in allowed_actions:
                raise ResearchTaskControlStoreError(
                    "Host control event action does not match its schema version"
                )
            if (
                provider_config_identity_sha256 is not None
                or decision_recorded_at_utc is not None
                or any(
                    value is not None
                    for value in (
                        plan_id,
                        work_node_id,
                        attempt_number,
                        execution_release_sha256,
                        prior_outcome_id,
                        model_action_receipt_artifact,
                    )
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Host model action has unsupported intent options"
                )
            if model_executor_identity_sha256 is None:
                raise ResearchTaskControlStoreError(
                    "Host model action requires an executor identity"
                )
            _validate_sha256(
                model_executor_identity_sha256,
                "model_executor_identity_sha256",
            )
            if model_action_request_artifact is None and not allow_missing_request_artifact:
                raise ResearchTaskControlStoreError("Host model action requires a request Artifact")
            return
        if any(
            value is not None
            for value in (
                model_executor_identity_sha256,
                model_action_request_artifact,
                model_action_receipt_artifact,
            )
        ):
            raise ResearchTaskControlStoreError(
                "Historical control actions cannot set Host handoff fields"
            )
        if schema_version == "3.0.0":
            if action_type not in _M4C_ACTIONS:
                raise ResearchTaskControlStoreError("Control event v3 permits only M4c actions")
            if (
                provider_config_identity_sha256 is not None
                or decision_recorded_at_utc is not None
                or attempt_number is not None
                or execution_release_sha256 is not None
                or prior_outcome_id is not None
            ):
                raise ResearchTaskControlStoreError(
                    "M4c binding action has unsupported intent options"
                )
            _validate_identity_label(plan_id, "plan_id")
            _validate_identity_label(work_node_id, "work_node_id")
            return
        if schema_version == "2.0.0":
            if action_type not in _M4B_ACTIONS:
                raise ResearchTaskControlStoreError("Control event v2 permits only M4b actions")
            if provider_config_identity_sha256 is not None or decision_recorded_at_utc is not None:
                raise ResearchTaskControlStoreError("M4b action cannot set bootstrap-only options")
            _validate_identity_label(plan_id, "plan_id")
            _validate_identity_label(work_node_id, "work_node_id")
            if (
                attempt_number is None
                or isinstance(attempt_number, bool)
                or not isinstance(attempt_number, int)
                or attempt_number < 1
            ):
                raise ResearchTaskControlStoreError("M4b action requires a positive attempt_number")
            if execution_release_sha256 is not None:
                _validate_sha256(
                    execution_release_sha256,
                    "execution_release_sha256",
                )
            if prior_outcome_id is not None:
                _validate_identity_label(prior_outcome_id, "prior_outcome_id")
            return
        if schema_version != "1.0.0" or action_type not in _ACTION_ORDER:
            raise ResearchTaskControlStoreError("Unsupported control action schema version")
        if any(
            value is not None
            for value in (
                plan_id,
                work_node_id,
                attempt_number,
                execution_release_sha256,
                prior_outcome_id,
            )
        ):
            raise ResearchTaskControlStoreError(
                "Historical M4a actions cannot set M4b identity fields"
            )
        if action_type in {ControlAction.DECOMPOSE, ControlAction.FOCUS_SELECT}:
            if provider_config_identity_sha256 is None:
                raise ResearchTaskControlStoreError(
                    "Provider-backed action requires a provider configuration identity"
                )
            _validate_sha256(
                provider_config_identity_sha256,
                "provider_config_identity_sha256",
            )
            if decision_recorded_at_utc is not None:
                raise ResearchTaskControlStoreError(
                    "Provider-backed action cannot set a researcher decision time"
                )
            return
        if provider_config_identity_sha256 is not None:
            raise ResearchTaskControlStoreError(
                "Focused-plan compilation cannot set a provider configuration identity"
            )
        if decision_recorded_at_utc is None:
            raise ResearchTaskControlStoreError(
                "Focused-plan compilation requires a fixed researcher decision time"
            )
        _validate_utc_datetime(
            decision_recorded_at_utc,
            "decision_recorded_at_utc",
        )

    def _expected_action(self, state: ControlState) -> ControlAction:
        if self._route_state(state).startswith("EVIDENCE_"):
            raise ResearchTaskControlStoreError(
                "Evidence-entry branch has no automatic next action"
            )
        completed = self._bootstrap_binding_count(state)
        if completed >= len(_ACTION_ORDER):
            raise ResearchTaskControlStoreError(
                "All coordinator bootstrap actions are already bound"
            )
        return _ACTION_ORDER[completed]

    def _bootstrap_binding_count(self, state: ControlState) -> int:
        completed = 0
        for event in state.events:
            if event.event_kind is not ControlEventKind.ACTION_BINDING:
                continue
            if completed >= len(_ACTION_ORDER):
                break
            intent = next(
                (
                    candidate
                    for candidate in state.events
                    if candidate.event_id == event.source_action_intent_event_id
                ),
                None,
            )
            if intent is not None and intent.action_type is ControlAction.CLASSIFY_REQUEST:
                continue
            if intent is None or intent.action_type is not _ACTION_ORDER[completed]:
                break
            completed += 1
        return completed

    def _bootstrap_complete(self, state: ControlState) -> bool:
        return self._route_state(state) == "ANALYSIS_BOOTSTRAP_COMPLETE"

    def _route_state(self, state: ControlState) -> str:
        bound_actions: list[ControlAction] = []
        bindings_by_action: dict[ControlAction, ControlEvent] = {}
        intents = {event.event_id: event for event in state.events}
        for event in state.events:
            if event.event_kind is not ControlEventKind.ACTION_BINDING:
                continue
            intent = intents.get(str(event.source_action_intent_event_id))
            if intent is not None and intent.action_type is not None:
                bound_actions.append(intent.action_type)
                bindings_by_action[intent.action_type] = event
        pending = state.pending_action_intent
        if pending is not None and pending.action_type in _CLAIM_DIRECTION_ACTIONS:
            return "CLAIM_DIRECTION_ACTION_PENDING"
        if pending is not None and pending.action_type in _EXPLICIT_CLAIM_ACTIONS:
            return "EXPLICIT_CLAIM_ACTION_PENDING"
        if pending is not None and pending.action_type in _RELEVANCE_ACTIONS:
            return "RELEVANCE_ACTION_PENDING"
        if pending is not None and pending.action_type is (
            ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS
        ):
            return "EVIDENCE_NETWORK_DECISION_PENDING"
        if pending is not None and pending.action_type is (
            ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION
        ):
            return "EVIDENCE_NETWORK_EXECUTION_PENDING"
        if bound_actions and bound_actions[-1] is (ControlAction.DECIDE_CLAIM_DIRECTION_RESULT):
            binding = bindings_by_action[ControlAction.DECIDE_CLAIM_DIRECTION_RESULT]
            decision = self._verify_child_artifact(
                binding.child_artifact or {},
                task_id=state.session.task_id,
            )
            outcome = {
                "ACCEPT": "CLAIM_DIRECTION_RESULT_ACCEPTED",
                "ACCEPT_NO_ELIGIBLE_OUTPUT": ("CLAIM_DIRECTION_RESULT_ACCEPTED_NO_ELIGIBLE_OUTPUT"),
                "REJECT": "CLAIM_DIRECTION_RESULT_REJECTED",
            }.get(decision.get("action"))
            if outcome is None:
                raise ResearchTaskControlStoreError(
                    "Claim Direction result decision action is invalid"
                )
            return outcome
        if bound_actions and bound_actions[-1] is (
            ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
        ):
            binding = bindings_by_action[ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW]
            return (
                "CLAIM_DIRECTION_ATTEMPT_HARD_BLOCKED"
                if binding.child_result_type == "claim_direction_attempt_failure_terminal"
                else "CLAIM_DIRECTION_RESULT_DECISION_REQUIRED"
            )
        if bound_actions and bound_actions[-1] is (
            ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
        ):
            binding = bindings_by_action[ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL]
            return (
                "CLAIM_DIRECTION_ATTEMPT_HARD_BLOCKED"
                if binding.child_result_type == "claim_direction_attempt_failure_terminal"
                else "CLAIM_DIRECTION_PROPOSAL_BOUND"
            )
        if bound_actions and bound_actions[-1] is (
            ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS
        ):
            return "CLAIM_DIRECTION_MODEL_ACCESS_CANCELLED"
        if bound_actions and bound_actions[-1] is (
            ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS
        ):
            binding = bindings_by_action[ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS]
            decision = self._verify_child_artifact(
                binding.child_artifact or {},
                task_id=state.session.task_id,
            )
            if decision.get("action") == "APPROVE":
                return "CLAIM_DIRECTION_ACCESS_APPROVED"
            if decision.get("action") == "REJECT":
                return "CLAIM_DIRECTION_MODEL_ACCESS_REJECTED"
            raise ResearchTaskControlStoreError("Claim Direction access decision action is invalid")
        if bound_actions and bound_actions[-1] is (ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY):
            return "CLAIM_DIRECTION_MODEL_ACCESS_DECISION_REQUIRED"
        if bound_actions and bound_actions[-1] is (ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT):
            binding = bindings_by_action[ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT]
            decision = self._verify_child_artifact(
                binding.child_artifact or {},
                task_id=state.session.task_id,
            )
            if decision.get("action") == "ACCEPT":
                return "EXPLICIT_CLAIM_RESULT_ACCEPTED"
            if decision.get("action") == "REJECT":
                return "EXPLICIT_CLAIM_RESULT_REJECTED"
            raise ResearchTaskControlStoreError("Explicit Claim result decision action is invalid")
        if bound_actions and bound_actions[-1] is (
            ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
        ):
            binding = bindings_by_action[ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW]
            return (
                "EXPLICIT_CLAIM_ATTEMPT_HARD_BLOCKED"
                if binding.child_result_type == "explicit_claim_attempt_failure_terminal"
                else "EXPLICIT_CLAIM_RESULT_DECISION_REQUIRED"
            )
        if bound_actions and bound_actions[-1] is (ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL):
            binding = bindings_by_action[ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL]
            return (
                "EXPLICIT_CLAIM_ATTEMPT_HARD_BLOCKED"
                if binding.child_result_type == "explicit_claim_attempt_failure_terminal"
                else "EXPLICIT_CLAIM_PROPOSAL_BOUND"
            )
        if bound_actions and bound_actions[-1] is (
            ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS
        ):
            return "EXPLICIT_CLAIM_MODEL_ACCESS_CANCELLED"
        if bound_actions and bound_actions[-1] is (
            ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS
        ):
            binding = bindings_by_action[ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS]
            decision = self._verify_child_artifact(
                binding.child_artifact or {},
                task_id=state.session.task_id,
            )
            if decision.get("action") == "APPROVE":
                return "EXPLICIT_CLAIM_ACCESS_APPROVED"
            if decision.get("action") == "REJECT":
                return "EXPLICIT_CLAIM_MODEL_ACCESS_REJECTED"
            raise ResearchTaskControlStoreError("Explicit Claim access decision action is invalid")
        if bound_actions and bound_actions[-1] is (ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY):
            return "EXPLICIT_CLAIM_MODEL_ACCESS_DECISION_REQUIRED"
        if bound_actions and bound_actions[-1] is (ControlAction.DECIDE_RELEVANCE_RESULT):
            binding = bindings_by_action[ControlAction.DECIDE_RELEVANCE_RESULT]
            decision = self._verify_child_artifact(
                binding.child_artifact or {},
                task_id=state.session.task_id,
            )
            if decision.get("action") == "ACCEPT":
                return "RELEVANCE_RESULT_ACCEPTED"
            if decision.get("action") == "REJECT":
                return "RELEVANCE_RESULT_REJECTED"
            raise ResearchTaskControlStoreError("Relevance result decision action is invalid")
        if bound_actions and bound_actions[-1] is (
            ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW
        ):
            binding = bindings_by_action[ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW]
            return (
                "RELEVANCE_ATTEMPT_HARD_BLOCKED"
                if binding.child_result_type == "relevance_attempt_failure_terminal"
                else "RELEVANCE_RESULT_DECISION_REQUIRED"
            )
        if bound_actions and bound_actions[-1] is (ControlAction.EXECUTE_RELEVANCE_PROPOSAL):
            binding = bindings_by_action[ControlAction.EXECUTE_RELEVANCE_PROPOSAL]
            return (
                "RELEVANCE_ATTEMPT_HARD_BLOCKED"
                if binding.child_result_type == "relevance_attempt_failure_terminal"
                else "RELEVANCE_PROPOSAL_BOUND"
            )
        if bound_actions and bound_actions[-1] is (ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS):
            return "RELEVANCE_MODEL_ACCESS_CANCELLED"
        if bound_actions and bound_actions[-1] is (ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS):
            binding = bindings_by_action[ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS]
            decision = self._verify_child_artifact(
                binding.child_artifact or {},
                task_id=state.session.task_id,
            )
            if decision.get("action") == "APPROVE":
                return "RELEVANCE_SCREENING_APPROVED"
            if decision.get("action") == "REJECT":
                return "RELEVANCE_MODEL_ACCESS_REJECTED"
            raise ResearchTaskControlStoreError("Relevance access decision action is invalid")
        if bound_actions and bound_actions[-1] is (ControlAction.PREPARE_RELEVANCE_ENTRY):
            return "RELEVANCE_MODEL_ACCESS_DECISION_REQUIRED"
        if bound_actions[-4:] == [
            ControlAction.DECOMPOSE,
            ControlAction.AUTHOR_EVIDENCE_ENTRY,
            ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
            ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
        ]:
            binding = bindings_by_action[ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION]
            terminal = self._verify_child_artifact(
                binding.child_artifact or {},
                task_id=state.session.task_id,
            )
            return (
                "M4H_PROSPECTIVE_TERMINAL"
                if _is_m4h_prospective_terminal(terminal)
                else "EVIDENCE_NETWORK_TERMINAL_BOUND"
            )
        if bound_actions[-3:] == [
            ControlAction.DECOMPOSE,
            ControlAction.AUTHOR_EVIDENCE_ENTRY,
            ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
        ]:
            binding = bindings_by_action[ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS]
            if binding.child_artifact is None:
                raise ResearchTaskControlStoreError(
                    "Evidence network decision binding is missing its Artifact"
                )
            decision = self._verify_child_artifact(
                binding.child_artifact,
                task_id=state.session.task_id,
            )
            if decision.get("action") == "APPROVE":
                return "EVIDENCE_NETWORK_APPROVED"
            if decision.get("action") == "REJECT":
                return "EVIDENCE_NETWORK_REJECTED"
            raise ResearchTaskControlStoreError("Evidence network decision action is invalid")
        if bound_actions[-2:] == [
            ControlAction.DECOMPOSE,
            ControlAction.AUTHOR_EVIDENCE_ENTRY,
        ]:
            return "EVIDENCE_ENTRY_BRANCH_BOUND_DECISION_REQUIRED"
        if self._bootstrap_binding_count(state) == len(_ACTION_ORDER):
            return "ANALYSIS_BOOTSTRAP_COMPLETE"
        return "ANALYSIS_BOOTSTRAP_INCOMPLETE"

    def _match_pending_intent(
        self,
        pending: ControlEvent,
        *,
        action_type: ControlAction,
        payload_sha256: str,
        provider_config_identity_sha256: str | None,
        decision_recorded_at_utc: str | None,
        plan_id: str | None,
        work_node_id: str | None,
        attempt_number: int | None,
        execution_release_sha256: str | None,
        prior_outcome_id: str | None,
        schema_version: str | None,
        model_executor_identity_sha256: str | None,
        model_action_request_artifact: Mapping[str, Any] | None,
        evidence_entry_bundle_id: str | None,
        evidence_network_decision_id: str | None,
        evidence_network_attempt_id: str | None,
        evidence_attempt_generation: int | None,
        evidence_execution_release_sha256: str | None,
        relevance_entry_id: str | None,
        relevance_access_decision_id: str | None,
        relevance_access_cancellation_id: str | None,
        relevance_attempt_id: str | None,
        relevance_execution_release_sha256: str | None,
        relevance_proposal_bundle_id: str | None,
        relevance_result_bundle_id: str | None,
        relevance_result_decision_id: str | None,
        explicit_claim_entry_id: str | None,
        explicit_claim_access_decision_id: str | None,
        explicit_claim_access_cancellation_id: str | None,
        explicit_claim_attempt_id: str | None,
        explicit_claim_execution_release_sha256: str | None,
        explicit_claim_inner_workflow_id: str | None,
        explicit_claim_proposal_bundle_id: str | None,
        explicit_claim_result_bundle_id: str | None,
        explicit_claim_result_decision_id: str | None,
        explicit_claim_failure_terminal_id: str | None,
        claim_direction_entry_id: str | None,
        claim_direction_access_decision_id: str | None,
        claim_direction_access_cancellation_id: str | None,
        claim_direction_attempt_id: str | None,
        claim_direction_execution_release_sha256: str | None,
        claim_direction_inner_workflow_ids_sha256: str | None,
        claim_direction_proposal_bundle_id: str | None,
        claim_direction_result_bundle_id: str | None,
        claim_direction_result_decision_id: str | None,
        claim_direction_failure_terminal_id: str | None,
        claim_direction_batch_digest: str | None,
        task_completion_route: str | None,
        focused_plan_compilation_id: str | None,
        delivery_scope_authoring_packet_id: str | None,
        delivery_scope_contract_id: str | None,
        delivery_scope_approval_workflow_id: str | None,
        coverage_epoch_id: str | None,
        coverage_matrix_id: str | None,
        report_writing_packet_id: str | None,
        report_workflow_id: str | None,
        approved_report_result_id: str | None,
        terminal_workflow_id: str | None,
        terminal_decision_id: str | None,
        task_completion_selection_id: str | None,
        task_completion_replan_decision_id: str | None,
    ) -> ControlEvent:
        if (
            pending.action_type is not action_type
            or pending.payload_sha256 != payload_sha256
            or pending.provider_config_identity_sha256 != provider_config_identity_sha256
            or pending.decision_recorded_at_utc != decision_recorded_at_utc
            or pending.plan_id != plan_id
            or pending.work_node_id != work_node_id
            or pending.attempt_number != attempt_number
            or pending.execution_release_sha256 != execution_release_sha256
            or pending.prior_outcome_id != prior_outcome_id
            or (schema_version is not None and pending.schema_version != schema_version)
            or (
                schema_version is None
                and pending.schema_version in _GENERIC_RESUME_EXCLUSION_SCHEMA_VERSIONS
            )
            or pending.model_executor_identity_sha256 != model_executor_identity_sha256
            or pending.model_action_request_artifact
            != (
                dict(model_action_request_artifact)
                if model_action_request_artifact is not None
                else None
            )
            or pending.evidence_entry_bundle_id != evidence_entry_bundle_id
            or pending.evidence_network_decision_id != evidence_network_decision_id
            or pending.evidence_network_attempt_id != evidence_network_attempt_id
            or pending.evidence_attempt_generation != evidence_attempt_generation
            or pending.evidence_execution_release_sha256 != evidence_execution_release_sha256
            or pending.relevance_entry_id != relevance_entry_id
            or pending.relevance_access_decision_id != relevance_access_decision_id
            or pending.relevance_access_cancellation_id != relevance_access_cancellation_id
            or pending.relevance_attempt_id != relevance_attempt_id
            or pending.relevance_execution_release_sha256 != relevance_execution_release_sha256
            or pending.relevance_proposal_bundle_id != relevance_proposal_bundle_id
            or pending.relevance_result_bundle_id != relevance_result_bundle_id
            or pending.relevance_result_decision_id != relevance_result_decision_id
            or pending.explicit_claim_entry_id != explicit_claim_entry_id
            or pending.explicit_claim_access_decision_id != explicit_claim_access_decision_id
            or pending.explicit_claim_access_cancellation_id
            != explicit_claim_access_cancellation_id
            or pending.explicit_claim_attempt_id != explicit_claim_attempt_id
            or pending.explicit_claim_execution_release_sha256
            != explicit_claim_execution_release_sha256
            or pending.explicit_claim_inner_workflow_id != explicit_claim_inner_workflow_id
            or pending.explicit_claim_proposal_bundle_id != explicit_claim_proposal_bundle_id
            or pending.explicit_claim_result_bundle_id != explicit_claim_result_bundle_id
            or pending.explicit_claim_result_decision_id != explicit_claim_result_decision_id
            or pending.explicit_claim_failure_terminal_id != explicit_claim_failure_terminal_id
            or pending.claim_direction_entry_id != claim_direction_entry_id
            or pending.claim_direction_access_decision_id != claim_direction_access_decision_id
            or pending.claim_direction_access_cancellation_id
            != claim_direction_access_cancellation_id
            or pending.claim_direction_attempt_id != claim_direction_attempt_id
            or pending.claim_direction_execution_release_sha256
            != claim_direction_execution_release_sha256
            or pending.claim_direction_inner_workflow_ids_sha256
            != claim_direction_inner_workflow_ids_sha256
            or pending.claim_direction_proposal_bundle_id != claim_direction_proposal_bundle_id
            or pending.claim_direction_result_bundle_id != claim_direction_result_bundle_id
            or pending.claim_direction_result_decision_id != claim_direction_result_decision_id
            or pending.claim_direction_failure_terminal_id != claim_direction_failure_terminal_id
            or pending.claim_direction_batch_digest != claim_direction_batch_digest
            or pending.task_completion_route != task_completion_route
            or pending.focused_plan_compilation_id != focused_plan_compilation_id
            or pending.delivery_scope_authoring_packet_id != delivery_scope_authoring_packet_id
            or pending.delivery_scope_contract_id != delivery_scope_contract_id
            or pending.delivery_scope_approval_workflow_id != delivery_scope_approval_workflow_id
            or pending.coverage_epoch_id != coverage_epoch_id
            or pending.coverage_matrix_id != coverage_matrix_id
            or pending.report_writing_packet_id != report_writing_packet_id
            or pending.report_workflow_id != report_workflow_id
            or pending.approved_report_result_id != approved_report_result_id
            or pending.terminal_workflow_id != terminal_workflow_id
            or pending.terminal_decision_id != terminal_decision_id
            or pending.task_completion_selection_id != task_completion_selection_id
            or pending.task_completion_replan_decision_id != task_completion_replan_decision_id
        ):
            raise ResearchTaskControlStoreError(
                "A different action intent is already pending recovery"
            )
        return pending

    def _binding_for_intent(
        self,
        state: ControlState,
        intent_event_id: str,
    ) -> ControlEvent | None:
        return next(
            (
                event
                for event in state.events
                if event.event_kind is ControlEventKind.ACTION_BINDING
                and event.source_action_intent_event_id == intent_event_id
            ),
            None,
        )

    def _assert_binding_matches(
        self,
        event: ControlEvent,
        *,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        model_action_receipt_artifact: Mapping[str, Any] | None,
    ) -> None:
        if (
            event.child_result_type != child_result_type
            or event.child_result_id != child_result_id
            or event.child_artifact != dict(child_artifact)
            or event.model_action_receipt_artifact
            != (
                dict(model_action_receipt_artifact)
                if model_action_receipt_artifact is not None
                else None
            )
        ):
            raise ResearchTaskControlStoreError(
                "Action intent is already bound to a different child result"
            )

    def verify_child_artifact(
        self,
        *,
        task_id: str,
        artifact: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Deep-verify and return one bound child's exact canonical JSON payload."""

        _validate_task_id(task_id)
        return self._verify_child_artifact(artifact, task_id=task_id)

    def _validate_relevance_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        if intent.action_type is None:
            raise ResearchTaskControlStoreError("Relevance binding intent is missing its action")
        if (
            intent.action_type in _RELEVANCE_HOST_ACTIONS
            and child_result_type == "relevance_attempt_failure_terminal"
        ):
            expected_pattern = r"relevance_failure_terminal_[0-9a-f]{16}"
            expected_artifact_type = "relevance_attempt_failure_terminal"
            identity_field = "relevance_failure_terminal_id"
        else:
            specs = {
                ControlAction.PREPARE_RELEVANCE_ENTRY: (
                    "relevance_screening_entry",
                    r"relevance_entry_[0-9a-f]{16}",
                    "relevance_screening_entry_artifact_index",
                    "relevance_entry_id",
                ),
                ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS: (
                    "relevance_model_access_decision",
                    r"relevance_access_decision_[0-9a-f]{16}",
                    "relevance_model_access_decision",
                    "relevance_access_decision_id",
                ),
                ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS: (
                    "relevance_model_access_cancellation",
                    r"relevance_access_cancellation_[0-9a-f]{16}",
                    "relevance_model_access_cancellation",
                    "relevance_access_cancellation_id",
                ),
                ControlAction.EXECUTE_RELEVANCE_PROPOSAL: (
                    "relevance_proposal_bundle",
                    r"relevance_proposal_bundle_[0-9a-f]{16}",
                    "relevance_proposal_bundle_artifact_index",
                    "relevance_proposal_bundle_id",
                ),
                ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW: (
                    "relevance_result_bundle",
                    r"relevance_result_bundle_[0-9a-f]{16}",
                    "relevance_result_bundle_artifact_index",
                    "relevance_result_bundle_id",
                ),
                ControlAction.DECIDE_RELEVANCE_RESULT: (
                    "relevance_result_researcher_decision",
                    r"relevance_result_decision_[0-9a-f]{16}",
                    "relevance_result_researcher_decision",
                    "relevance_result_decision_id",
                ),
            }
            (
                expected_result_type,
                expected_pattern,
                expected_artifact_type,
                identity_field,
            ) = specs[intent.action_type]
            if child_result_type != expected_result_type:
                raise ResearchTaskControlStoreError(
                    "Relevance binding child type does not match its action"
                )
        if (
            not re.fullmatch(expected_pattern, child_result_id)
            or child_artifact.get("artifact_type") != expected_artifact_type
        ):
            raise ResearchTaskControlStoreError(
                "Relevance binding child identity does not match its action"
            )
        payload = self._verify_child_artifact(child_artifact, task_id=task_id)
        if payload.get(identity_field) != child_result_id or payload.get("task_id") != task_id:
            raise ResearchTaskControlStoreError("Relevance child Artifact differs from its binding")
        if child_result_type == "relevance_attempt_failure_terminal":
            if (
                payload.get("relevance_attempt_id") != intent.relevance_attempt_id
                or payload.get("source_action_key_sha256") != intent.action_key_sha256
            ):
                raise ResearchTaskControlStoreError(
                    "Relevance failure terminal differs from its action intent"
                )
            return payload
        expected_predecessors = {
            "relevance_entry_id": intent.relevance_entry_id,
            "relevance_access_decision_id": (intent.relevance_access_decision_id),
            "relevance_attempt_id": intent.relevance_attempt_id,
            "relevance_execution_release_sha256": (intent.relevance_execution_release_sha256),
            "relevance_proposal_bundle_id": (intent.relevance_proposal_bundle_id),
            "relevance_result_bundle_id": intent.relevance_result_bundle_id,
        }
        for field_name, expected in expected_predecessors.items():
            if expected is not None and payload.get(field_name) != expected:
                raise ResearchTaskControlStoreError(
                    "Relevance child differs from its exact predecessor"
                )
        if intent.action_type is ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS and payload.get(
            "action"
        ) not in {"APPROVE", "REJECT"}:
            raise ResearchTaskControlStoreError("Relevance access decision action is invalid")
        if intent.action_type is ControlAction.DECIDE_RELEVANCE_RESULT and payload.get(
            "action"
        ) not in {"ACCEPT", "REJECT"}:
            raise ResearchTaskControlStoreError("Relevance result decision action is invalid")
        return payload

    def _validate_explicit_claim_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        if intent.action_type is None:
            raise ResearchTaskControlStoreError(
                "Explicit Claim binding intent is missing its action"
            )
        if (
            intent.action_type in _EXPLICIT_CLAIM_HOST_ACTIONS
            and child_result_type == "explicit_claim_attempt_failure_terminal"
        ):
            expected_pattern = r"explicit_claim_failure_terminal_[0-9a-f]{16}"
            expected_artifact_type = "explicit_claim_attempt_failure_terminal"
            identity_field = "explicit_claim_failure_terminal_id"
        else:
            specs = {
                ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY: (
                    "managed_explicit_claim_entry",
                    r"explicit_claim_entry_[0-9a-f]{16}",
                    "managed_explicit_claim_entry_artifact_index",
                    "explicit_claim_entry_id",
                ),
                ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS: (
                    "explicit_claim_model_access_decision",
                    r"explicit_claim_access_decision_[0-9a-f]{16}",
                    "explicit_claim_model_access_decision",
                    "explicit_claim_access_decision_id",
                ),
                ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS: (
                    "explicit_claim_model_access_cancellation",
                    r"explicit_claim_access_cancellation_[0-9a-f]{16}",
                    "explicit_claim_model_access_cancellation",
                    "explicit_claim_access_cancellation_id",
                ),
                ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: (
                    "managed_explicit_claim_proposal_bundle",
                    r"explicit_claim_proposal_bundle_[0-9a-f]{16}",
                    "managed_explicit_claim_proposal_bundle_artifact_index",
                    "explicit_claim_proposal_bundle_id",
                ),
                ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: (
                    "managed_explicit_claim_result_bundle",
                    r"explicit_claim_result_bundle_[0-9a-f]{16}",
                    "managed_explicit_claim_result_bundle_artifact_index",
                    "explicit_claim_result_bundle_id",
                ),
                ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT: (
                    "explicit_claim_result_researcher_decision",
                    r"explicit_claim_result_decision_[0-9a-f]{16}",
                    "explicit_claim_result_researcher_decision",
                    "explicit_claim_result_decision_id",
                ),
            }
            (
                expected_result_type,
                expected_pattern,
                expected_artifact_type,
                identity_field,
            ) = specs[intent.action_type]
            if child_result_type != expected_result_type:
                raise ResearchTaskControlStoreError(
                    "Explicit Claim binding child type does not match its action"
                )
        if (
            not re.fullmatch(expected_pattern, child_result_id)
            or child_artifact.get("artifact_type") != expected_artifact_type
        ):
            raise ResearchTaskControlStoreError(
                "Explicit Claim binding child identity does not match its action"
            )
        payload = self._verify_child_artifact(child_artifact, task_id=task_id)
        if payload.get(identity_field) != child_result_id or payload.get("task_id") != task_id:
            raise ResearchTaskControlStoreError(
                "Explicit Claim child Artifact differs from its binding"
            )
        if child_result_type == "explicit_claim_attempt_failure_terminal":
            if (
                payload.get("explicit_claim_attempt_id") != intent.explicit_claim_attempt_id
                or payload.get("source_action_key_sha256") != intent.action_key_sha256
            ):
                raise ResearchTaskControlStoreError(
                    "Explicit Claim failure terminal differs from its action intent"
                )
            return payload
        expected_predecessors = {
            "explicit_claim_entry_id": intent.explicit_claim_entry_id,
            "explicit_claim_access_decision_id": (intent.explicit_claim_access_decision_id),
            "explicit_claim_attempt_id": intent.explicit_claim_attempt_id,
            "explicit_claim_execution_release_sha256": (
                intent.explicit_claim_execution_release_sha256
            ),
            "inner_explicit_claim_workflow_id": (intent.explicit_claim_inner_workflow_id),
            "explicit_claim_proposal_bundle_id": (intent.explicit_claim_proposal_bundle_id),
            "explicit_claim_result_bundle_id": (intent.explicit_claim_result_bundle_id),
        }
        for field_name, expected in expected_predecessors.items():
            if expected is not None and payload.get(field_name) != expected:
                raise ResearchTaskControlStoreError(
                    "Explicit Claim child differs from its exact predecessor"
                )
        if intent.action_type is ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS and payload.get(
            "action"
        ) not in {"APPROVE", "REJECT"}:
            raise ResearchTaskControlStoreError("Explicit Claim access decision action is invalid")
        if intent.action_type is ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT and payload.get(
            "action"
        ) not in {"ACCEPT", "REJECT"}:
            raise ResearchTaskControlStoreError("Explicit Claim result decision action is invalid")
        return payload

    def _validate_claim_direction_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        if intent.action_type is None:
            raise ResearchTaskControlStoreError(
                "Claim Direction binding intent is missing its action"
            )
        if (
            intent.action_type in _CLAIM_DIRECTION_HOST_ACTIONS
            and child_result_type == "claim_direction_attempt_failure_terminal"
        ):
            expected_pattern = r"claim_direction_failure_terminal_[0-9a-f]{16}"
            expected_artifact_type = "claim_direction_attempt_failure_terminal"
            identity_field = "claim_direction_failure_terminal_id"
        else:
            specs = {
                ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY: (
                    "managed_claim_direction_entry",
                    r"claim_direction_entry_[0-9a-f]{16}",
                    "managed_claim_direction_entry_artifact_index",
                    "claim_direction_entry_id",
                ),
                ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS: (
                    "claim_direction_model_access_decision",
                    r"claim_direction_access_decision_[0-9a-f]{16}",
                    "claim_direction_model_access_decision",
                    "claim_direction_access_decision_id",
                ),
                ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS: (
                    "claim_direction_model_access_cancellation",
                    r"claim_direction_access_cancellation_[0-9a-f]{16}",
                    "claim_direction_model_access_cancellation",
                    "claim_direction_access_cancellation_id",
                ),
                ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL: (
                    "managed_claim_direction_proposal_bundle",
                    r"claim_direction_proposal_bundle_[0-9a-f]{16}",
                    "managed_claim_direction_proposal_bundle_artifact_index",
                    "claim_direction_proposal_bundle_id",
                ),
                ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW: (
                    "managed_claim_direction_result_bundle",
                    r"claim_direction_result_bundle_[0-9a-f]{16}",
                    "managed_claim_direction_result_bundle_artifact_index",
                    "claim_direction_result_bundle_id",
                ),
                ControlAction.DECIDE_CLAIM_DIRECTION_RESULT: (
                    "claim_direction_result_researcher_decision",
                    r"claim_direction_result_decision_[0-9a-f]{16}",
                    "claim_direction_result_researcher_decision",
                    "claim_direction_result_decision_id",
                ),
            }
            (
                expected_result_type,
                expected_pattern,
                expected_artifact_type,
                identity_field,
            ) = specs[intent.action_type]
            if child_result_type != expected_result_type:
                raise ResearchTaskControlStoreError(
                    "Claim Direction binding child type does not match its action"
                )
        if (
            not re.fullmatch(expected_pattern, child_result_id)
            or child_artifact.get("artifact_type") != expected_artifact_type
        ):
            raise ResearchTaskControlStoreError(
                "Claim Direction binding child identity does not match its action"
            )
        payload = self._verify_child_artifact(child_artifact, task_id=task_id)
        if payload.get(identity_field) != child_result_id or payload.get("task_id") != task_id:
            raise ResearchTaskControlStoreError(
                "Claim Direction child Artifact differs from its binding"
            )
        if child_result_type == "claim_direction_attempt_failure_terminal":
            if (
                payload.get("claim_direction_attempt_id") != intent.claim_direction_attempt_id
                or payload.get("source_action_key_sha256") != intent.action_key_sha256
            ):
                raise ResearchTaskControlStoreError(
                    "Claim Direction failure terminal differs from its action intent"
                )
            return payload
        expected_predecessors = {
            "claim_direction_entry_id": intent.claim_direction_entry_id,
            "claim_direction_access_decision_id": (intent.claim_direction_access_decision_id),
            "claim_direction_attempt_id": intent.claim_direction_attempt_id,
            "claim_direction_execution_release_sha256": (
                intent.claim_direction_execution_release_sha256
            ),
            "claim_direction_proposal_bundle_id": (intent.claim_direction_proposal_bundle_id),
            "claim_direction_result_bundle_id": (intent.claim_direction_result_bundle_id),
            "batch_digest": intent.claim_direction_batch_digest,
        }
        for field_name, expected in expected_predecessors.items():
            if expected is not None and payload.get(field_name) != expected:
                raise ResearchTaskControlStoreError(
                    "Claim Direction child differs from its exact predecessor"
                )
        if intent.claim_direction_inner_workflow_ids_sha256 is not None:
            workflow_ids = payload.get("inner_direction_workflow_ids")
            if (
                not isinstance(workflow_ids, list)
                or hashlib.sha256(
                    _canonical_bytes(
                        workflow_ids,
                        "Cannot canonicalize Claim Direction workflow IDs",
                    )
                ).hexdigest()
                != intent.claim_direction_inner_workflow_ids_sha256
            ):
                raise ResearchTaskControlStoreError(
                    "Claim Direction child workflow set differs from its intent"
                )
        if intent.action_type is ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS and payload.get(
            "action"
        ) not in {"APPROVE", "REJECT"}:
            raise ResearchTaskControlStoreError("Claim Direction access decision action is invalid")
        if intent.action_type is ControlAction.DECIDE_CLAIM_DIRECTION_RESULT and payload.get(
            "action"
        ) not in {"ACCEPT", "ACCEPT_NO_ELIGIBLE_OUTPUT", "REJECT"}:
            raise ResearchTaskControlStoreError("Claim Direction result decision action is invalid")
        return payload

    def _validate_semantic_dispatch_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        if (
            intent.schema_version != "11.0.0"
            or intent.action_type is not ControlAction.CLASSIFY_REQUEST
        ):
            raise ResearchTaskControlStoreError(
                "Semantic dispatch binding has the wrong child identity"
            )
        if child_result_type == "semantic_dispatch_failure_terminal":
            if (
                not re.fullmatch(
                    r"semantic_dispatch_failure_terminal_[0-9a-f]{16}",
                    child_result_id,
                )
                or child_artifact.get("artifact_type") != "semantic_dispatch_failure_terminal"
            ):
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch failure binding has the wrong child identity"
                )
            terminal = self._verify_child_artifact(child_artifact, task_id=task_id)
            if (
                terminal.get("failure_terminal_id") != child_result_id
                or terminal.get("task_id") != task_id
                or terminal.get("control_session_id")
                != self._load_session_unlocked(task_id).control_session_id
                or terminal.get("control_session_request_sha256")
                != self._load_session_unlocked(task_id).request_sha256
                or terminal.get("source_action_intent_event_id") != intent.event_id
                or terminal.get("source_action_key_sha256") != intent.action_key_sha256
                or terminal.get("model_action_request_artifact")
                != intent.model_action_request_artifact
                or terminal.get("model_executor_identity_sha256")
                != intent.model_executor_identity_sha256
                or terminal.get("attempt_number") != 1
                or terminal.get("retry_authorized") is not False
                or terminal.get("status") != "SEMANTIC_CLASSIFICATION_ATTEMPT_REJECTED"
            ):
                raise ResearchTaskControlStoreError(
                    "Semantic dispatch failure terminal differs from its exact intent"
                )
            return terminal
        if (
            child_result_type != "semantic_dispatch_classification"
            or not re.fullmatch(
                r"semantic_dispatch_classification_[0-9a-f]{16}",
                child_result_id,
            )
            or child_artifact.get("artifact_type") != "semantic_dispatch_artifact_index"
        ):
            raise ResearchTaskControlStoreError(
                "Semantic dispatch binding has the wrong child identity"
            )
        index = self._verify_child_artifact(child_artifact, task_id=task_id)
        classification_artifact = index.get("classification_artifact")
        if not isinstance(classification_artifact, Mapping):
            raise ResearchTaskControlStoreError(
                "Semantic dispatch Artifact Index omits its classification"
            )
        classification = self._verify_child_artifact(
            classification_artifact,
            task_id=task_id,
        )
        if (
            index.get("task_id") != task_id
            or index.get("classification_id") != child_result_id
            or index.get("source_model_action_request_artifact")
            != intent.model_action_request_artifact
            or classification.get("task_id") != task_id
            or classification.get("classification_id") != child_result_id
            or classification.get("control_session_id")
            != self._load_session_unlocked(task_id).control_session_id
            or classification.get("source_action_intent_event_id") != intent.event_id
            or classification.get("source_action_key_sha256") != intent.action_key_sha256
            or classification.get("model_action_request_artifact")
            != intent.model_action_request_artifact
            or classification.get("model_executor_identity_sha256")
            != intent.model_executor_identity_sha256
            or classification.get("status") != "BOUND"
        ):
            raise ResearchTaskControlStoreError(
                "Semantic dispatch child differs from its exact intent"
            )
        return classification

    def _validate_m5_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        if intent.action_type not in _M5_OPEN_ACTIONS:
            raise ResearchTaskControlStoreError("M5 binding action is unavailable")
        if child_result_type == "task_completion_model_action_cancellation":
            if (
                intent.action_type not in _M5_MODEL_ACTIONS
                or not re.fullmatch(
                    r"task_completion_model_action_cancellation_[0-9a-f]{16}",
                    child_result_id,
                )
                or child_artifact.get("artifact_type")
                != "task_completion_model_action_cancellation"
            ):
                raise ResearchTaskControlStoreError(
                    "M5 cancellation identity does not match a pending model action"
                )
            payload = self._verify_child_artifact(child_artifact, task_id=task_id)
            if (
                payload.get("cancellation_id") != child_result_id
                or payload.get("task_id") != task_id
                or payload.get("action_type") != intent.action_type.value
                or payload.get("source_action_intent_event_id") != intent.event_id
                or payload.get("source_action_key_sha256") != intent.action_key_sha256
                or payload.get("model_action_request_artifact")
                != intent.model_action_request_artifact
                or payload.get("confirmation")
                != {
                    "confirmed_abandon_pending_request": True,
                    "confirmed_no_model_result_was_adopted": True,
                }
            ):
                raise ResearchTaskControlStoreError(
                    "M5 cancellation differs from its pending model request"
                )
            return payload
        if intent.action_type in M5_F3_ACTIONS:
            return self._validate_m5_f3_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=child_artifact,
                task_id=task_id,
            )
        if intent.action_type in M5_F4_ACTIONS:
            return self._validate_m5_f4_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=child_artifact,
                task_id=task_id,
            )
        if intent.action_type in M5_F5_ACTIONS:
            return self._validate_m5_f5_binding(
                intent=intent,
                child_result_type=child_result_type,
                child_result_id=child_result_id,
                child_artifact=child_artifact,
                task_id=task_id,
            )
        specs = {
            ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: (
                "delivery_scope_contract",
                r"delivery_scope_contract_[0-9a-f]{16}",
                "research_task_delivery_scope_artifact_index",
                "delivery_scope_contract_id",
            ),
            ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING: (
                "focused_delivery_scope_authoring_packet",
                r"delivery_scope_authoring_packet_[0-9a-f]{16}",
                "focused_delivery_scope_authoring_packet",
                "packet_id",
            ),
            ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: (
                "delivery_scope_contract",
                r"delivery_scope_contract_[0-9a-f]{16}",
                "research_task_delivery_scope_artifact_index",
                "delivery_scope_contract_id",
            ),
            ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW: (
                "delivery_scope_approval_packet",
                r"delivery_scope_approval_[0-9a-f]{16}",
                "research_task_delivery_scope_approval_packet",
                "workflow_id",
            ),
            ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: (
                "delivery_scope_independent_review",
                r"delivery_scope_review_[0-9a-f]{16}",
                "research_task_delivery_scope_independent_review",
                None,
            ),
            ControlAction.DECIDE_DELIVERY_SCOPE_RESULT: (
                "delivery_scope_approval_manifest",
                r"delivery_scope_decision_[0-9a-f]{16}",
                "research_task_delivery_scope_approval_manifest",
                "approval_id",
            ),
        }
        result_type, result_pattern, artifact_type, identity_field = specs[intent.action_type]
        if (
            child_result_type != result_type
            or not re.fullmatch(result_pattern, child_result_id)
            or child_artifact.get("artifact_type") != artifact_type
        ):
            raise ResearchTaskControlStoreError("M5 F2 child identity does not match its action")
        payload = self._verify_child_artifact(child_artifact, task_id=task_id)
        if identity_field is not None and payload.get(identity_field) != child_result_id:
            raise ResearchTaskControlStoreError(
                "M5 F2 child payload identity differs from its binding"
            )
        if "task_id" in payload and payload.get("task_id") != task_id:
            raise ResearchTaskControlStoreError("M5 F2 child belongs to another ResearchTask")
        if intent.action_type is ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING:
            if (
                payload.get("focused_plan_compilation_id") != intent.focused_plan_compilation_id
                or payload.get("task_completion_route") != intent.task_completion_route
            ):
                raise ResearchTaskControlStoreError(
                    "Authoring packet differs from its focused compilation intent"
                )
            if intent.task_completion_route == "REPLAN" and (
                payload.get("parent_delivery_scope_contract_id")
                != intent.delivery_scope_contract_id
                or payload.get("source_replan_decision_id")
                != intent.task_completion_replan_decision_id
            ):
                raise ResearchTaskControlStoreError(
                    "Successor authoring packet differs from its replan intent"
                )
        elif intent.action_type in {
            ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
            ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL,
        }:
            files = payload.get("files")
            if not isinstance(files, list) or len(files) != 1 or not isinstance(files[0], Mapping):
                raise ResearchTaskControlStoreError(
                    "Delivery-scope contract index lacks one exact contract"
                )
            contract = self._verify_child_artifact(files[0], task_id=task_id)
            if (
                contract.get("focused_plan_compilation_id") != intent.focused_plan_compilation_id
                or payload.get("delivery_scope_contract_id") != child_result_id
                or contract.get("delivery_scope_contract_id") != child_result_id
                or contract.get("task_id") != task_id
                or contract.get("parent_delivery_scope_contract_id")
                != (
                    intent.delivery_scope_contract_id
                    if intent.task_completion_route == "REPLAN"
                    else None
                )
            ):
                raise ResearchTaskControlStoreError(
                    "Delivery-scope contract index differs from its proposal intent"
                )
        elif intent.action_type is ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW:
            if (
                payload.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
                or payload.get("workflow_id") != child_result_id
            ):
                raise ResearchTaskControlStoreError(
                    "Approval packet differs from its review-preparation intent"
                )
        elif intent.action_type is ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW:
            expected_review_id = "delivery_scope_review_" + str(child_artifact["sha256"])[:16]
            if (
                child_result_id != expected_review_id
                or payload.get("workflow_id") != intent.delivery_scope_approval_workflow_id
                or payload.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
                or payload.get("reviewer_id") != intent.model_executor_identity_sha256
            ):
                raise ResearchTaskControlStoreError(
                    "Independent review differs from its model intent"
                )
        elif (
            payload.get("workflow_id") != intent.delivery_scope_approval_workflow_id
            or payload.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
        ):
            raise ResearchTaskControlStoreError(
                "Approval manifest differs from its researcher-decision intent"
            )
        return payload

    def _validate_m5_f5_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        preparation = intent.action_type in {
            ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
            ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
        }
        nonterminal_decision = (
            intent.action_type is ControlAction.DECIDE_RESEARCH_TASK_TERMINAL
            and child_result_type == "research_task_terminal_nonterminal_decision"
        )
        if preparation:
            expected = (
                child_result_type == "research_task_completion_packet"
                and re.fullmatch(
                    r"research_task_completion_workflow_[0-9a-f]{16}",
                    child_result_id,
                )
                and child_artifact.get("artifact_type") == "research_task_completion_packet"
            )
        elif nonterminal_decision:
            expected = (
                child_result_id == intent.terminal_workflow_id
                and child_artifact.get("artifact_type") == "research_task_terminal_decision"
            )
        else:
            expected = (
                intent.action_type is ControlAction.DECIDE_RESEARCH_TASK_TERMINAL
                and child_result_type == "research_task_terminal_manifest"
                and re.fullmatch(r"research_task_terminal_[0-9a-f]{16}", child_result_id)
                and child_artifact.get("artifact_type") == "research_task_terminal_manifest"
            )
        if not expected:
            raise ResearchTaskControlStoreError(
                "M5 F5 child identity does not match its terminal action"
            )

        payload = self._verify_child_artifact(child_artifact, task_id=task_id)
        if preparation:
            packet = payload
        elif nonterminal_decision:
            packet = self._m5_terminal_packet_for_workflow(
                task_id=task_id,
                workflow_id=str(intent.terminal_workflow_id),
            )
            if (
                payload.get("workflow_id") != intent.terminal_workflow_id
                or payload.get("completion_packet_id") != packet.get("completion_packet_id")
                or payload.get("action") != "CONTINUE_OR_REPLAN"
            ):
                raise ResearchTaskControlStoreError(
                    "Nonterminal E2q decision differs from its exact workflow intent"
                )
        else:
            if (
                payload.get("terminal_decision_id") != child_result_id
                or payload.get("workflow_id") != intent.terminal_workflow_id
                or payload.get("task_id") != task_id
            ):
                raise ResearchTaskControlStoreError(
                    "E2q terminal manifest differs from its exact workflow intent"
                )
            stage_artifacts = payload.get("stage_artifacts")
            packet_refs = (
                [
                    item
                    for item in stage_artifacts
                    if isinstance(item, Mapping)
                    and item.get("artifact_type") == "research_task_completion_packet"
                ]
                if isinstance(stage_artifacts, list)
                else []
            )
            if len(packet_refs) != 1:
                raise ResearchTaskControlStoreError(
                    "E2q terminal manifest lacks one exact completion packet"
                )
            packet = self._verify_child_artifact(packet_refs[0], task_id=task_id)

        report_source = packet.get("report_source")
        report_matches = (
            isinstance(report_source, Mapping)
            and report_source.get("workflow_id") == intent.report_workflow_id
            and report_source.get("result_id") == intent.approved_report_result_id
        )
        if intent.task_completion_route == "NORMAL" and isinstance(report_source, Mapping):
            report_manifest = self._verify_child_artifact(
                report_source["manifest_artifact"],
                task_id=task_id,
            )
            report_matches = report_matches and (
                report_manifest.get("source_report_writing_packet_id")
                == intent.report_writing_packet_id
            )
        if (
            packet.get("workflow_id")
            != (child_result_id if preparation else intent.terminal_workflow_id)
            or packet.get("task_id") != task_id
            or packet.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
            or packet.get("coverage_epoch_id") != intent.coverage_epoch_id
            or packet.get("coverage_matrix_id") != intent.coverage_matrix_id
            or (intent.task_completion_route == "NORMAL" and not report_matches)
            or (
                intent.task_completion_route == "BLOCKED_NO_REPORT"
                and (
                    report_source is not None
                    or (
                        packet.get("coverage_status") == "BLOCKED"
                        and intent.task_completion_replan_decision_id is not None
                    )
                    or (
                        packet.get("coverage_status") == "REPLAN_REQUIRED"
                        and intent.task_completion_replan_decision_id is None
                    )
                    or packet.get("coverage_status") not in {"BLOCKED", "REPLAN_REQUIRED"}
                )
            )
        ):
            raise ResearchTaskControlStoreError(
                "E2q completion packet differs from its route-specific intent"
            )
        return payload

    def _m5_terminal_packet_for_workflow(
        self,
        *,
        task_id: str,
        workflow_id: str,
    ) -> dict[str, Any]:
        path = (
            self._runs_root
            / task_id
            / "workflows"
            / workflow_id
            / "research_task_completion_packet.json"
        )
        self._assert_no_symlink_ancestors(path, task_id=task_id)
        self._assert_private_regular_file(path, "E2q completion packet")
        try:
            content = path.read_bytes()
        except OSError as error:
            raise ResearchTaskControlStoreError("Cannot read E2q completion packet") from error
        reference = artifact_reference(
            artifact_type="research_task_completion_packet",
            relative_path=path.relative_to(self._runs_root).as_posix(),
            content=content,
        )
        return self._verify_child_artifact(reference, task_id=task_id)

    def _validate_m5_f4_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        specs = {
            ControlAction.CAPTURE_REPORT_WRITING_INPUTS: (
                "report_writing_packet",
                r"report_writing_packet_[0-9a-f]{16}",
                "research_task_report_writing_packet_artifact_index",
            ),
            ControlAction.SUBMIT_REPORT_PROPOSAL: (
                "research_task_report_proposal",
                r"research_task_report_workflow_[0-9a-f]{16}",
                "research_task_report_proposal",
            ),
            ControlAction.FINALIZE_REPORT_REVIEW: (
                "research_task_report_independent_review",
                r"research_task_report_review_[0-9a-f]{16}",
                "research_task_report_independent_review",
            ),
            ControlAction.DECIDE_REPORT_RESULT: (
                "research_task_report_result",
                r"research_task_report_result_[0-9a-f]{16}",
                "research_task_report_manifest",
            ),
            ControlAction.SELECT_APPROVED_REPORT: (
                "approved_report_selection",
                r"approved_report_selection_[0-9a-f]{16}",
                "task_completion_approved_report_selection",
            ),
        }
        result_type, result_pattern, artifact_type = specs[intent.action_type]
        if (
            child_result_type != result_type
            or not re.fullmatch(result_pattern, child_result_id)
            or child_artifact.get("artifact_type") != artifact_type
        ):
            raise ResearchTaskControlStoreError("M5 F4 child identity does not match its action")
        payload = self._verify_child_artifact(child_artifact, task_id=task_id)

        if intent.action_type is ControlAction.CAPTURE_REPORT_WRITING_INPUTS:
            packet = self._m5_index_primary_payload(
                payload=payload,
                task_id=task_id,
                artifact_type="research_task_report_writing_packet",
            )
            if (
                payload.get("report_writing_packet_id") != child_result_id
                or payload.get("coverage_matrix_id") != intent.coverage_matrix_id
                or packet.get("report_writing_packet_id") != child_result_id
                or packet.get("task_id") != task_id
                or packet.get("coverage_matrix_id") != intent.coverage_matrix_id
                or packet.get("coverage_epoch_id") != intent.coverage_epoch_id
                or packet.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
            ):
                raise ResearchTaskControlStoreError(
                    "Report-writing packet differs from its capture intent"
                )
            return payload

        if intent.action_type is ControlAction.SUBMIT_REPORT_PROPOSAL:
            expected_path = (
                f"{task_id}/workflows/{child_result_id}/research_task_report_proposal.json"
            )
            if (
                child_artifact.get("relative_path") != expected_path
                or payload.get("task_id") != task_id
                or payload.get("source_report_writing_packet_id") != intent.report_writing_packet_id
                or payload.get("source_coverage_matrix_id") != intent.coverage_matrix_id
                or payload.get("source_coverage_epoch_id") != intent.coverage_epoch_id
                or payload.get("source_delivery_scope_contract_id")
                != intent.delivery_scope_contract_id
            ):
                raise ResearchTaskControlStoreError("Report proposal differs from its model intent")
            return payload

        if intent.action_type is ControlAction.FINALIZE_REPORT_REVIEW:
            expected_review_id = "research_task_report_review_" + str(child_artifact["sha256"])[:16]
            if (
                child_result_id != expected_review_id
                or payload.get("task_id") != task_id
                or payload.get("workflow_id") != intent.report_workflow_id
                or payload.get("source_report_writing_packet_id") != intent.report_writing_packet_id
                or payload.get("reviewer_id") != intent.model_executor_identity_sha256
            ):
                raise ResearchTaskControlStoreError(
                    "Independent report review differs from its model intent"
                )
            return payload

        if intent.action_type is ControlAction.DECIDE_REPORT_RESULT:
            if (
                payload.get("result_id") != child_result_id
                or payload.get("task_id") != task_id
                or payload.get("workflow_id") != intent.report_workflow_id
                or payload.get("source_report_writing_packet_id") != intent.report_writing_packet_id
                or payload.get("status") not in {"FULL_RESEARCH_TASK_REPORT_APPROVED", "BLOCKED"}
            ):
                raise ResearchTaskControlStoreError(
                    "Report result differs from its researcher-decision intent"
                )
            return payload

        if (
            payload.get("selection_id") != child_result_id
            or payload.get("task_id") != task_id
            or payload.get("coverage_matrix_id") != intent.coverage_matrix_id
            or payload.get("selected_report_workflow_id") != intent.report_workflow_id
            or payload.get("selected_report_result_id") != intent.approved_report_result_id
        ):
            raise ResearchTaskControlStoreError(
                "Approved-report selection differs from its exact intent"
            )
        return payload

    def _validate_m5_f3_binding(
        self,
        *,
        intent: ControlEvent,
        child_result_type: str,
        child_result_id: str,
        child_artifact: Mapping[str, Any],
        task_id: str,
    ) -> dict[str, Any]:
        specs = {
            ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH: (
                "execution_coverage_epoch",
                r"coverage_epoch_[0-9a-f]{16}",
                "research_task_execution_coverage_epoch_artifact_index",
                "coverage_epoch_id",
            ),
            ControlAction.SELECT_COVERAGE_EPOCH: (
                "coverage_epoch_selection",
                r"coverage_epoch_selection_[0-9a-f]{16}",
                "task_completion_coverage_epoch_selection",
                "selection_id",
            ),
            ControlAction.ADJUDICATE_EXECUTION_COVERAGE: (
                "execution_coverage_matrix",
                r"coverage_matrix_[0-9a-f]{16}",
                "research_task_execution_coverage_matrix_artifact_index",
                "coverage_matrix_id",
            ),
            ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION: (
                "execution_resolution_decision",
                r"execution_resolution_decision_[0-9a-f]{16}",
                "task_completion_execution_resolution_decision",
                "decision_id",
            ),
        }
        result_type, result_pattern, artifact_type, identity_field = specs[intent.action_type]
        if (
            child_result_type != result_type
            or not re.fullmatch(result_pattern, child_result_id)
            or child_artifact.get("artifact_type") != artifact_type
        ):
            raise ResearchTaskControlStoreError("M5 F3 child identity does not match its action")
        payload = self._verify_child_artifact(child_artifact, task_id=task_id)
        if payload.get(identity_field) != child_result_id or payload.get("task_id") != task_id:
            raise ResearchTaskControlStoreError(
                "M5 F3 child payload identity differs from its binding"
            )

        if intent.action_type is ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH:
            epoch = self._m5_index_primary_payload(
                payload=payload,
                task_id=task_id,
                artifact_type="research_task_execution_coverage_epoch",
            )
            if (
                epoch.get("coverage_epoch_id") != child_result_id
                or epoch.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
                or epoch.get("task_id") != task_id
            ):
                raise ResearchTaskControlStoreError(
                    "Coverage epoch differs from its capture intent"
                )
        elif intent.action_type is ControlAction.SELECT_COVERAGE_EPOCH:
            if (
                payload.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
                or payload.get("selected_coverage_epoch_id") != intent.coverage_epoch_id
            ):
                raise ResearchTaskControlStoreError(
                    "Coverage epoch selection differs from its exact intent"
                )
        elif intent.action_type is ControlAction.ADJUDICATE_EXECUTION_COVERAGE:
            matrix = self._m5_index_primary_payload(
                payload=payload,
                task_id=task_id,
                artifact_type="research_task_execution_coverage_matrix",
            )
            if (
                payload.get("coverage_epoch_id") != intent.coverage_epoch_id
                or matrix.get("coverage_matrix_id") != child_result_id
                or matrix.get("coverage_epoch_id") != intent.coverage_epoch_id
                or matrix.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
                or matrix.get("task_id") != task_id
            ):
                raise ResearchTaskControlStoreError(
                    "Coverage matrix differs from its adjudication intent"
                )
        elif (
            payload.get("delivery_scope_contract_id") != intent.delivery_scope_contract_id
            or payload.get("coverage_epoch_id") != intent.coverage_epoch_id
            or payload.get("coverage_matrix_id") != intent.coverage_matrix_id
            or payload.get("action")
            not in {
                "CONTINUE_EXISTING_EXECUTION",
                "CREATE_SUCCESSOR_DELIVERY_SCOPE",
                "CANCEL_TASK",
            }
        ):
            raise ResearchTaskControlStoreError(
                "Execution-resolution decision differs from its exact intent"
            )
        return payload

    def _m5_index_primary_payload(
        self,
        *,
        payload: Mapping[str, Any],
        task_id: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        files = payload.get("files")
        matches = (
            [
                item
                for item in files
                if isinstance(item, Mapping) and item.get("artifact_type") == artifact_type
            ]
            if isinstance(files, list)
            else []
        )
        if len(matches) != 1:
            raise ResearchTaskControlStoreError("M5 Artifact index lacks one exact primary payload")
        return self._verify_child_artifact(matches[0], task_id=task_id)

    def _validate_child_artifact_reference(
        self,
        artifact: Mapping[str, Any],
        *,
        task_id: str,
    ) -> Path:
        required = {
            "artifact_type",
            "relative_path",
            "sha256",
            "byte_size",
            "media_type",
        }
        if set(artifact) != required:
            raise ResearchTaskControlStoreError("Child Artifact reference has invalid fields")
        relative_path = str(artifact["relative_path"])
        relative = Path(relative_path)
        if (
            not relative_path
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != relative_path
            or not relative.parts
            or relative.parts[0] != task_id
        ):
            raise ResearchTaskControlStoreError("Child Artifact path is not a safe relative path")
        if artifact["media_type"] != "application/json":
            raise ResearchTaskControlStoreError("Child Artifact must be canonical JSON")
        _validate_sha256(str(artifact["sha256"]), "child artifact sha256")
        if not isinstance(artifact["byte_size"], int) or artifact["byte_size"] < 1:
            raise ResearchTaskControlStoreError("Child Artifact byte size is invalid")
        return self._runs_root / relative

    def _verify_child_artifact(
        self,
        artifact: Mapping[str, Any],
        *,
        task_id: str,
    ) -> dict[str, Any]:
        path = self._validate_child_artifact_reference(
            artifact,
            task_id=task_id,
        )
        self._assert_no_symlink_ancestors(path, task_id=task_id)
        self._assert_private_regular_file(path, "child Artifact")
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ResearchTaskControlStoreError("Cannot read child Artifact") from error
        if not isinstance(payload, dict) or content != _canonical_bytes(
            payload,
            "Cannot canonicalize child Artifact",
        ):
            raise ResearchTaskControlStoreError("Child Artifact is not canonical JSON")
        if (
            len(content) != artifact["byte_size"]
            or hashlib.sha256(content).hexdigest() != artifact["sha256"]
        ):
            raise ResearchTaskControlStoreError("Child Artifact failed integrity check")
        return payload

    def _validate_event_schema(self, payload: dict[str, Any]) -> None:
        try:
            schema = json.loads(self._schema_path.read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, SchemaError) as error:
            raise ResearchTaskControlStoreError("Cannot load control event schema") from error
        except ValidationError as error:
            raise ResearchTaskControlStoreError(
                f"Control event failed schema validation: {error.message}"
            ) from error

    def _ensure_control_directory(self, task_id: str) -> None:
        try:
            self._runs_root.mkdir(parents=True, exist_ok=True)
            task_root = self._runs_root / task_id
            task_root.mkdir(mode=0o700, exist_ok=True)
            if task_root.is_symlink() or not task_root.is_dir():
                raise ResearchTaskControlStoreError("Task root is not a trusted directory")
            os.chmod(task_root, 0o700)
            control_root = task_root / "control"
            control_root.mkdir(mode=0o700, exist_ok=True)
            if control_root.is_symlink() or not control_root.is_dir():
                raise ResearchTaskControlStoreError("Control root is not a trusted directory")
            os.chmod(control_root, 0o700)
            if stat.S_IMODE(control_root.stat().st_mode) & 0o077:
                raise ResearchTaskControlStoreError("Control root must be private")
            fsync_directory(task_root)
        except OSError as error:
            raise ResearchTaskControlStoreError("Cannot create control directory") from error

    def _assert_control_directory(self, task_id: str) -> None:
        task_root = self._runs_root / task_id
        if task_root.is_symlink() or not task_root.is_dir():
            raise ResearchTaskControlStoreError("Task root is missing or unsafe")
        root = self._control_root(task_id)
        if root.is_symlink() or not root.is_dir():
            raise ResearchTaskControlStoreError("Control root is missing or unsafe")
        try:
            if stat.S_IMODE(root.stat().st_mode) & 0o077:
                raise ResearchTaskControlStoreError("Control root must be private")
            names = {path.name for path in root.iterdir()}
        except OSError as error:
            raise ResearchTaskControlStoreError("Cannot inspect control directory") from error
        if not names.issubset(_CONTROL_FILES):
            raise ResearchTaskControlStoreError("Control directory contains an unexpected item")

    def _assert_no_symlink_ancestors(self, path: Path, *, task_id: str) -> None:
        task_root = self._runs_root / task_id
        if task_root.is_symlink() or not task_root.is_dir():
            raise ResearchTaskControlStoreError("Task root is missing or unsafe")
        try:
            relative = path.relative_to(task_root)
        except ValueError as error:
            raise ResearchTaskControlStoreError(
                "Child Artifact path escapes the task root"
            ) from error
        current = task_root
        for part in relative.parts[:-1]:
            current = current / part
            if current.is_symlink() or not current.is_dir():
                raise ResearchTaskControlStoreError(
                    "Child Artifact parent path is missing or unsafe"
                )

    def _assert_private_regular_file(self, path: Path, label: str) -> None:
        if path.is_symlink():
            raise ResearchTaskControlStoreError(f"{label} cannot be a symlink")
        try:
            metadata = path.stat()
        except OSError as error:
            raise ResearchTaskControlStoreError(f"{label} is missing") from error
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise ResearchTaskControlStoreError(f"{label} is not a private regular file")

    def _lock(
        self,
        task_id: str,
        *,
        shared: bool,
        create: bool = True,
        blocking: bool = True,
        timeout_seconds: float | None = None,
        unavailable_lock_message: str | None = None,
    ) -> FileLock:
        return FileLock(
            self._control_root(task_id) / ".control.lock",
            error_type=ResearchTaskControlStoreError,
            invalid_lock_message="Control lock is not a private regular file",
            create=create,
            shared=shared,
            blocking=blocking,
            timeout_seconds=timeout_seconds,
            unavailable_lock_message=unavailable_lock_message,
        )

    def _control_root(self, task_id: str) -> Path:
        return self._runs_root / task_id / "control"

    def _session_path(self, task_id: str) -> Path:
        return self._control_root(task_id) / "session.json"

    def _events_path(self, task_id: str) -> Path:
        return self._control_root(task_id) / "events.jsonl"


def control_event_sha256(event: ControlEvent) -> str:
    """Return the authoritative canonical JSONL hash for one verified event."""

    return hashlib.sha256(
        _canonical_bytes(event.to_dict(), "Cannot canonicalize control event")
    ).hexdigest()


def _canonical_bytes(payload: Mapping[str, Any], message: str) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ResearchTaskControlStoreError,
        error_message=message,
    )


def _action_identity_for_session(
    *,
    session: ResearchTaskSession,
    action_type: ControlAction,
    payload_sha256: str,
    provider_config_identity_sha256: str | None,
    decision_recorded_at_utc: str | None,
    plan_id: str | None,
    work_node_id: str | None,
    attempt_number: int | None,
    execution_release_sha256: str | None,
    prior_outcome_id: str | None,
    schema_version: str,
    model_executor_identity_sha256: str | None,
    evidence_entry_bundle_id: str | None = None,
    evidence_network_decision_id: str | None = None,
    evidence_network_attempt_id: str | None = None,
    evidence_attempt_generation: int | None = None,
    evidence_execution_release_sha256: str | None = None,
    relevance_entry_id: str | None = None,
    relevance_access_decision_id: str | None = None,
    relevance_access_cancellation_id: str | None = None,
    relevance_attempt_id: str | None = None,
    relevance_execution_release_sha256: str | None = None,
    relevance_proposal_bundle_id: str | None = None,
    relevance_result_bundle_id: str | None = None,
    relevance_result_decision_id: str | None = None,
    explicit_claim_entry_id: str | None = None,
    explicit_claim_access_decision_id: str | None = None,
    explicit_claim_access_cancellation_id: str | None = None,
    explicit_claim_attempt_id: str | None = None,
    explicit_claim_execution_release_sha256: str | None = None,
    explicit_claim_inner_workflow_id: str | None = None,
    explicit_claim_proposal_bundle_id: str | None = None,
    explicit_claim_result_bundle_id: str | None = None,
    explicit_claim_result_decision_id: str | None = None,
    explicit_claim_failure_terminal_id: str | None = None,
    claim_direction_entry_id: str | None = None,
    claim_direction_access_decision_id: str | None = None,
    claim_direction_access_cancellation_id: str | None = None,
    claim_direction_attempt_id: str | None = None,
    claim_direction_execution_release_sha256: str | None = None,
    claim_direction_inner_workflow_ids_sha256: str | None = None,
    claim_direction_proposal_bundle_id: str | None = None,
    claim_direction_result_bundle_id: str | None = None,
    claim_direction_result_decision_id: str | None = None,
    claim_direction_failure_terminal_id: str | None = None,
    claim_direction_batch_digest: str | None = None,
    task_completion_route: str | None = None,
    focused_plan_compilation_id: str | None = None,
    delivery_scope_authoring_packet_id: str | None = None,
    delivery_scope_contract_id: str | None = None,
    delivery_scope_approval_workflow_id: str | None = None,
    coverage_epoch_id: str | None = None,
    coverage_matrix_id: str | None = None,
    report_writing_packet_id: str | None = None,
    report_workflow_id: str | None = None,
    approved_report_result_id: str | None = None,
    terminal_workflow_id: str | None = None,
    terminal_decision_id: str | None = None,
    task_completion_selection_id: str | None = None,
    task_completion_replan_decision_id: str | None = None,
) -> tuple[str, str]:
    if schema_version == "11.0.0":
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "model_executor_identity_sha256": model_executor_identity_sha256,
            "payload_sha256": payload_sha256,
            "task_id": session.task_id,
        }
        prefix = "m5"
    elif schema_version == "10.0.0":
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "decision_recorded_at_utc": decision_recorded_at_utc,
            "delivery_scope_approval_workflow_id": (delivery_scope_approval_workflow_id),
            "delivery_scope_authoring_packet_id": delivery_scope_authoring_packet_id,
            "delivery_scope_contract_id": delivery_scope_contract_id,
            "focused_plan_compilation_id": focused_plan_compilation_id,
            "coverage_epoch_id": coverage_epoch_id,
            "coverage_matrix_id": coverage_matrix_id,
            "report_writing_packet_id": report_writing_packet_id,
            "report_workflow_id": report_workflow_id,
            "approved_report_result_id": approved_report_result_id,
            "terminal_workflow_id": terminal_workflow_id,
            "terminal_decision_id": terminal_decision_id,
            "task_completion_selection_id": task_completion_selection_id,
            "task_completion_replan_decision_id": (task_completion_replan_decision_id),
            "model_executor_identity_sha256": model_executor_identity_sha256,
            "payload_sha256": payload_sha256,
            "task_completion_route": task_completion_route,
            "task_id": session.task_id,
        }
        prefix = "m5"
    elif schema_version == "9.0.0":
        key_payload = {
            "action_type": action_type.value,
            "claim_direction_access_cancellation_id": (claim_direction_access_cancellation_id),
            "claim_direction_access_decision_id": (claim_direction_access_decision_id),
            "claim_direction_attempt_id": claim_direction_attempt_id,
            "claim_direction_batch_digest": claim_direction_batch_digest,
            "claim_direction_entry_id": claim_direction_entry_id,
            "claim_direction_execution_release_sha256": (claim_direction_execution_release_sha256),
            "claim_direction_failure_terminal_id": (claim_direction_failure_terminal_id),
            "claim_direction_inner_workflow_ids_sha256": (
                claim_direction_inner_workflow_ids_sha256
            ),
            "claim_direction_proposal_bundle_id": (claim_direction_proposal_bundle_id),
            "claim_direction_result_bundle_id": claim_direction_result_bundle_id,
            "claim_direction_result_decision_id": (claim_direction_result_decision_id),
            "control_session_id": session.control_session_id,
            "model_executor_identity_sha256": model_executor_identity_sha256,
            "payload_sha256": payload_sha256,
            "task_id": session.task_id,
        }
        prefix = "m4k"
    elif schema_version == "8.0.0":
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "explicit_claim_access_cancellation_id": (explicit_claim_access_cancellation_id),
            "explicit_claim_access_decision_id": (explicit_claim_access_decision_id),
            "explicit_claim_attempt_id": explicit_claim_attempt_id,
            "explicit_claim_entry_id": explicit_claim_entry_id,
            "explicit_claim_execution_release_sha256": (explicit_claim_execution_release_sha256),
            "explicit_claim_failure_terminal_id": (explicit_claim_failure_terminal_id),
            "explicit_claim_inner_workflow_id": (explicit_claim_inner_workflow_id),
            "explicit_claim_proposal_bundle_id": (explicit_claim_proposal_bundle_id),
            "explicit_claim_result_bundle_id": explicit_claim_result_bundle_id,
            "explicit_claim_result_decision_id": (explicit_claim_result_decision_id),
            "model_executor_identity_sha256": model_executor_identity_sha256,
            "payload_sha256": payload_sha256,
            "task_id": session.task_id,
        }
        prefix = "m4j"
    elif schema_version == "7.0.0":
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "model_executor_identity_sha256": model_executor_identity_sha256,
            "payload_sha256": payload_sha256,
            "relevance_access_cancellation_id": (relevance_access_cancellation_id),
            "relevance_access_decision_id": relevance_access_decision_id,
            "relevance_attempt_id": relevance_attempt_id,
            "relevance_entry_id": relevance_entry_id,
            "relevance_execution_release_sha256": (relevance_execution_release_sha256),
            "relevance_proposal_bundle_id": relevance_proposal_bundle_id,
            "relevance_result_bundle_id": relevance_result_bundle_id,
            "relevance_result_decision_id": relevance_result_decision_id,
            "task_id": session.task_id,
        }
        prefix = "m4i"
    elif schema_version == "6.0.0":
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "evidence_attempt_generation": evidence_attempt_generation,
            "evidence_entry_bundle_id": evidence_entry_bundle_id,
            "evidence_execution_release_sha256": (evidence_execution_release_sha256),
            "evidence_network_attempt_id": evidence_network_attempt_id,
            "evidence_network_decision_id": evidence_network_decision_id,
            "payload_sha256": payload_sha256,
            "task_id": session.task_id,
        }
        prefix = "m4g"
    elif schema_version in _HOST_SCHEMA_VERSIONS:
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "model_executor_identity_sha256": (model_executor_identity_sha256),
            "payload_sha256": payload_sha256,
            "task_id": session.task_id,
        }
        prefix = "m4f" if schema_version == "5.0.0" else "m4e"
    elif action_type in _M4C_ACTIONS:
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "payload_sha256": payload_sha256,
            "plan_id": plan_id,
            "task_id": session.task_id,
            "work_node_id": work_node_id,
        }
        prefix = "m4c"
    elif action_type in _M4B_ACTIONS:
        key_payload = {
            "action_type": action_type.value,
            "attempt_number": attempt_number,
            "control_session_id": session.control_session_id,
            "execution_release_sha256": execution_release_sha256,
            "payload_sha256": payload_sha256,
            "plan_id": plan_id,
            "prior_outcome_id": prior_outcome_id,
            "task_id": session.task_id,
            "work_node_id": work_node_id,
        }
        prefix = "m4b"
    else:
        key_payload = {
            "action_type": action_type.value,
            "control_session_id": session.control_session_id,
            "decision_recorded_at_utc": decision_recorded_at_utc,
            "payload_sha256": payload_sha256,
            "provider_config_identity_sha256": provider_config_identity_sha256,
            "task_id": session.task_id,
        }
        prefix = "m4a"
    action_key_sha256 = hashlib.sha256(
        _canonical_bytes(key_payload, "Cannot canonicalize control action key")
    ).hexdigest()
    attempt_label = (
        f"{prefix}-{action_type.value.lower().replace('_', '-')}-{action_key_sha256[:16]}"
    )
    return action_key_sha256, attempt_label


def _reject_sensitive_fields(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ResearchTaskControlStoreError,
        invalid_json_message="Control Artifact is not valid JSON",
        sensitive_field_message="Control Artifact contains a credential field",
        nesting_message="Control Artifact nesting is too deep",
    )


def _normalize_text(value: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ResearchTaskControlStoreError("Control text must be a string")
    normalized = unicodedata.normalize(
        "NFC", value.replace("\r\n", "\n").replace("\r", "\n")
    ).strip()
    if not normalized and not allow_empty:
        return ""
    return normalized


def _normalize_label(value: str, field_name: str) -> str:
    normalized = _normalize_text(value)
    if not normalized or not re.fullmatch(r"[A-Za-z][A-Za-z0-9._-]{0,63}", normalized):
        raise ResearchTaskControlStoreError(f"{field_name} is invalid")
    return normalized


def _validate_task_id(task_id: str) -> None:
    if not isinstance(task_id, str) or not _TASK_ID_PATTERN.fullmatch(task_id) or ".." in task_id:
        raise ResearchTaskControlStoreError("task_id is unsafe")


def _validate_sha256(value: str, field_name: str) -> None:
    if not _SHA256_PATTERN.fullmatch(value):
        raise ResearchTaskControlStoreError(f"{field_name} must be a lowercase SHA256")


def _validate_identity_label(value: str | None, field_name: str) -> None:
    if (
        value is None
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value)
        or ".." in value
    ):
        raise ResearchTaskControlStoreError(f"{field_name} is invalid")


def _validate_relevance_intent_identity(
    *,
    action_type: ControlAction,
    relevance_entry_id: str | None,
    relevance_access_decision_id: str | None,
    relevance_access_cancellation_id: str | None,
    relevance_attempt_id: str | None,
    relevance_execution_release_sha256: str | None,
    relevance_proposal_bundle_id: str | None,
    relevance_result_bundle_id: str | None,
    relevance_result_decision_id: str | None,
) -> None:
    values = {
        "relevance_entry_id": relevance_entry_id,
        "relevance_access_decision_id": relevance_access_decision_id,
        "relevance_access_cancellation_id": relevance_access_cancellation_id,
        "relevance_attempt_id": relevance_attempt_id,
        "relevance_execution_release_sha256": (relevance_execution_release_sha256),
        "relevance_proposal_bundle_id": relevance_proposal_bundle_id,
        "relevance_result_bundle_id": relevance_result_bundle_id,
        "relevance_result_decision_id": relevance_result_decision_id,
    }
    required_by_action = {
        ControlAction.PREPARE_RELEVANCE_ENTRY: frozenset(),
        ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS: frozenset({"relevance_entry_id"}),
        ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS: frozenset(
            {
                "relevance_entry_id",
                "relevance_access_decision_id",
                "relevance_execution_release_sha256",
            }
        ),
        ControlAction.EXECUTE_RELEVANCE_PROPOSAL: frozenset(
            {
                "relevance_entry_id",
                "relevance_access_decision_id",
                "relevance_attempt_id",
                "relevance_execution_release_sha256",
            }
        ),
        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW: frozenset(
            {
                "relevance_entry_id",
                "relevance_access_decision_id",
                "relevance_attempt_id",
                "relevance_execution_release_sha256",
                "relevance_proposal_bundle_id",
            }
        ),
        ControlAction.DECIDE_RELEVANCE_RESULT: frozenset(
            {
                "relevance_entry_id",
                "relevance_access_decision_id",
                "relevance_attempt_id",
                "relevance_execution_release_sha256",
                "relevance_proposal_bundle_id",
                "relevance_result_bundle_id",
            }
        ),
    }
    required = required_by_action[action_type]
    if {key for key, value in values.items() if value is not None} != required:
        raise ResearchTaskControlStoreError(
            "Relevance action identity fields do not match its stage"
        )
    patterns = {
        "relevance_entry_id": r"relevance_entry_[0-9a-f]{16}",
        "relevance_access_decision_id": (r"relevance_access_decision_[0-9a-f]{16}"),
        "relevance_access_cancellation_id": (r"relevance_access_cancellation_[0-9a-f]{16}"),
        "relevance_attempt_id": r"relevance_attempt_[0-9a-f]{16}",
        "relevance_proposal_bundle_id": (r"relevance_proposal_bundle_[0-9a-f]{16}"),
        "relevance_result_bundle_id": r"relevance_result_bundle_[0-9a-f]{16}",
        "relevance_result_decision_id": (r"relevance_result_decision_[0-9a-f]{16}"),
    }
    for field_name, pattern in patterns.items():
        value = values[field_name]
        if value is not None and not re.fullmatch(pattern, value):
            raise ResearchTaskControlStoreError(f"{field_name} is invalid")
    if relevance_execution_release_sha256 is not None:
        _validate_sha256(
            relevance_execution_release_sha256,
            "relevance_execution_release_sha256",
        )


def _validate_explicit_claim_intent_identity(
    *,
    action_type: ControlAction,
    explicit_claim_entry_id: str | None,
    explicit_claim_access_decision_id: str | None,
    explicit_claim_access_cancellation_id: str | None,
    explicit_claim_attempt_id: str | None,
    explicit_claim_execution_release_sha256: str | None,
    explicit_claim_inner_workflow_id: str | None,
    explicit_claim_proposal_bundle_id: str | None,
    explicit_claim_result_bundle_id: str | None,
    explicit_claim_result_decision_id: str | None,
    explicit_claim_failure_terminal_id: str | None,
) -> None:
    values = {
        "explicit_claim_entry_id": explicit_claim_entry_id,
        "explicit_claim_access_decision_id": explicit_claim_access_decision_id,
        "explicit_claim_access_cancellation_id": (explicit_claim_access_cancellation_id),
        "explicit_claim_attempt_id": explicit_claim_attempt_id,
        "explicit_claim_execution_release_sha256": (explicit_claim_execution_release_sha256),
        "explicit_claim_inner_workflow_id": explicit_claim_inner_workflow_id,
        "explicit_claim_proposal_bundle_id": explicit_claim_proposal_bundle_id,
        "explicit_claim_result_bundle_id": explicit_claim_result_bundle_id,
        "explicit_claim_result_decision_id": explicit_claim_result_decision_id,
        "explicit_claim_failure_terminal_id": explicit_claim_failure_terminal_id,
    }
    required_by_action = {
        ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY: frozenset({"explicit_claim_inner_workflow_id"}),
        ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS: frozenset(
            {"explicit_claim_entry_id", "explicit_claim_inner_workflow_id"}
        ),
        ControlAction.CANCEL_EXPLICIT_CLAIM_MODEL_ACCESS: frozenset(
            {
                "explicit_claim_entry_id",
                "explicit_claim_access_decision_id",
                "explicit_claim_execution_release_sha256",
                "explicit_claim_inner_workflow_id",
            }
        ),
        ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: frozenset(
            {
                "explicit_claim_entry_id",
                "explicit_claim_access_decision_id",
                "explicit_claim_attempt_id",
                "explicit_claim_execution_release_sha256",
                "explicit_claim_inner_workflow_id",
            }
        ),
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: frozenset(
            {
                "explicit_claim_entry_id",
                "explicit_claim_access_decision_id",
                "explicit_claim_attempt_id",
                "explicit_claim_execution_release_sha256",
                "explicit_claim_inner_workflow_id",
                "explicit_claim_proposal_bundle_id",
            }
        ),
        ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT: frozenset(
            {
                "explicit_claim_entry_id",
                "explicit_claim_access_decision_id",
                "explicit_claim_attempt_id",
                "explicit_claim_execution_release_sha256",
                "explicit_claim_inner_workflow_id",
                "explicit_claim_proposal_bundle_id",
                "explicit_claim_result_bundle_id",
            }
        ),
    }
    required = required_by_action[action_type]
    if {key for key, value in values.items() if value is not None} != required:
        raise ResearchTaskControlStoreError(
            "Explicit Claim action identity fields do not match its stage"
        )
    patterns = {
        "explicit_claim_entry_id": r"explicit_claim_entry_[0-9a-f]{16}",
        "explicit_claim_access_decision_id": (r"explicit_claim_access_decision_[0-9a-f]{16}"),
        "explicit_claim_access_cancellation_id": (
            r"explicit_claim_access_cancellation_[0-9a-f]{16}"
        ),
        "explicit_claim_attempt_id": r"explicit_claim_attempt_[0-9a-f]{16}",
        "explicit_claim_inner_workflow_id": r"claim_binding_[0-9a-f]{16}",
        "explicit_claim_proposal_bundle_id": (r"explicit_claim_proposal_bundle_[0-9a-f]{16}"),
        "explicit_claim_result_bundle_id": (r"explicit_claim_result_bundle_[0-9a-f]{16}"),
        "explicit_claim_result_decision_id": (r"explicit_claim_result_decision_[0-9a-f]{16}"),
        "explicit_claim_failure_terminal_id": (r"explicit_claim_failure_terminal_[0-9a-f]{16}"),
    }
    for field_name, pattern in patterns.items():
        value = values[field_name]
        if value is not None and not re.fullmatch(pattern, value):
            raise ResearchTaskControlStoreError(f"{field_name} is invalid")
    if explicit_claim_execution_release_sha256 is not None:
        _validate_sha256(
            explicit_claim_execution_release_sha256,
            "explicit_claim_execution_release_sha256",
        )


def _validate_claim_direction_intent_identity(
    *,
    action_type: ControlAction,
    claim_direction_entry_id: str | None,
    claim_direction_access_decision_id: str | None,
    claim_direction_access_cancellation_id: str | None,
    claim_direction_attempt_id: str | None,
    claim_direction_execution_release_sha256: str | None,
    claim_direction_inner_workflow_ids_sha256: str | None,
    claim_direction_proposal_bundle_id: str | None,
    claim_direction_result_bundle_id: str | None,
    claim_direction_result_decision_id: str | None,
    claim_direction_failure_terminal_id: str | None,
    claim_direction_batch_digest: str | None,
) -> None:
    values = {
        "claim_direction_entry_id": claim_direction_entry_id,
        "claim_direction_access_decision_id": claim_direction_access_decision_id,
        "claim_direction_access_cancellation_id": (claim_direction_access_cancellation_id),
        "claim_direction_attempt_id": claim_direction_attempt_id,
        "claim_direction_execution_release_sha256": (claim_direction_execution_release_sha256),
        "claim_direction_inner_workflow_ids_sha256": (claim_direction_inner_workflow_ids_sha256),
        "claim_direction_proposal_bundle_id": claim_direction_proposal_bundle_id,
        "claim_direction_result_bundle_id": claim_direction_result_bundle_id,
        "claim_direction_result_decision_id": claim_direction_result_decision_id,
        "claim_direction_failure_terminal_id": claim_direction_failure_terminal_id,
        "claim_direction_batch_digest": claim_direction_batch_digest,
    }
    common = {
        "claim_direction_inner_workflow_ids_sha256",
        "claim_direction_batch_digest",
    }
    required_by_action = {
        ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY: frozenset(common),
        ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS: frozenset(
            common | {"claim_direction_entry_id"}
        ),
        ControlAction.CANCEL_CLAIM_DIRECTION_MODEL_ACCESS: frozenset(
            common
            | {
                "claim_direction_entry_id",
                "claim_direction_access_decision_id",
                "claim_direction_execution_release_sha256",
            }
        ),
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL: frozenset(
            common
            | {
                "claim_direction_entry_id",
                "claim_direction_access_decision_id",
                "claim_direction_attempt_id",
                "claim_direction_execution_release_sha256",
            }
        ),
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW: frozenset(
            common
            | {
                "claim_direction_entry_id",
                "claim_direction_access_decision_id",
                "claim_direction_attempt_id",
                "claim_direction_execution_release_sha256",
                "claim_direction_proposal_bundle_id",
            }
        ),
        ControlAction.DECIDE_CLAIM_DIRECTION_RESULT: frozenset(
            common
            | {
                "claim_direction_entry_id",
                "claim_direction_access_decision_id",
                "claim_direction_attempt_id",
                "claim_direction_execution_release_sha256",
                "claim_direction_proposal_bundle_id",
                "claim_direction_result_bundle_id",
            }
        ),
    }
    required = required_by_action[action_type]
    if {key for key, value in values.items() if value is not None} != required:
        raise ResearchTaskControlStoreError(
            "Claim Direction action identity fields do not match its stage"
        )
    patterns = {
        "claim_direction_entry_id": r"claim_direction_entry_[0-9a-f]{16}",
        "claim_direction_access_decision_id": (r"claim_direction_access_decision_[0-9a-f]{16}"),
        "claim_direction_access_cancellation_id": (
            r"claim_direction_access_cancellation_[0-9a-f]{16}"
        ),
        "claim_direction_attempt_id": r"claim_direction_attempt_[0-9a-f]{16}",
        "claim_direction_proposal_bundle_id": (r"claim_direction_proposal_bundle_[0-9a-f]{16}"),
        "claim_direction_result_bundle_id": (r"claim_direction_result_bundle_[0-9a-f]{16}"),
        "claim_direction_result_decision_id": (r"claim_direction_result_decision_[0-9a-f]{16}"),
        "claim_direction_failure_terminal_id": (r"claim_direction_failure_terminal_[0-9a-f]{16}"),
    }
    for field_name, pattern in patterns.items():
        value = values[field_name]
        if value is not None and not re.fullmatch(pattern, value):
            raise ResearchTaskControlStoreError(f"{field_name} is invalid")
    for field_name in (
        "claim_direction_execution_release_sha256",
        "claim_direction_inner_workflow_ids_sha256",
        "claim_direction_batch_digest",
    ):
        value = values[field_name]
        if value is not None:
            _validate_sha256(value, field_name)


def _is_m4h_prospective_terminal(payload: Mapping[str, Any]) -> bool:
    return (
        payload.get("schema_version") == "0.2.0"
        and payload.get("terminal_class") == "SEARCH_CITATION_COMPLETE"
        and payload.get("search_status") == "COMPLETE"
        and payload.get("citation_status") == "VERIFIED"
        and payload.get("query_semantic_status") == "PASS"
        and isinstance(payload.get("query_semantic_validation_artifact"), Mapping)
        and payload.get("normalized_failure_code") is None
        and payload.get("credential_scan_passed") is True
        and payload.get("recovery_decision_artifacts") == []
    )


def _validate_utc_datetime(value: str, field_name: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ResearchTaskControlStoreError(f"{field_name} must be an ISO 8601 datetime") from error
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(parsed):
        raise ResearchTaskControlStoreError(f"{field_name} must be UTC")


def _runtime_timestamp(now: Callable[[], datetime]) -> str:
    value = now()
    if value.tzinfo is None or value.utcoffset() != UTC.utcoffset(value):
        raise ResearchTaskControlStoreError("Runtime clock must return a UTC datetime")
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
