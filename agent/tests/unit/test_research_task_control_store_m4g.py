from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from tests.unit.test_research_task_control_store import (
    _bind_decompose,
    _child_artifact,
    _host_artifact,
    _start,
)

ENTRY_ID = "evidence_entry_0123456789abcdef"
DECISION_ID = "evidence_network_decision_0123456789abcdef"
ATTEMPT_ID = "evidence_network_attempt_0123456789abcdef"
TERMINAL_ID = "evidence_network_terminal_0123456789abcdef"
RELEASE_SHA = "8" * 64


def _bind_evidence_entry(
    root: Path, store: ResearchTaskControlStore
) -> None:
    request = _host_artifact(
        root,
        task_id="task-1",
        filename="evidence-request-m4g.json",
        payload={"request_id": "evidence-request-m4g"},
        artifact_type="research_task_model_action_request",
    )
    child = _child_artifact(
        root,
        task_id="task-1",
        filename="evidence-entry-index-m4g.json",
        payload={"bundle_id": ENTRY_ID},
        artifact_type="evidence_entry_artifact_index",
    )
    _bind_decompose(root, store)
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            payload_sha256="5" * 64,
            expected_action=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256="7" * 64,
            model_action_request_artifact=request,
        )
    receipt = _host_artifact(
        root,
        task_id="task-1",
        filename="evidence-receipt-m4g.json",
        payload={"intent_event_id": intent.event_id},
        artifact_type="research_task_model_action_receipt",
    )
    with store.transaction("task-1") as transaction:
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="evidence_entry_bundle",
            child_result_id=ENTRY_ID,
            child_artifact=child,
            model_action_receipt_artifact=receipt,
        )


def _decision_artifact(root: Path, *, action: str):
    return _child_artifact(
        root,
        task_id="task-1",
        filename=f"network-decision-{action.lower()}.json",
        payload={
            "decision_id": DECISION_ID,
            "task_id": "task-1",
            "evidence_entry_bundle_id": ENTRY_ID,
            "action": action,
        },
        artifact_type="evidence_network_researcher_decision",
    )


def test_v6_approval_execution_and_terminal_are_exactly_bound(tmp_path: Path) -> None:
    store = _start(tmp_path)
    _bind_evidence_entry(tmp_path, store)
    with store.transaction("task-1") as transaction:
        decision_intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
            payload_sha256="6" * 64,
            execution_mode="EVIDENCE_NETWORK",
            evidence_entry_bundle_id=ENTRY_ID,
        )
    payload = decision_intent.to_dict()
    assert decision_intent.schema_version == "6.0.0"
    assert decision_intent.child_attempt_label.startswith("m4g-")
    assert payload["evidence_entry_bundle_id"] == ENTRY_ID
    assert payload["evidence_network_decision_id"] is None
    assert "plan_id" not in payload
    assert "model_action_request_artifact" not in payload

    with (
        store.transaction("task-1") as transaction,
        pytest.raises(ResearchTaskControlStoreError, match="different action intent"),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
            payload_sha256="6" * 64,
            execution_mode="EVIDENCE_NETWORK",
            evidence_entry_bundle_id=ENTRY_ID,
            evidence_network_decision_id=DECISION_ID,
        )

    decision_artifact = _decision_artifact(tmp_path, action="APPROVE")
    with store.transaction("task-1") as transaction:
        decision_binding = transaction.append_action_binding(
            source_action_intent_event_id=decision_intent.event_id,
            child_result_type="evidence_network_researcher_decision",
            child_result_id=DECISION_ID,
            child_artifact=decision_artifact,
        )
    assert decision_binding.schema_version == "6.0.0"

    with store.transaction("task-1") as transaction:
        execution_intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
            payload_sha256="7" * 64,
            execution_mode="EVIDENCE_NETWORK",
            evidence_entry_bundle_id=ENTRY_ID,
            evidence_network_decision_id=DECISION_ID,
            evidence_network_attempt_id=ATTEMPT_ID,
            evidence_attempt_generation=1,
            evidence_execution_release_sha256=RELEASE_SHA,
        )
    assert execution_intent.evidence_attempt_generation == 1

    terminal_artifact = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="evidence-network-terminal.json",
        payload={
            "terminal_id": TERMINAL_ID,
            "task_id": "task-1",
            "attempt_id": ATTEMPT_ID,
            "execution_release_sha256": RELEASE_SHA,
            "decision_id": DECISION_ID,
        },
        artifact_type="evidence_network_terminal",
    )
    with store.transaction("task-1") as transaction:
        transaction.append_action_binding(
            source_action_intent_event_id=execution_intent.event_id,
            child_result_type="evidence_network_terminal",
            child_result_id=TERMINAL_ID,
            child_artifact=terminal_artifact,
        )

    state = store.state("task-1")
    assert state.control_revision == 9
    assert state.pending_action_intent is None
    with (
        store.transaction("task-1") as transaction,
        pytest.raises(ResearchTaskControlStoreError, match="no further automatic action"),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
            payload_sha256="9" * 64,
            execution_mode="EVIDENCE_NETWORK",
            evidence_entry_bundle_id=ENTRY_ID,
        )


def test_v6_reject_closes_network_branch(tmp_path: Path) -> None:
    store = _start(tmp_path)
    _bind_evidence_entry(tmp_path, store)
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_EVIDENCE_NETWORK_ACCESS,
            payload_sha256="6" * 64,
            execution_mode="EVIDENCE_NETWORK",
            evidence_entry_bundle_id=ENTRY_ID,
        )
    with store.transaction("task-1") as transaction:
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="evidence_network_researcher_decision",
            child_result_id=DECISION_ID,
            child_artifact=_decision_artifact(tmp_path, action="REJECT"),
        )

    with (
        store.transaction("task-1") as transaction,
        pytest.raises(ResearchTaskControlStoreError, match="no further automatic action"),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_EVIDENCE_SEARCH_CITATION,
            payload_sha256="7" * 64,
            execution_mode="EVIDENCE_NETWORK",
            evidence_entry_bundle_id=ENTRY_ID,
            evidence_network_decision_id=DECISION_ID,
            evidence_network_attempt_id=ATTEMPT_ID,
            evidence_attempt_generation=1,
            evidence_execution_release_sha256=RELEASE_SHA,
        )


def test_v5_projection_does_not_include_v6_fields(tmp_path: Path) -> None:
    store = _start(tmp_path)
    _bind_evidence_entry(tmp_path, store)
    state = store.state("task-1")
    v5_intent = next(event for event in state.events if event.schema_version == "5.0.0")
    assert not {
        "evidence_entry_bundle_id",
        "evidence_network_decision_id",
        "evidence_network_attempt_id",
        "evidence_attempt_generation",
        "evidence_execution_release_sha256",
    }.intersection(v5_intent.to_dict())
