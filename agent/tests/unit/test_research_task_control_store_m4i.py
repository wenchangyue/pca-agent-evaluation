from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from tests.unit.test_relevance_entry_source import _coordinator
from tests.unit.test_research_task_control_store import (
    _child_artifact,
    _host_artifact,
)

ENTRY_ID = "relevance_entry_0123456789abcdef"
ACCESS_ID = "relevance_access_decision_0123456789abcdef"
CANCELLATION_ID = "relevance_access_cancellation_0123456789abcdef"
ATTEMPT_ID = "relevance_attempt_0123456789abcdef"
PROPOSAL_ID = "relevance_proposal_bundle_0123456789abcdef"
RESULT_ID = "relevance_result_bundle_0123456789abcdef"
RESULT_DECISION_ID = "relevance_result_decision_0123456789abcdef"
FAILURE_ID = "relevance_failure_terminal_0123456789abcdef"
RELEASE_SHA = "9" * 64
EXECUTOR_SHA = "8" * 64


def _m4h_store(root: Path, *, task_id: str) -> ResearchTaskControlStore:
    coordinator, _ = _coordinator(root, task_id=task_id)
    return coordinator._control


def _artifact(
    root: Path,
    *,
    task_id: str,
    filename: str,
    artifact_type: str,
    payload: dict[str, object],
) -> dict[str, object]:
    return _child_artifact(
        root,
        task_id=task_id,
        filename=filename,
        artifact_type=artifact_type,
        payload=payload,
    )


def _bind_entry(
    root: Path,
    store: ResearchTaskControlStore,
    *,
    task_id: str,
) -> None:
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.PREPARE_RELEVANCE_ENTRY,
            payload_sha256="1" * 64,
            execution_mode="RELEVANCE_RUNTIME",
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="relevance_screening_entry",
            child_result_id=ENTRY_ID,
            child_artifact=_artifact(
                root,
                task_id=task_id,
                filename="relevance-entry-index.json",
                artifact_type="relevance_screening_entry_artifact_index",
                payload={
                    "task_id": task_id,
                    "relevance_entry_id": ENTRY_ID,
                },
            ),
        )


def _approve_access(
    root: Path,
    store: ResearchTaskControlStore,
    *,
    task_id: str,
) -> None:
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_RELEVANCE_MODEL_ACCESS,
            payload_sha256="2" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            relevance_entry_id=ENTRY_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="relevance_model_access_decision",
            child_result_id=ACCESS_ID,
            child_artifact=_artifact(
                root,
                task_id=task_id,
                filename="relevance-access-decision.json",
                artifact_type="relevance_model_access_decision",
                payload={
                    "task_id": task_id,
                    "relevance_entry_id": ENTRY_ID,
                    "relevance_access_decision_id": ACCESS_ID,
                    "action": "APPROVE",
                },
            ),
        )


def _host_artifacts(
    root: Path,
    *,
    task_id: str,
    label: str,
) -> tuple[dict[str, object], dict[str, object]]:
    request = _host_artifact(
        root,
        task_id=task_id,
        filename=f"{label}-request.json",
        payload={"request_id": f"{label}-request"},
        artifact_type="research_task_model_action_request",
    )
    receipt = _host_artifact(
        root,
        task_id=task_id,
        filename=f"{label}-receipt.json",
        payload={"receipt_id": f"{label}-receipt"},
        artifact_type="research_task_model_action_receipt",
    )
    return request, receipt


def test_v7_full_tail_preserves_v1_to_v6_bytes_and_routes_exactly(
    tmp_path: Path,
) -> None:
    task_id = "m4i-control-full"
    store = _m4h_store(tmp_path, task_id=task_id)
    event_path = tmp_path / task_id / "control" / "events.jsonl"
    historical_prefix = event_path.read_bytes()
    historical_events = store.state(task_id).events
    assert len(historical_events) == 9

    _bind_entry(tmp_path, store, task_id=task_id)
    entry_intent = store.state(task_id).events[-2]
    assert entry_intent.schema_version == "7.0.0"
    assert entry_intent.child_attempt_label.startswith("m4i-")
    assert set(entry_intent.to_dict()).isdisjoint(
        {
            "evidence_entry_bundle_id",
            "evidence_network_decision_id",
            "evidence_network_attempt_id",
            "evidence_attempt_generation",
            "evidence_execution_release_sha256",
        }
    )
    _approve_access(tmp_path, store, task_id=task_id)

    proposal_request, proposal_receipt = _host_artifacts(
        tmp_path,
        task_id=task_id,
        label="proposal",
    )
    with store.transaction(task_id) as transaction:
        proposal_intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
            payload_sha256="3" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            model_executor_identity_sha256=EXECUTOR_SHA,
            model_action_request_artifact=proposal_request,
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_attempt_id=ATTEMPT_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
        )
        proposal_payload = {
            "task_id": task_id,
            "relevance_proposal_bundle_id": PROPOSAL_ID,
            "relevance_entry_id": ENTRY_ID,
            "relevance_access_decision_id": ACCESS_ID,
            "relevance_attempt_id": ATTEMPT_ID,
            "relevance_execution_release_sha256": RELEASE_SHA,
        }
        transaction.append_action_binding(
            source_action_intent_event_id=proposal_intent.event_id,
            child_result_type="relevance_proposal_bundle",
            child_result_id=PROPOSAL_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="relevance-proposal-index.json",
                artifact_type="relevance_proposal_bundle_artifact_index",
                payload=proposal_payload,
            ),
            model_action_receipt_artifact=proposal_receipt,
        )

    review_request, review_receipt = _host_artifacts(
        tmp_path,
        task_id=task_id,
        label="review",
    )
    with store.transaction(task_id) as transaction:
        review_intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
            payload_sha256="4" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            model_executor_identity_sha256="7" * 64,
            model_action_request_artifact=review_request,
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_attempt_id=ATTEMPT_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
            relevance_proposal_bundle_id=PROPOSAL_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=review_intent.event_id,
            child_result_type="relevance_result_bundle",
            child_result_id=RESULT_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="relevance-result-index.json",
                artifact_type="relevance_result_bundle_artifact_index",
                payload={
                    **proposal_payload,
                    "relevance_result_bundle_id": RESULT_ID,
                },
            ),
            model_action_receipt_artifact=review_receipt,
        )

    with store.transaction(task_id) as transaction:
        decision_intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_RELEVANCE_RESULT,
            payload_sha256="5" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_attempt_id=ATTEMPT_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
            relevance_proposal_bundle_id=PROPOSAL_ID,
            relevance_result_bundle_id=RESULT_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=decision_intent.event_id,
            child_result_type="relevance_result_researcher_decision",
            child_result_id=RESULT_DECISION_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="relevance-result-decision.json",
                artifact_type="relevance_result_researcher_decision",
                payload={
                    **proposal_payload,
                    "relevance_result_bundle_id": RESULT_ID,
                    "relevance_result_decision_id": RESULT_DECISION_ID,
                    "action": "ACCEPT",
                },
            ),
        )

    final_state = store.state(task_id)
    assert final_state.control_revision == 19
    assert final_state.pending_action_intent is None
    assert event_path.read_bytes().startswith(historical_prefix)
    assert final_state.events[:9] == historical_events
    with (
        store.transaction(task_id) as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="PREPARE_EXPLICIT_CLAIM_ENTRY",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.DECIDE_RELEVANCE_RESULT,
            payload_sha256="6" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_attempt_id=ATTEMPT_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
            relevance_proposal_bundle_id=PROPOSAL_ID,
            relevance_result_bundle_id=RESULT_ID,
        )


def test_v7_access_cancellation_closes_release_before_proposal(
    tmp_path: Path,
) -> None:
    task_id = "m4i-control-cancel"
    store = _m4h_store(tmp_path, task_id=task_id)
    _bind_entry(tmp_path, store, task_id=task_id)
    _approve_access(tmp_path, store, task_id=task_id)

    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.CANCEL_RELEVANCE_MODEL_ACCESS,
            payload_sha256="3" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="relevance_model_access_cancellation",
            child_result_id=CANCELLATION_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="relevance-cancellation.json",
                artifact_type="relevance_model_access_cancellation",
                payload={
                    "task_id": task_id,
                    "relevance_entry_id": ENTRY_ID,
                    "relevance_access_decision_id": ACCESS_ID,
                    "relevance_access_cancellation_id": CANCELLATION_ID,
                    "relevance_execution_release_sha256": RELEASE_SHA,
                },
            ),
        )

    with (
        store.transaction(task_id) as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="no further automatic action",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
            payload_sha256="4" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            model_executor_identity_sha256=EXECUTOR_SHA,
            model_action_request_artifact=_host_artifacts(
                tmp_path,
                task_id=task_id,
                label="cancelled-proposal",
            )[0],
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_attempt_id=ATTEMPT_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
        )


def test_v7_host_failure_terminal_needs_no_fabricated_receipt(
    tmp_path: Path,
) -> None:
    task_id = "m4i-control-hard-block"
    store = _m4h_store(tmp_path, task_id=task_id)
    _bind_entry(tmp_path, store, task_id=task_id)
    _approve_access(tmp_path, store, task_id=task_id)
    request, _ = _host_artifacts(tmp_path, task_id=task_id, label="lost-proposal")

    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
            payload_sha256="3" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            model_executor_identity_sha256=EXECUTOR_SHA,
            model_action_request_artifact=request,
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_attempt_id=ATTEMPT_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="relevance_attempt_failure_terminal",
            child_result_id=FAILURE_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="relevance-failure.json",
                artifact_type="relevance_attempt_failure_terminal",
                payload={
                    "task_id": task_id,
                    "relevance_failure_terminal_id": FAILURE_ID,
                    "relevance_attempt_id": ATTEMPT_ID,
                    "source_action_key_sha256": intent.action_key_sha256,
                },
            ),
        )

    with (
        store.transaction(task_id) as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="no further automatic action",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
            payload_sha256="3" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            model_executor_identity_sha256=EXECUTOR_SHA,
            model_action_request_artifact=request,
            relevance_entry_id=ENTRY_ID,
            relevance_access_decision_id=ACCESS_ID,
            relevance_attempt_id=ATTEMPT_ID,
            relevance_execution_release_sha256=RELEASE_SHA,
        )
