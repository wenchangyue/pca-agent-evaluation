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
from tests.unit.test_research_task_control_store_m4i import (
    ACCESS_ID as RELEVANCE_ACCESS_ID,
)
from tests.unit.test_research_task_control_store_m4i import (
    ATTEMPT_ID as RELEVANCE_ATTEMPT_ID,
)
from tests.unit.test_research_task_control_store_m4i import (
    ENTRY_ID as RELEVANCE_ENTRY_ID,
)
from tests.unit.test_research_task_control_store_m4i import (
    PROPOSAL_ID as RELEVANCE_PROPOSAL_ID,
)
from tests.unit.test_research_task_control_store_m4i import (
    RELEASE_SHA as RELEVANCE_RELEASE_SHA,
)
from tests.unit.test_research_task_control_store_m4i import (
    RESULT_DECISION_ID as RELEVANCE_RESULT_DECISION_ID,
)
from tests.unit.test_research_task_control_store_m4i import (
    RESULT_ID as RELEVANCE_RESULT_ID,
)
from tests.unit.test_research_task_control_store_m4i import (
    _approve_access,
    _bind_entry,
    _host_artifacts,
)

ENTRY_ID = "explicit_claim_entry_0123456789abcdef"
ACCESS_ID = "explicit_claim_access_decision_0123456789abcdef"
CANCELLATION_ID = "explicit_claim_access_cancellation_0123456789abcdef"
ATTEMPT_ID = "explicit_claim_attempt_0123456789abcdef"
WORKFLOW_ID = "claim_binding_0123456789abcdef"
PROPOSAL_ID = "explicit_claim_proposal_bundle_0123456789abcdef"
RESULT_ID = "explicit_claim_result_bundle_0123456789abcdef"
RESULT_DECISION_ID = "explicit_claim_result_decision_0123456789abcdef"
FAILURE_ID = "explicit_claim_failure_terminal_0123456789abcdef"
RELEASE_SHA = "6" * 64
EXECUTOR_SHA = "5" * 64


def _m4i_accepted_store(root: Path, *, task_id: str) -> ResearchTaskControlStore:
    coordinator, _ = _coordinator(root, task_id=task_id)
    store = coordinator._control
    _bind_entry(root, store, task_id=task_id)
    _approve_access(root, store, task_id=task_id)
    proposal_request, proposal_receipt = _host_artifacts(
        root, task_id=task_id, label="m4i-proposal"
    )
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
            payload_sha256="a" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            model_executor_identity_sha256="a" * 64,
            model_action_request_artifact=proposal_request,
            relevance_entry_id=RELEVANCE_ENTRY_ID,
            relevance_access_decision_id=RELEVANCE_ACCESS_ID,
            relevance_attempt_id=RELEVANCE_ATTEMPT_ID,
            relevance_execution_release_sha256=RELEVANCE_RELEASE_SHA,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="relevance_proposal_bundle",
            child_result_id=RELEVANCE_PROPOSAL_ID,
            child_artifact=_artifact(
                root,
                task_id=task_id,
                filename="m4i-proposal-index.json",
                artifact_type="relevance_proposal_bundle_artifact_index",
                payload={
                    "task_id": task_id,
                    "relevance_entry_id": RELEVANCE_ENTRY_ID,
                    "relevance_access_decision_id": RELEVANCE_ACCESS_ID,
                    "relevance_attempt_id": RELEVANCE_ATTEMPT_ID,
                    "relevance_execution_release_sha256": RELEVANCE_RELEASE_SHA,
                    "relevance_proposal_bundle_id": RELEVANCE_PROPOSAL_ID,
                },
            ),
            model_action_receipt_artifact=proposal_receipt,
        )
    review_request, review_receipt = _host_artifacts(root, task_id=task_id, label="m4i-review")
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
            payload_sha256="b" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            model_executor_identity_sha256="b" * 64,
            model_action_request_artifact=review_request,
            relevance_entry_id=RELEVANCE_ENTRY_ID,
            relevance_access_decision_id=RELEVANCE_ACCESS_ID,
            relevance_attempt_id=RELEVANCE_ATTEMPT_ID,
            relevance_execution_release_sha256=RELEVANCE_RELEASE_SHA,
            relevance_proposal_bundle_id=RELEVANCE_PROPOSAL_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="relevance_result_bundle",
            child_result_id=RELEVANCE_RESULT_ID,
            child_artifact=_artifact(
                root,
                task_id=task_id,
                filename="m4i-result-index.json",
                artifact_type="relevance_result_bundle_artifact_index",
                payload={
                    "task_id": task_id,
                    "relevance_entry_id": RELEVANCE_ENTRY_ID,
                    "relevance_access_decision_id": RELEVANCE_ACCESS_ID,
                    "relevance_attempt_id": RELEVANCE_ATTEMPT_ID,
                    "relevance_execution_release_sha256": RELEVANCE_RELEASE_SHA,
                    "relevance_proposal_bundle_id": RELEVANCE_PROPOSAL_ID,
                    "relevance_result_bundle_id": RELEVANCE_RESULT_ID,
                },
            ),
            model_action_receipt_artifact=review_receipt,
        )
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_RELEVANCE_RESULT,
            payload_sha256="c" * 64,
            execution_mode="RELEVANCE_RUNTIME",
            relevance_entry_id=RELEVANCE_ENTRY_ID,
            relevance_access_decision_id=RELEVANCE_ACCESS_ID,
            relevance_attempt_id=RELEVANCE_ATTEMPT_ID,
            relevance_execution_release_sha256=RELEVANCE_RELEASE_SHA,
            relevance_proposal_bundle_id=RELEVANCE_PROPOSAL_ID,
            relevance_result_bundle_id=RELEVANCE_RESULT_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="relevance_result_researcher_decision",
            child_result_id=RELEVANCE_RESULT_DECISION_ID,
            child_artifact=_artifact(
                root,
                task_id=task_id,
                filename="m4i-result-decision.json",
                artifact_type="relevance_result_researcher_decision",
                payload={
                    "task_id": task_id,
                    "relevance_entry_id": RELEVANCE_ENTRY_ID,
                    "relevance_access_decision_id": RELEVANCE_ACCESS_ID,
                    "relevance_attempt_id": RELEVANCE_ATTEMPT_ID,
                    "relevance_execution_release_sha256": RELEVANCE_RELEASE_SHA,
                    "relevance_proposal_bundle_id": RELEVANCE_PROPOSAL_ID,
                    "relevance_result_bundle_id": RELEVANCE_RESULT_ID,
                    "relevance_result_decision_id": RELEVANCE_RESULT_DECISION_ID,
                    "action": "ACCEPT",
                },
            ),
        )
    return store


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


def _explicit_payload(task_id: str) -> dict[str, object]:
    return {
        "task_id": task_id,
        "explicit_claim_entry_id": ENTRY_ID,
        "explicit_claim_access_decision_id": ACCESS_ID,
        "explicit_claim_attempt_id": ATTEMPT_ID,
        "explicit_claim_execution_release_sha256": RELEASE_SHA,
        "inner_explicit_claim_workflow_id": WORKFLOW_ID,
        "explicit_claim_proposal_bundle_id": PROPOSAL_ID,
    }


def _prepare_and_approve(root: Path, store: ResearchTaskControlStore, *, task_id: str) -> None:
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
            payload_sha256="1" * 64,
            execution_mode="EXPLICIT_CLAIM_RUNTIME",
            explicit_claim_inner_workflow_id=WORKFLOW_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="managed_explicit_claim_entry",
            child_result_id=ENTRY_ID,
            child_artifact=_artifact(
                root,
                task_id=task_id,
                filename="explicit-entry-index.json",
                artifact_type="managed_explicit_claim_entry_artifact_index",
                payload={
                    "task_id": task_id,
                    "explicit_claim_entry_id": ENTRY_ID,
                    "inner_explicit_claim_workflow_id": WORKFLOW_ID,
                },
            ),
        )
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS,
            payload_sha256="2" * 64,
            execution_mode="EXPLICIT_CLAIM_RUNTIME",
            explicit_claim_entry_id=ENTRY_ID,
            explicit_claim_inner_workflow_id=WORKFLOW_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="explicit_claim_model_access_decision",
            child_result_id=ACCESS_ID,
            child_artifact=_artifact(
                root,
                task_id=task_id,
                filename="explicit-access.json",
                artifact_type="explicit_claim_model_access_decision",
                payload={
                    "task_id": task_id,
                    "explicit_claim_entry_id": ENTRY_ID,
                    "inner_explicit_claim_workflow_id": WORKFLOW_ID,
                    "explicit_claim_access_decision_id": ACCESS_ID,
                    "action": "APPROVE",
                },
            ),
        )


def test_v8_full_tail_preserves_historical_bytes_and_closes_after_decision(
    tmp_path: Path,
) -> None:
    task_id = "m4j-control-full"
    store = _m4i_accepted_store(tmp_path, task_id=task_id)
    event_path = tmp_path / task_id / "control" / "events.jsonl"
    historical_prefix = event_path.read_bytes()
    _prepare_and_approve(tmp_path, store, task_id=task_id)

    proposal_request, proposal_receipt = _host_artifacts(
        tmp_path, task_id=task_id, label="m4j-proposal"
    )
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
            payload_sha256="3" * 64,
            execution_mode="EXPLICIT_CLAIM_RUNTIME",
            model_executor_identity_sha256=EXECUTOR_SHA,
            model_action_request_artifact=proposal_request,
            explicit_claim_entry_id=ENTRY_ID,
            explicit_claim_access_decision_id=ACCESS_ID,
            explicit_claim_attempt_id=ATTEMPT_ID,
            explicit_claim_execution_release_sha256=RELEASE_SHA,
            explicit_claim_inner_workflow_id=WORKFLOW_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="managed_explicit_claim_proposal_bundle",
            child_result_id=PROPOSAL_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="explicit-proposal-index.json",
                artifact_type="managed_explicit_claim_proposal_bundle_artifact_index",
                payload=_explicit_payload(task_id),
            ),
            model_action_receipt_artifact=proposal_receipt,
        )

    review_request, review_receipt = _host_artifacts(tmp_path, task_id=task_id, label="m4j-review")
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
            payload_sha256="4" * 64,
            execution_mode="EXPLICIT_CLAIM_RUNTIME",
            model_executor_identity_sha256="4" * 64,
            model_action_request_artifact=review_request,
            explicit_claim_entry_id=ENTRY_ID,
            explicit_claim_access_decision_id=ACCESS_ID,
            explicit_claim_attempt_id=ATTEMPT_ID,
            explicit_claim_execution_release_sha256=RELEASE_SHA,
            explicit_claim_inner_workflow_id=WORKFLOW_ID,
            explicit_claim_proposal_bundle_id=PROPOSAL_ID,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="managed_explicit_claim_result_bundle",
            child_result_id=RESULT_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="explicit-result-index.json",
                artifact_type="managed_explicit_claim_result_bundle_artifact_index",
                payload={
                    **_explicit_payload(task_id),
                    "explicit_claim_result_bundle_id": RESULT_ID,
                },
            ),
            model_action_receipt_artifact=review_receipt,
        )

    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECIDE_EXPLICIT_CLAIM_RESULT,
            payload_sha256="5" * 64,
            execution_mode="EXPLICIT_CLAIM_RUNTIME",
            explicit_claim_entry_id=ENTRY_ID,
            explicit_claim_access_decision_id=ACCESS_ID,
            explicit_claim_attempt_id=ATTEMPT_ID,
            explicit_claim_execution_release_sha256=RELEASE_SHA,
            explicit_claim_inner_workflow_id=WORKFLOW_ID,
            explicit_claim_proposal_bundle_id=PROPOSAL_ID,
            explicit_claim_result_bundle_id=RESULT_ID,
        )
        binding = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="explicit_claim_result_researcher_decision",
            child_result_id=RESULT_DECISION_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="explicit-result-decision.json",
                artifact_type="explicit_claim_result_researcher_decision",
                payload={
                    **_explicit_payload(task_id),
                    "explicit_claim_result_bundle_id": RESULT_ID,
                    "explicit_claim_result_decision_id": RESULT_DECISION_ID,
                    "action": "ACCEPT",
                },
            ),
        )
    assert binding.schema_version == "8.0.0"
    assert event_path.read_bytes().startswith(historical_prefix)
    assert store.state(task_id).pending_action_intent is None
    with (
        store.transaction(task_id) as transaction,
        pytest.raises(ResearchTaskControlStoreError, match="no further automatic action"),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY,
            payload_sha256="6" * 64,
            execution_mode="EXPLICIT_CLAIM_RUNTIME",
            explicit_claim_inner_workflow_id=WORKFLOW_ID,
        )


def test_v8_host_failure_binds_explicit_terminal_identity_without_receipt(
    tmp_path: Path,
) -> None:
    task_id = "m4j-control-failure"
    store = _m4i_accepted_store(tmp_path, task_id=task_id)
    _prepare_and_approve(tmp_path, store, task_id=task_id)
    request = _host_artifact(
        tmp_path,
        task_id=task_id,
        filename="m4j-failed-request.json",
        payload={"request_id": "m4j-failed-request"},
        artifact_type="research_task_model_action_request",
    )
    with store.transaction(task_id) as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
            payload_sha256="3" * 64,
            execution_mode="EXPLICIT_CLAIM_RUNTIME",
            model_executor_identity_sha256=EXECUTOR_SHA,
            model_action_request_artifact=request,
            explicit_claim_entry_id=ENTRY_ID,
            explicit_claim_access_decision_id=ACCESS_ID,
            explicit_claim_attempt_id=ATTEMPT_ID,
            explicit_claim_execution_release_sha256=RELEASE_SHA,
            explicit_claim_inner_workflow_id=WORKFLOW_ID,
        )
        binding = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="explicit_claim_attempt_failure_terminal",
            child_result_id=FAILURE_ID,
            child_artifact=_artifact(
                tmp_path,
                task_id=task_id,
                filename="explicit-failure.json",
                artifact_type="explicit_claim_attempt_failure_terminal",
                payload={
                    "task_id": task_id,
                    "explicit_claim_failure_terminal_id": FAILURE_ID,
                    "explicit_claim_attempt_id": ATTEMPT_ID,
                    "source_action_key_sha256": intent.action_key_sha256,
                },
            ),
        )
    assert binding.explicit_claim_failure_terminal_id == FAILURE_ID
    assert binding.model_action_receipt_artifact is None
