from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from pca_research_agent.coordinator.execution import WorkNodeExecutionReleaseStore
from pca_research_agent.coordinator.models import (
    ControlAction,
    ControlEvent,
    ControlEventKind,
)
from pca_research_agent.coordinator.outcomes import (
    CoordinatorOutcomeError,
    ResearchTaskActionOutcomeStore,
    WorkNodeRetryDecisionStore,
    build_action_outcome,
    build_retry_decision,
)
from pca_research_agent.planning.runtime import (
    RuntimeArtifactReference,
    WorkNodeEvent,
    WorkNodeEventType,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def _artifact(artifact_type: str, filename: str) -> dict[str, object]:
    return {
        "artifact_type": artifact_type,
        "relative_path": f"task-1/{filename}",
        "sha256": "1" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }


def _scope_binding() -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "delivery_scope_contract_id": "delivery_scope_contract_0123456789abcdef",
        "delivery_scope_version": 1,
        "delivery_scope_contract_artifact": _artifact(
            "research_task_delivery_scope_contract",
            "delivery_scope/contract.json",
        ),
        "delivery_scope_approval_id": "delivery_scope_decision_0123456789abcdef",
        "delivery_scope_approval_artifact": _artifact(
            "research_task_delivery_scope_approval_manifest",
            "delivery_scope/approval.json",
        ),
        "scope_item_id": "scope_0123456789abcdef",
        "scope_item_sha256": "2" * 64,
        "required_delivery_item_digests": [],
    }


def _release() -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "1.0.0",
        "execution_release_id": "",
        "status": "READY_FOR_ROOT_EXECUTION",
        "blocker_codes": [],
        "task_id": "task-1",
        "plan_id": "plan_0123456789abcdef",
        "plan_version": 1,
        "plan_artifact": _artifact(
            "research_plan_graph",
            "plans/plan_0123456789abcdef/research_plan_graph.json",
        ),
        "lineage_plan_ids": ["plan_0123456789abcdef"],
        "execution_event_count": 0,
        "execution_event_head_id": None,
        "execution_event_head_sha256": None,
        "work_node_id": "work_0123456789abcdef",
        "work_node_sha256": "3" * 64,
        "capability_id": "pca.test.synthetic",
        "capability_version": "0.1.0",
        "adapter": "tests.SyntheticWorkflow",
        "capability_registry_sha256": "4" * 64,
        "analysis_workflow_registry_sha256": "5" * 64,
        "scope_binding": _scope_binding(),
        "attempt_number_to_claim": 1,
        "dependency_completion_artifacts": [],
        "input_types": ["research_question"],
        "output_types": ["analysis_stage"],
        "execution_constraints": [],
        "dataset_passport_admission": {
            "status": "NOT_REQUIRED",
            "intended_use": None,
            "dataset_passport_artifact": None,
        },
        "input_disposition": {
            "input_disposition_id": "input_disposition_0123456789abcdef",
            "status": "ROOT_EXTERNAL_INPUTS",
            "completed_dependency_work_node_ids": [],
        },
        "retry_authorization": None,
    }
    digest = hashlib.sha256(
        canonical_json_bytes(
            payload,
            error_type=AssertionError,
            error_message="fixture failed",
        )
    ).hexdigest()
    payload["execution_release_id"] = f"execution_release_{digest[:16]}"
    return payload


def _intent(release_sha256: str) -> ControlEvent:
    return ControlEvent(
        schema_version="2.0.0",
        event_id="control_event_0123456789abcdef",
        task_id="task-1",
        control_revision=8,
        event_kind=ControlEventKind.ACTION_INTENT,
        occurred_at_utc="2026-08-12T12:00:00Z",
        previous_event_id="control_event_1111111111111111",
        previous_event_sha256="6" * 64,
        session_artifact=None,
        action_type=ControlAction.EXECUTE_NEXT_WORK_NODE,
        action_key_sha256="7" * 64,
        payload_sha256="8" * 64,
        provider_config_identity_sha256=None,
        child_attempt_label="m4b-execute-next-work-node-0123456789abcdef",
        decision_recorded_at_utc=None,
        source_action_intent_event_id=None,
        child_result_type=None,
        child_result_id=None,
        child_artifact=None,
        plan_id="plan_0123456789abcdef",
        work_node_id="work_0123456789abcdef",
        attempt_number=1,
        execution_release_sha256=release_sha256,
        prior_outcome_id=None,
    )


def _failed_event() -> WorkNodeEvent:
    return WorkNodeEvent(
        schema_version="2.0.0",
        event_id="plan_event_0123456789abcdef",
        task_id="task-1",
        plan_id="plan_0123456789abcdef",
        plan_version=1,
        work_node_id="work_0123456789abcdef",
        sequence=2,
        event_type=WorkNodeEventType.EXECUTION_FAILED,
        attempt_id="attempt_0123456789abcdef",
        attempt_number=1,
        max_attempts=3,
        idempotency_key="failure:attempt_0123456789abcdef:test",
        artifact=None,
        error_code="WORKFLOW_FAILED",
        error_message="Synthetic failure",
        previous_event_id="plan_event_1111111111111111",
        occurred_at_utc="2026-08-12T12:00:01Z",
        scope_binding=_scope_binding(),
    )


def test_action_outcome_and_retry_decision_are_content_addressed(
    tmp_path: Path,
) -> None:
    (tmp_path / "task-1").mkdir(mode=0o700)
    release = _release()
    release_store = WorkNodeExecutionReleaseStore(tmp_path)
    release_artifact = release_store.persist(release)
    intent = _intent(str(release_artifact["sha256"]))
    failed_event = _failed_event()
    outcome = build_action_outcome(
        intent=intent,
        control_session_id="control_session_0123456789abcdef",
        outcome_class="EXECUTION_FAILED_RETRYABLE",
        execution_release_id=str(release["execution_release_id"]),
        execution_release_artifact=release_artifact,
        source_work_node_event=failed_event,
        error_code="WORKFLOW_FAILED",
    )
    outcome_store = ResearchTaskActionOutcomeStore(tmp_path)
    outcome_artifact = outcome_store.persist(outcome)

    retry = build_retry_decision(
        failed_outcome=outcome,
        failed_outcome_artifact=outcome_artifact,
        source_release=release,
        source_release_artifact=release_artifact,
        failed_event=failed_event,
        decision="RETRY_UNCHANGED_WORK_NODE",
        decided_by="researcher-1",
        decided_at_utc="2026-08-12T12:00:02Z",
        rationale="Retry the unchanged synthetic WorkNode after a transient failure.",
    )
    retry_store = WorkNodeRetryDecisionStore(tmp_path)
    retry_artifact = retry_store.persist(retry)

    loaded_outcome, replayed_outcome_artifact = outcome_store.load(
        task_id="task-1",
        action_outcome_id=str(outcome["action_outcome_id"]),
    )
    loaded_retry, replayed_retry_artifact = retry_store.load(
        task_id="task-1",
        retry_decision_id=str(retry["retry_decision_id"]),
    )

    assert loaded_outcome == outcome
    assert replayed_outcome_artifact == outcome_artifact
    assert loaded_retry == retry
    assert replayed_retry_artifact == retry_artifact
    assert retry["retry_attempt_number"] == 2
    assert "error_message" not in outcome


@pytest.mark.parametrize(
    ("outcome_class", "event_type"),
    (
        (
            "EXECUTION_TERMINAL_COMPLETED",
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
        ),
        (
            "EXECUTION_TERMINAL_BLOCKED",
            WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
        ),
    ),
)
def test_terminal_outcome_requires_exact_nonretryable_protocol_event(
    tmp_path: Path,
    outcome_class: str,
    event_type: WorkNodeEventType,
) -> None:
    release = _release()
    release_artifact = _artifact(
        "work_node_execution_release",
        "execution_releases/release.json",
    )
    intent = _intent(str(release_artifact["sha256"]))
    terminal = replace(
        _failed_event(),
        event_type=event_type,
        artifact=RuntimeArtifactReference.from_dict(
            _artifact("work_node_terminal_record", "terminal.json")
        ),
        error_code=None,
        error_message=None,
    )
    outcome = build_action_outcome(
        intent=intent,
        control_session_id="control_session_0123456789abcdef",
        outcome_class=outcome_class,
        execution_release_id=str(release["execution_release_id"]),
        execution_release_artifact=release_artifact,
        source_work_node_event=terminal,
    )
    assert outcome["outcome_class"] == outcome_class
    assert outcome["source_work_node_event_id"] == terminal.event_id
    (tmp_path / "task-1").mkdir(mode=0o700)
    stored = ResearchTaskActionOutcomeStore(tmp_path).persist(outcome)
    assert stored["artifact_type"] == "research_task_action_outcome"

    wrong = (
        WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED
        if event_type is WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED
        else WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED
    )
    with pytest.raises(CoordinatorOutcomeError) as mismatch:
        build_action_outcome(
            intent=intent,
            control_session_id="control_session_0123456789abcdef",
            outcome_class=outcome_class,
            execution_release_id=str(release["execution_release_id"]),
            execution_release_artifact=release_artifact,
            source_work_node_event=replace(terminal, event_type=wrong),
        )
    assert mismatch.value.code == "WORK_NODE_EVENT_BINDING_MISMATCH"

    with pytest.raises(CoordinatorOutcomeError) as retry:
        build_retry_decision(
            failed_outcome=outcome,
            failed_outcome_artifact=_artifact(
                "research_task_action_outcome",
                "terminal-outcome.json",
            ),
            source_release=release,
            source_release_artifact=release_artifact,
            failed_event=terminal,
            decision="RETRY_UNCHANGED_WORK_NODE",
            decided_by="researcher-1",
            decided_at_utc="2026-08-12T12:00:02Z",
            rationale="A terminal protocol is not retryable.",
        )
    assert retry.value.code == "FAILED_OUTCOME_NOT_RETRYABLE"
