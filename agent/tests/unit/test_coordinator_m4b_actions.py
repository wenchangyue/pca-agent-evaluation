from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from pca_research_agent.analysis.review import REVIEW_DIMENSIONS
from pca_research_agent.coordinator.models import ControlAction
from pca_research_agent.coordinator.outcomes import build_action_outcome
from pca_research_agent.coordinator.service import ResearchTaskCoordinator
from pca_research_agent.coordinator.store import ResearchTaskControlStore
from pca_research_agent.planning.runtime import (
    RuntimeArtifactReference,
    WorkNodeEvent,
    WorkNodeEventType,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    write_private,
)


def _artifact(
    root: Path,
    *,
    artifact_type: str,
    relative_path: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    content = canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="fixture serialization failed",
    )
    write_private(path, content)
    return artifact_reference(
        artifact_type=artifact_type,
        relative_path=relative_path,
        content=content,
    )


def _bootstrap(root: Path) -> ResearchTaskControlStore:
    control = ResearchTaskControlStore(
        root,
        now=lambda: datetime(2026, 8, 12, 12, 0, tzinfo=UTC),
    )
    control.start_session(task_id="task-1", raw_request="Synthetic PCa question")
    actions = (
        (
            ControlAction.DECOMPOSE,
            "task_decomposition_bundle",
            "decomposition_1111111111111111",
            "task_decomposition_bundle_artifact_index",
        ),
        (
            ControlAction.FOCUS_SELECT,
            "focused_plan_review_bundle",
            "focused_review_1111111111111111",
            "focused_plan_review_artifact_index",
        ),
        (
            ControlAction.COMPILE_FOCUSED_PLAN,
            "focused_plan_compilation_bundle",
            "focused_compilation_1111111111111111",
            "focused_plan_compilation_artifact_index",
        ),
    )
    for index, (action, result_type, result_id, artifact_type) in enumerate(
        actions,
        start=2,
    ):
        artifact = _artifact(
            root,
            artifact_type=artifact_type,
            relative_path=f"task-1/fixtures/bootstrap-{index}.json",
            payload={"result_id": result_id},
        )
        with control.transaction("task-1") as transaction:
            intent = transaction.append_action_intent(
                action_type=action,
                payload_sha256=str(index) * 64,
                provider_config_identity_sha256=(
                    "9" * 64
                    if action is not ControlAction.COMPILE_FOCUSED_PLAN
                    else None
                ),
                decision_recorded_at_utc=(
                    "2026-08-12T12:00:00Z"
                    if action is ControlAction.COMPILE_FOCUSED_PLAN
                    else None
                ),
            )
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type=result_type,
                child_result_id=result_id,
                child_artifact=artifact,
            )
    return control


def _scope_artifact(artifact_type: str, filename: str) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": f"task-1/{filename}",
        "sha256": "1" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }


def _scope_binding() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "delivery_scope_contract_id": "delivery_scope_contract_0123456789abcdef",
        "delivery_scope_version": 1,
        "delivery_scope_contract_artifact": _scope_artifact(
            "research_task_delivery_scope_contract",
            "scope/contract.json",
        ),
        "delivery_scope_approval_id": "delivery_scope_decision_0123456789abcdef",
        "delivery_scope_approval_artifact": _scope_artifact(
            "research_task_delivery_scope_approval_manifest",
            "scope/approval.json",
        ),
        "scope_item_id": "scope_0123456789abcdef",
        "scope_item_sha256": "2" * 64,
        "required_delivery_item_digests": [],
    }


def _release() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "execution_release_id": "",
        "status": "READY_FOR_ROOT_EXECUTION",
        "blocker_codes": [],
        "task_id": "task-1",
        "plan_id": "plan_0123456789abcdef",
        "plan_version": 1,
        "plan_artifact": _scope_artifact(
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
            error_message="fixture serialization failed",
        )
    ).hexdigest()
    payload["execution_release_id"] = f"execution_release_{digest[:16]}"
    return payload


def _dependent_release() -> dict[str, Any]:
    payload = _release()
    payload.update(
        {
            "schema_version": "3.0.0",
            "status": "READY_FOR_DEPENDENT_EXECUTION",
            "dependency_completion_artifacts": [
                _scope_artifact("work_node_completion", "completion.json")
            ],
            "input_disposition": {
                "input_disposition_id": "input_disposition_0123456789abcdef",
                "status": "DEPENDENCY_INPUTS_BOUND",
                "completed_dependency_work_node_ids": [
                    "work_1111111111111111"
                ],
            },
            "work_node_input_binding_id": "input_binding_0123456789abcdef",
            "work_node_input_binding_artifact": _scope_artifact(
                "work_node_input_binding",
                "binding.json",
            ),
            "io_contract_id": "pca.io.synthetic",
            "io_contract_version": "1.0.0",
            "io_contract_sha256": "6" * 64,
            "terminal_protocol": "OPTIONAL_VERIFIER",
            "dependent_execution_enabled": True,
            "dependent_invocation_registry_sha256": "7" * 64,
            "invocation_registration_id": (
                "dependent_invocation_0123456789abcdef"
            ),
            "invocation_registration_sha256": "8" * 64,
            "invocation_kind": "SOURCE_ANALYSIS_ID",
            "result_artifact_type": "optional_cox_verifier_manifest",
            "result_schema_version": "1.1.0",
            "requires_leaf": True,
        }
    )
    payload["execution_release_id"] = ""
    digest = hashlib.sha256(
        canonical_json_bytes(
            payload,
            error_type=AssertionError,
            error_message="fixture serialization failed",
        )
    ).hexdigest()
    payload["execution_release_id"] = f"execution_release_{digest[:16]}"
    return payload


def _event(
    event_type: WorkNodeEventType,
    *,
    artifact: RuntimeArtifactReference | None = None,
    error_code: str | None = None,
    error_message: str | None = None,
    sequence: int = 2,
) -> WorkNodeEvent:
    return WorkNodeEvent(
        schema_version="2.0.0",
        event_id=f"plan_event_{sequence:016x}",
        task_id="task-1",
        plan_id="plan_0123456789abcdef",
        plan_version=1,
        work_node_id="work_0123456789abcdef",
        sequence=sequence,
        event_type=event_type,
        attempt_id="attempt_0123456789abcdef",
        attempt_number=1,
        max_attempts=3,
        idempotency_key=f"test:{sequence}",
        artifact=artifact,
        error_code=error_code,
        error_message=error_message,
        previous_event_id=(
            "plan_event_0000000000000001" if sequence > 1 else None
        ),
        occurred_at_utc="2026-08-12T12:00:00+00:00",
        scope_binding=_scope_binding(),
    )


def _bind_execution_outcome(
    root: Path,
    control: ResearchTaskControlStore,
    coordinator: ResearchTaskCoordinator,
    *,
    release: dict[str, Any],
    release_artifact: dict[str, Any],
    source_event: WorkNodeEvent,
    outcome_class: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_NEXT_WORK_NODE,
            payload_sha256="6" * 64,
            expected_action=ControlAction.EXECUTE_NEXT_WORK_NODE,
            plan_id=release["plan_id"],
            work_node_id=release["work_node_id"],
            attempt_number=1,
            execution_release_sha256=release_artifact["sha256"],
            prior_outcome_id=None,
        )
        outcome = build_action_outcome(
            intent=intent,
            control_session_id=transaction.state().session.control_session_id,
            outcome_class=outcome_class,
            execution_release_id=release["execution_release_id"],
            execution_release_artifact=release_artifact,
            source_work_node_event=source_event,
            error_code=(
                "WORK_NODE_EXECUTION_FAILED"
                if outcome_class == "EXECUTION_FAILED_RETRYABLE"
                else None
            ),
        )
        artifact = coordinator._action_outcomes.persist(outcome)
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id=outcome["action_outcome_id"],
            child_artifact=artifact,
        )
    return outcome, artifact


def test_interrupted_recovery_appends_only_abandonment_outcome(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    started = _event(WorkNodeEventType.EXECUTION_STARTED, sequence=1)
    failed = _event(
        WorkNodeEventType.EXECUTION_FAILED,
        error_code="INTERRUPTED_EXECUTION",
        error_message="Operator confirmed process interruption.",
        sequence=2,
    )
    recover_calls = 0

    class Executor:
        def recover_interrupted_attempt(self, **_: Any) -> None:
            nonlocal recover_calls
            recover_calls += 1

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        plan_executor=Executor(),  # type: ignore[arg-type]
    )
    events = iter((started, failed))
    coordinator._m4b_attempt_event = lambda **_: next(events)  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "WORK_NODE_RETRY_DECISION_REQUIRED",
    }
    state = control.state("task-1")

    with control.transaction("task-1") as transaction:
        result = coordinator._advance_m4b(
            transaction=transaction,
            state=state,
            snapshot={
                "next_action_context": {
                    "plan_id": started.plan_id,
                    "work_node_id": started.work_node_id,
                    "attempt_number": 1,
                    "last_event_id": started.event_id,
                }
            },
            action=ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
            operator_reason="Operator confirmed process interruption.",
            retry_decision=None,
            review_payload=None,
            expected_action_key_sha256=None,
        )

    assert recover_calls == 1
    assert result["status"] == "WORK_NODE_RETRY_DECISION_REQUIRED"
    binding = control.state("task-1").latest_binding
    assert binding is not None
    outcome, _ = coordinator._action_outcomes.load(
        task_id="task-1",
        action_outcome_id=str(binding.child_result_id),
    )
    assert outcome["outcome_class"] == "INTERRUPTED_ATTEMPT_ABANDONED"
    assert outcome["execution_release_id"] is None


def test_pending_interrupted_recovery_reuses_existing_failure_without_child_call(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    started = _event(WorkNodeEventType.EXECUTION_STARTED, sequence=1)
    failed = _event(
        WorkNodeEventType.EXECUTION_FAILED,
        error_code="INTERRUPTED_EXECUTION",
        error_message="Operator confirmed process interruption.",
        sequence=2,
    )
    current = started
    recover_calls = 0

    class Executor:
        def recover_interrupted_attempt(self, **_: Any) -> None:
            nonlocal current, recover_calls
            recover_calls += 1
            current = failed
            raise KeyboardInterrupt("crash after child failure event")

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        plan_executor=Executor(),  # type: ignore[arg-type]
    )
    coordinator._m4b_attempt_event = lambda **_: current  # type: ignore[method-assign]
    coordinator._m4b_attempt_started_event = lambda **_: started  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "WORK_NODE_RETRY_DECISION_REQUIRED",
    }
    initial = control.state("task-1")
    live_snapshot = {
        "next_action_context": {
            "plan_id": started.plan_id,
            "work_node_id": started.work_node_id,
            "attempt_number": 1,
            "last_event_id": started.event_id,
        }
    }

    with (
        pytest.raises(KeyboardInterrupt),
        control.transaction("task-1") as transaction,
    ):
        coordinator._advance_m4b(
            transaction=transaction,
            state=initial,
            snapshot=live_snapshot,
            action=ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
            operator_reason="Operator confirmed process interruption.",
            retry_decision=None,
            review_payload=None,
            expected_action_key_sha256=None,
        )
    pending = control.state("task-1")
    assert pending.pending_action_intent is not None

    with control.transaction("task-1") as transaction:
        result = coordinator._advance_m4b(
            transaction=transaction,
            state=pending,
            snapshot={
                "next_action_context": {
                    "plan_id": started.plan_id,
                    "work_node_id": started.work_node_id,
                    "attempt_number": 1,
                    "execution_release_sha256": None,
                    "prior_outcome_id": None,
                }
            },
            action=ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
            operator_reason="Operator confirmed process interruption.",
            retry_decision=None,
            review_payload=None,
            expected_action_key_sha256=None,
        )

    assert recover_calls == 1
    assert result["status"] == "WORK_NODE_RETRY_DECISION_REQUIRED"
    outcome_id = str(control.state("task-1").latest_binding.child_result_id)  # type: ignore[union-attr]
    outcome, _ = coordinator._action_outcomes.load(
        task_id="task-1",
        action_outcome_id=outcome_id,
    )
    assert outcome["outcome_class"] == "INTERRUPTED_ATTEMPT_ABANDONED"
    assert outcome["error_code"] == "INTERRUPTED_EXECUTION"


def test_pending_execute_rebuilds_interrupted_abandonment_class(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    coordinator = ResearchTaskCoordinator(tmp_path, control_store=control)
    release = _release()
    release_artifact = coordinator._execution_release_store.persist(release)
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.EXECUTE_NEXT_WORK_NODE,
            payload_sha256="6" * 64,
            expected_action=ControlAction.EXECUTE_NEXT_WORK_NODE,
            plan_id=release["plan_id"],
            work_node_id=release["work_node_id"],
            attempt_number=1,
            execution_release_sha256=release_artifact["sha256"],
            prior_outcome_id=None,
        )
    failed = _event(
        WorkNodeEventType.EXECUTION_FAILED,
        error_code="INTERRUPTED_EXECUTION",
        error_message="Operator confirmed process interruption.",
    )
    coordinator._m4b_attempt_event = lambda **_: failed  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "WORK_NODE_RETRY_DECISION_REQUIRED",
    }
    pending = control.state("task-1")

    with control.transaction("task-1") as transaction:
        coordinator._recover_pending_execution_outcome(
            transaction=transaction,
            state=pending,
            intent=intent,
            operator_reason="Operator confirmed process interruption.",
            expected_action_key_sha256=intent.action_key_sha256,
        )

    binding = control.state("task-1").latest_binding
    assert binding is not None
    outcome, _ = coordinator._action_outcomes.load(
        task_id="task-1",
        action_outcome_id=str(binding.child_result_id),
    )
    assert outcome["outcome_class"] == "INTERRUPTED_ATTEMPT_ABANDONED"
    assert outcome["error_code"] == "INTERRUPTED_EXECUTION"


@pytest.mark.parametrize(
    ("event_type", "expected_outcome"),
    (
        (
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            "EXECUTION_TERMINAL_COMPLETED",
        ),
        (
            WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
            "EXECUTION_TERMINAL_BLOCKED",
        ),
    ),
)
def test_v3_execution_dispatches_dependent_and_binds_terminal_outcome(
    tmp_path: Path,
    event_type: WorkNodeEventType,
    expected_outcome: str,
) -> None:
    control = _bootstrap(tmp_path)
    release = _dependent_release()
    dependent_calls = 0
    root_calls = 0

    class Executor:
        def execute_dependent_released(self, **_: Any) -> None:
            nonlocal dependent_calls
            dependent_calls += 1

        def execute_released(self, **_: Any) -> None:
            nonlocal root_calls
            root_calls += 1

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        plan_executor=Executor(),  # type: ignore[arg-type]
    )
    release_artifact = coordinator._execution_release_store.persist(release)
    terminal = _event(
        event_type,
        artifact=RuntimeArtifactReference(
            artifact_type="work_node_terminal_record",
            relative_path="task-1/terminal.json",
            sha256="9" * 64,
            byte_size=1,
            media_type="application/json",
        ),
    )
    coordinator._m4b_attempt_event = lambda **_: terminal  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "TEST_PROJECTED",
    }
    state = control.state("task-1")
    with control.transaction("task-1") as transaction:
        result = coordinator._advance_m4b(
            transaction=transaction,
            state=state,
            snapshot={
                "next_action_context": {
                    "execution_release_id": release["execution_release_id"],
                    "execution_release_artifact": release_artifact,
                    "plan_id": release["plan_id"],
                    "work_node_id": release["work_node_id"],
                    "attempt_number": 1,
                }
            },
            action=ControlAction.EXECUTE_NEXT_WORK_NODE,
            operator_reason=None,
            retry_decision=None,
            review_payload=None,
            expected_action_key_sha256=None,
        )

    assert result["status"] == "TEST_PROJECTED"
    assert dependent_calls == 1
    assert root_calls == 0
    binding = control.state("task-1").latest_binding
    assert binding is not None
    outcome, _ = coordinator._action_outcomes.load(
        task_id="task-1",
        action_outcome_id=str(binding.child_result_id),
    )
    assert outcome["outcome_class"] == expected_outcome
    assert outcome["source_work_node_event_id"] == terminal.event_id


def test_standalone_recovery_adopts_exact_stage_before_abandonment(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    coordinator = ResearchTaskCoordinator(tmp_path, control_store=control)
    release = _release()
    release_artifact = coordinator._execution_release_store.persist(release)
    started = _event(WorkNodeEventType.EXECUTION_STARTED, sequence=1)
    succeeded = _event(
        WorkNodeEventType.EXECUTION_SUCCEEDED,
        artifact=RuntimeArtifactReference(
            artifact_type="analysis_stage_manifest",
            relative_path="task-1/analyses/analysis_0123456789abcdef/stage_manifest.json",
            sha256="7" * 64,
            byte_size=1,
            media_type="application/json",
        ),
        sequence=2,
    )
    prior_outcome = {
        "action_outcome_id": "action_outcome_0123456789abcdef",
        "execution_release_id": release["execution_release_id"],
        "execution_release_artifact": release_artifact,
    }
    stage = {
        "plan_context": {
            "attempt_id": started.attempt_id,
            "attempt_number": 1,
        }
    }
    events = iter((started, succeeded))
    recover_calls = 0
    success_calls = 0

    class Executor:
        def recover_interrupted_attempt(self, **_: Any) -> None:
            nonlocal recover_calls
            recover_calls += 1

    class ExecutionStore:
        def __init__(self, _: Path) -> None:
            pass

        def record_execution_succeeded(self, **_: Any) -> None:
            nonlocal success_calls
            success_calls += 1

    coordinator._plan_executor = Executor()  # type: ignore[assignment]
    coordinator._plan_execution_store = ExecutionStore(tmp_path)  # type: ignore[assignment]
    coordinator._m4b_attempt_event = lambda **_: next(events)  # type: ignore[method-assign]
    coordinator._latest_m4b_outcome_for_attempt = (  # type: ignore[method-assign]
        lambda *_args, **_kwargs: (
            prior_outcome,
            {"artifact_type": "research_task_action_outcome"},
            SimpleNamespace(),
        )
    )
    coordinator._recoverable_attempt_stage = lambda **_: stage  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "WORK_NODE_SCIENTIFIC_REVIEW_REQUIRED",
    }
    state = control.state("task-1")
    with (
        patch(
            "pca_research_agent.coordinator.service.ResearchPlanStore"
        ) as plan_store,
        control.transaction("task-1") as transaction,
    ):
        plan_store.return_value.load.return_value = SimpleNamespace()
        result = coordinator._advance_m4b(
            transaction=transaction,
            state=state,
            snapshot={
                "next_action_context": {
                    "plan_id": started.plan_id,
                    "work_node_id": started.work_node_id,
                    "attempt_number": 1,
                    "last_event_id": started.event_id,
                }
            },
            action=ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
            operator_reason="Would abandon only if no exact stage existed.",
            retry_decision=None,
            review_payload=None,
            expected_action_key_sha256=None,
        )

    assert success_calls == 1
    assert recover_calls == 0
    assert result["status"] == "WORK_NODE_SCIENTIFIC_REVIEW_REQUIRED"


def test_dependent_recovery_refuses_abandonment_when_terminal_is_adoptable(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    coordinator = ResearchTaskCoordinator(tmp_path, control_store=control)
    release = _dependent_release()
    release_artifact = coordinator._execution_release_store.persist(release)
    started = _event(WorkNodeEventType.EXECUTION_STARTED, sequence=1)
    prior_outcome = {
        "action_outcome_id": "action_outcome_0123456789abcdef",
        "execution_release_id": release["execution_release_id"],
        "execution_release_artifact": release_artifact,
    }
    inspect_calls = 0
    recover_calls = 0

    class Executor:
        def inspect_dependent_terminal(self, **_: Any) -> dict[str, str]:
            nonlocal inspect_calls
            inspect_calls += 1
            return {"status": "PASS"}

        def recover_interrupted_attempt(self, **_: Any) -> None:
            nonlocal recover_calls
            recover_calls += 1

    coordinator._plan_executor = Executor()  # type: ignore[assignment]
    coordinator._m4b_attempt_event = lambda **_: started  # type: ignore[method-assign]
    coordinator._m4b_attempt_started_event = lambda **_: started  # type: ignore[method-assign]
    coordinator._latest_m4b_outcome_for_attempt = (  # type: ignore[method-assign]
        lambda *_args, **_kwargs: (
            prior_outcome,
            {"artifact_type": "research_task_action_outcome"},
            SimpleNamespace(),
        )
    )
    state = control.state("task-1")

    with (
        pytest.raises(
            RuntimeError,
            match="DEPENDENT_TERMINAL_ADOPTION_REQUIRED",
        ),
        control.transaction("task-1") as transaction,
    ):
        coordinator._advance_m4b(
            transaction=transaction,
            state=state,
            snapshot={
                "next_action_context": {
                    "plan_id": started.plan_id,
                    "work_node_id": started.work_node_id,
                    "attempt_number": 1,
                    "last_event_id": started.event_id,
                }
            },
            action=ControlAction.RECOVER_INTERRUPTED_WORK_NODE_ATTEMPT,
            operator_reason="Operator requested abandonment.",
            retry_decision=None,
            review_payload=None,
            expected_action_key_sha256=None,
        )

    assert inspect_calls == 1
    assert recover_calls == 0


def test_retry_decision_persists_authorization_without_running_workflow(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    coordinator = ResearchTaskCoordinator(tmp_path, control_store=control)
    release = _release()
    release_artifact = coordinator._execution_release_store.persist(release)
    failed = _event(
        WorkNodeEventType.EXECUTION_FAILED,
        error_code="SYNTHETIC_FAILURE",
        error_message="Synthetic failure.",
    )
    failed_outcome, _ = _bind_execution_outcome(
        tmp_path,
        control,
        coordinator,
        release=release,
        release_artifact=release_artifact,
        source_event=failed,
        outcome_class="EXECUTION_FAILED_RETRYABLE",
    )
    coordinator._m4b_attempt_event = lambda **_: failed  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "WORK_NODE_EXECUTION_READY",
    }
    state = control.state("task-1")

    with control.transaction("task-1") as transaction:
        result = coordinator._advance_m4b(
            transaction=transaction,
            state=state,
            snapshot={
                "next_action_context": {
                    "plan_id": failed.plan_id,
                    "work_node_id": failed.work_node_id,
                    "attempt_number": 1,
                    "last_event_id": failed.event_id,
                }
            },
            action=ControlAction.DECIDE_WORK_NODE_RETRY,
            operator_reason=None,
            retry_decision={
                "decision": "RETRY_UNCHANGED_WORK_NODE",
                "decided_by": "researcher-1",
                "decided_at_utc": "2026-08-12T12:00:00+00:00",
                "rationale": "The failure was operational and inputs remain unchanged.",
            },
            review_payload=None,
            expected_action_key_sha256=None,
        )

    assert result["status"] == "WORK_NODE_EXECUTION_READY"
    binding = control.state("task-1").latest_binding
    assert binding is not None
    outcome, _ = coordinator._action_outcomes.load(
        task_id="task-1",
        action_outcome_id=str(binding.child_result_id),
    )
    assert outcome["outcome_class"] == "RETRY_AUTHORIZED"
    assert outcome["prior_outcome_id"] == failed_outcome["action_outcome_id"]
    assert outcome["retry_decision_id"].startswith("retry_decision_")
    coordinator._execution_releases.resolve = lambda **_: SimpleNamespace(  # type: ignore[method-assign]
        current_plan=SimpleNamespace(plan_id=failed.plan_id),
        current_history=SimpleNamespace(
            state=SimpleNamespace(
                node=lambda _: SimpleNamespace(
                    status=WorkNodeRuntimeStatus.FAILED_RETRYABLE,
                    attempt_count=1,
                )
            )
        ),
    )
    authorization = coordinator._dependent_retry_authorization(
        state=control.state("task-1"),
        plan_id=failed.plan_id,
        work_node_id=failed.work_node_id,
    )
    assert authorization is not None
    assert authorization["prior_outcome_id"] == outcome["action_outcome_id"]
    assert authorization["retry_decision_id"] == outcome["retry_decision_id"]
    assert authorization["failed_work_node_event_id"] == failed.event_id


def test_review_action_binds_reconciled_review_outcome(tmp_path: Path) -> None:
    control = _bootstrap(tmp_path)
    release = _release()
    coordinator = ResearchTaskCoordinator(tmp_path, control_store=control)
    release_artifact = coordinator._execution_release_store.persist(release)
    stage_artifact = _artifact(
        tmp_path,
        artifact_type="analysis_stage_manifest",
        relative_path=(
            "task-1/analyses/analysis_0123456789abcdef/stage_manifest.json"
        ),
        payload={
            "task_id": "task-1",
            "analysis_id": "analysis_0123456789abcdef",
            "workflow_id": "pca.test.synthetic",
            "workflow_version": "0.1.0",
            "status": "SCIENTIFIC_REVIEW_REQUIRED",
        },
    )
    succeeded = _event(
        WorkNodeEventType.EXECUTION_SUCCEEDED,
        artifact=RuntimeArtifactReference.from_dict(stage_artifact),
    )
    execution_outcome, _ = _bind_execution_outcome(
        tmp_path,
        control,
        coordinator,
        release=release,
        release_artifact=release_artifact,
        source_event=succeeded,
        outcome_class="EXECUTION_REVIEW_REQUIRED",
    )
    completion_artifact = _artifact(
        tmp_path,
        artifact_type="work_node_completion",
        relative_path="task-1/completions/completion.json",
        payload={"status": "COMPLETED"},
    )
    approved = _event(
        WorkNodeEventType.REVIEW_APPROVED,
        artifact=RuntimeArtifactReference.from_dict(completion_artifact),
        sequence=3,
    )
    review_calls = 0

    class Reviews:
        def finalize(self, **_: Any) -> dict[str, Any]:
            nonlocal review_calls
            review_calls += 1
            return {"status": "APPROVED"}

    class Executor:
        def reconcile_analysis_review(self, **_: Any) -> Any:
            return SimpleNamespace(status=WorkNodeRuntimeStatus.COMPLETED)

    coordinator._analysis_reviews = Reviews()  # type: ignore[assignment]
    coordinator._plan_executor = Executor()  # type: ignore[assignment]
    coordinator._m4b_attempt_event = lambda **_: approved  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "COVERAGE_EPOCH_REQUIRED",
    }
    review = {
        "schema_version": "1.0.0",
        "task_id": "task-1",
        "analysis_id": "analysis_0123456789abcdef",
        "stage_manifest_sha256": stage_artifact["sha256"],
        "model_provenance": {
            "provider": "OpenAI",
            "model": "gpt-5.6-sol",
            "host": "CODEX_HOST",
            "prompt_version": "analysis-review-v1",
            "role": "SCIENTIFIC_REVIEWER",
        },
        "recommendation": "APPROVE",
        "dimensions": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": f"{dimension} passed.",
            }
            for dimension in REVIEW_DIMENSIONS
        ],
        "critical_issues": [],
        "warnings": [],
        "approved_interpretation": "Synthetic interpretation.",
        "claim_boundary": "No causal claim.",
        "limitations": ["Synthetic test only."],
        "summary": "Approved for the synthetic test.",
    }
    state = control.state("task-1")

    with control.transaction("task-1") as transaction:
        result = coordinator._advance_m4b(
            transaction=transaction,
            state=state,
            snapshot={
                "next_action_context": {
                    "plan_id": succeeded.plan_id,
                    "work_node_id": succeeded.work_node_id,
                    "attempt_number": 1,
                    "analysis_id": "analysis_0123456789abcdef",
                    "stage_artifact": stage_artifact,
                    "execution_release_id": release["execution_release_id"],
                    "execution_release_artifact": release_artifact,
                    "prior_outcome_id": execution_outcome["action_outcome_id"],
                }
            },
            action=ControlAction.FINALIZE_WORK_NODE_REVIEW,
            operator_reason=None,
            retry_decision=None,
            review_payload=review,
            expected_action_key_sha256=None,
        )

    assert review_calls == 1
    assert result["status"] == "COVERAGE_EPOCH_REQUIRED"
    binding = control.state("task-1").latest_binding
    assert binding is not None
    outcome, _ = coordinator._action_outcomes.load(
        task_id="task-1",
        action_outcome_id=str(binding.child_result_id),
    )
    assert outcome["outcome_class"] == "REVIEW_COMPLETED"
    assert outcome["source_work_node_event_id"] == approved.event_id
