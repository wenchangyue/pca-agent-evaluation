from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.coordinator.store import ResearchTaskControlTransaction
from pca_research_agent.planning.executor import AnalysisPlanExecutor
from pca_research_agent.task_completion.coverage import ExecutionCoverageEpochCapture
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_plan_execution_runtime import _finalize, _WorkflowFactory
from tests.unit.test_research_task_coordinator_m5_f2 import (
    PROPOSER,
    REVIEWER,
    TASK_ID,
    _adopt_proposal,
    _coordinator,
    _prepare_authoring,
    _proposal_result,
    _stage_receipt,
)

F3_NOW = datetime(2035, 1, 2, 12, 0, tzinfo=UTC)


def _approve_delivery_scope(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    after_authoring = _prepare_authoring(coordinator)
    proposal_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_authoring["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    proposal_result = _proposal_result(proposal_prepare)
    after_proposal = _adopt_proposal(
        coordinator,
        proposal_prepare,
        proposal_result,
    )
    after_review_packet = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_proposal["control_revision"],
        action_type=ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW,
    )
    review_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_review_packet["control_revision"],
        action_type=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        executor_assertion=REVIEWER,
    )
    review_result = _review(
        "APPROVE",
        reviewer_id=model_executor_identity(**REVIEWER),
    )
    after_review = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=review_prepare["control_revision"],
        action_type=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        action_key_sha256=review_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=review_result,
        stage_receipts=_stage_receipt(
            review_prepare,
            result=review_result,
            executor=REVIEWER,
            session_digit="b",
            independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
        ),
    )
    return coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_review["control_revision"],
        action_type=ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
        researcher_decision=_decision(
            "APPROVE",
            researcher_id="researcher-yue-md-phd",
        ),
    )


def _settled_coordinator(
    root: Path,
    *,
    recommendation: str = "APPROVE",
) -> tuple[ResearchTaskCoordinator, Any, Any]:
    coordinator, focused = _coordinator(root)
    _approve_delivery_scope(coordinator)
    contract = coordinator._delivery_scope_contracts.lineage(task_id=TASK_ID)[-1]
    plan = focused.result.plan
    capability_id = plan.nodes[0].capability_id
    registered = coordinator._workflow_registry.by_capability(
        capability_id,
        plan.nodes[0].capability_version,
    )
    execution_registry = SimpleNamespace(
        by_capability=lambda *_: replace(
            registered,
            factory=_WorkflowFactory(capability_id, [None]),
        )
    )
    executor = AnalysisPlanExecutor(  # type: ignore[arg-type]
        execution_registry,
        coordinator._capability_registry,
    )
    stage = executor.execute(
        runs_root=root,
        task_id=TASK_ID,
        plan_id=plan.plan_id,
        work_node_id=plan.nodes[0].work_node_id,
        delivery_scope_contract_id=contract.delivery_scope_contract_id,
    )
    _finalize(
        root=root,
        task_id=TASK_ID,
        analysis_id=str(stage["analysis_id"]),
        recommendation=recommendation,
    )
    executor.reconcile_analysis_review(
        runs_root=root,
        task_id=TASK_ID,
        analysis_id=str(stage["analysis_id"]),
    )
    coordinator._now = lambda: F3_NOW
    coordinator._control._now = lambda: F3_NOW
    coordinator._delivery_scope_contracts._now = lambda: F3_NOW
    snapshot = coordinator.inspect(task_id=TASK_ID)
    assert snapshot["next_action"] == ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH.value
    return coordinator, focused, contract


def _capture(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    snapshot = coordinator.inspect(task_id=TASK_ID)
    return coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=snapshot["control_revision"],
        action_type=ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
    )


def _adjudicate(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    snapshot = coordinator.inspect(task_id=TASK_ID)
    return coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=snapshot["control_revision"],
        action_type=ControlAction.ADJUDICATE_EXECUTION_COVERAGE,
    )


def test_m5_f3_recovers_capture_and_adjudication_after_child_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    original_append = ResearchTaskControlTransaction.append_action_binding
    crash_type = {"value": "execution_coverage_epoch"}

    def _lose_response(
        transaction: ResearchTaskControlTransaction,
        **kwargs: Any,
    ) -> Any:
        if kwargs.get("child_result_type") == crash_type["value"]:
            crash_type["value"] = "already-raised"
            raise RuntimeError("simulated response loss after E2o child persistence")
        return original_append(transaction, **kwargs)

    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        _lose_response,
    )
    with pytest.raises(RuntimeError, match="simulated response loss"):
        _capture(coordinator)
    pending_capture = coordinator.inspect(task_id=TASK_ID)
    assert pending_capture["next_action"] == ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH.value
    after_capture = _capture(coordinator)
    assert after_capture["next_action"] == ControlAction.ADJUDICATE_EXECUTION_COVERAGE.value

    crash_type["value"] = "execution_coverage_matrix"
    with pytest.raises(RuntimeError, match="simulated response loss"):
        _adjudicate(coordinator)
    pending_matrix = coordinator.inspect(task_id=TASK_ID)
    assert pending_matrix["next_action"] == ControlAction.ADJUDICATE_EXECUTION_COVERAGE.value
    after_matrix = _adjudicate(coordinator)
    assert after_matrix["next_action"] != ControlAction.ADJUDICATE_EXECUTION_COVERAGE.value
    bindings = coordinator._m5_active_bindings(coordinator._control.state(TASK_ID))
    assert bindings[ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH].child_result_id
    assert bindings[ControlAction.ADJUDICATE_EXECUTION_COVERAGE].child_result_id


def test_m5_f3_ambiguity_selection_is_exact_and_source_bound(tmp_path: Path) -> None:
    coordinator, _, contract = _settled_coordinator(tmp_path)
    after_capture = _capture(coordinator)
    first_epoch_id = str(
        coordinator._m5_active_bindings(coordinator._control.state(TASK_ID))[
            ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH
        ].child_result_id
    )
    second = ExecutionCoverageEpochCapture(
        tmp_path,
        capability_registry=coordinator._capability_registry,
        workflow_registry=coordinator._workflow_registry,
        now=lambda: F3_NOW + timedelta(minutes=1),
    ).capture(
        task_id=TASK_ID,
        delivery_scope_contract_id=contract.delivery_scope_contract_id,
    )
    assert second.coverage_epoch_id != first_epoch_id
    coordinator._now = lambda: F3_NOW + timedelta(minutes=2)
    coordinator._control._now = lambda: F3_NOW + timedelta(minutes=2)
    ambiguous = coordinator.inspect(task_id=TASK_ID)
    assert ambiguous["next_action"] == ControlAction.SELECT_COVERAGE_EPOCH.value
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="exact current candidate",
    ):
        coordinator.advance(
            task_id=TASK_ID,
            expected_control_revision=ambiguous["control_revision"],
            action_type=ControlAction.SELECT_COVERAGE_EPOCH,
            researcher_decision={
                "selected_coverage_epoch_id": "coverage_epoch_0000000000000000",
                "researcher_id": "researcher-yue-md-phd",
                "selection_reason": "Wrong candidate must fail.",
                "confirmation": {
                    "confirmed_exact_candidate_inventory": True,
                    "confirmed_selected_epoch_identity": True,
                },
            },
        )
    selected = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=ambiguous["control_revision"],
        action_type=ControlAction.SELECT_COVERAGE_EPOCH,
        researcher_decision={
            "selected_coverage_epoch_id": second.coverage_epoch_id,
            "researcher_id": "researcher-yue-md-phd",
            "selection_reason": "Use the later exact immutable source epoch.",
            "confirmation": {
                "confirmed_exact_candidate_inventory": True,
                "confirmed_selected_epoch_identity": True,
            },
        },
    )
    assert selected["next_action"] == ControlAction.ADJUDICATE_EXECUTION_COVERAGE.value
    after_matrix = _adjudicate(coordinator)
    matrix_binding = coordinator._m5_active_bindings(coordinator._control.state(TASK_ID))[
        ControlAction.ADJUDICATE_EXECUTION_COVERAGE
    ]
    matrix = coordinator._coverage_matrices.load(
        task_id=TASK_ID,
        coverage_matrix_id=str(matrix_binding.child_result_id),
    )
    assert matrix.matrix["coverage_epoch_id"] == second.coverage_epoch_id
    assert after_matrix["control_revision"] > after_capture["control_revision"]


def test_m5_f3_replan_decision_opens_source_bound_successor_scope(
    tmp_path: Path,
) -> None:
    coordinator, _, parent = _settled_coordinator(
        tmp_path,
        recommendation="REQUEST_REVISION",
    )
    _capture(coordinator)
    after_matrix = _adjudicate(coordinator)
    assert after_matrix["status"] == "REPLAN_REQUIRED"
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="requires one current executable Plan frontier",
    ):
        coordinator.advance(
            task_id=TASK_ID,
            expected_control_revision=after_matrix["control_revision"],
            action_type=ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
            researcher_decision={
                "action": "CONTINUE_EXISTING_EXECUTION",
                "researcher_id": "researcher-yue-md-phd",
                "decision_reason": "This route must fail once execution is settled.",
                "confirmation": {
                    "confirmed_exact_coverage_matrix": True,
                    "confirmed_no_coverage_override": True,
                    "confirmed_selected_route": True,
                },
            },
        )
    successor = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_matrix["control_revision"],
        action_type=ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
        researcher_decision={
            "action": "CREATE_SUCCESSOR_DELIVERY_SCOPE",
            "researcher_id": "researcher-yue-md-phd",
            "decision_reason": "The verified matrix has no admissible coverage progress.",
            "confirmation": {
                "confirmed_exact_coverage_matrix": True,
                "confirmed_no_coverage_override": True,
                "confirmed_selected_route": True,
            },
        },
    )
    assert successor["next_action"] == (
        ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING.value
    )
    after_authoring = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=successor["control_revision"],
        action_type=ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING,
    )
    packet_binding = coordinator._m5_active_bindings(coordinator._control.state(TASK_ID))[
        ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING
    ]
    packet, _ = coordinator._m5_focused_scope.load_authoring_context(
        task_id=TASK_ID,
        packet_id=str(packet_binding.child_result_id),
    )
    assert packet.packet["task_completion_route"] == "REPLAN"
    assert packet.packet["parent_delivery_scope_contract_id"] == (parent.delivery_scope_contract_id)
    assert packet.packet["source_replan_decision_id"]

    prepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_authoring["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    result = _proposal_result(prepared)
    result["delivery_items"][0]["description"] += (
        " Successor scope adds an explicit revised delivery requirement."
    )
    after_proposal = _adopt_proposal(coordinator, prepared, result)
    child_binding = coordinator._m5_active_bindings(coordinator._control.state(TASK_ID))[
        ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL
    ]
    child = coordinator._delivery_scope_contracts.load(
        task_id=TASK_ID,
        delivery_scope_contract_id=str(child_binding.child_result_id),
    )
    assert child.contract["delivery_scope_version"] == 2
    assert child.contract["parent_delivery_scope_contract_id"] == (
        parent.delivery_scope_contract_id
    )
    assert after_proposal["next_action"] == ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW.value


def test_m5_f3_cancel_routes_only_to_blocked_terminal_preparation(
    tmp_path: Path,
) -> None:
    coordinator, _, _ = _settled_coordinator(
        tmp_path,
        recommendation="REQUEST_REVISION",
    )
    _capture(coordinator)
    after_matrix = _adjudicate(coordinator)
    cancelled = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_matrix["control_revision"],
        action_type=ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
        researcher_decision={
            "action": "CANCEL_TASK",
            "researcher_id": "researcher-yue-md-phd",
            "decision_reason": "Stop this task without overriding the verified matrix.",
            "confirmation": {
                "confirmed_exact_coverage_matrix": True,
                "confirmed_no_coverage_override": True,
                "confirmed_selected_route": True,
            },
        },
    )
    assert cancelled["status"] == "TASK_CANCELLATION_TERMINAL_PREPARATION_REQUIRED"
    assert cancelled["next_action"] == (
        ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION.value
    )
    assert cancelled["permissions"]["control_prepare_blocked_research_task_terminal_decision"]
    assert not cancelled["permissions"]["control_capture_execution_coverage_epoch"]
