from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pca_research_agent.coordinator import ControlAction, ResearchTaskCoordinator
from pca_research_agent.coordinator.store import ResearchTaskControlTransaction
from pca_research_agent.planning.runtime import PlanExecutionStore
from tests.unit.test_research_task_coordinator_m5_f2 import TASK_ID, _coordinator
from tests.unit.test_research_task_coordinator_m5_f3 import (
    F3_NOW,
    _adjudicate,
    _approve_delivery_scope,
    _capture,
    _settled_coordinator,
)
from tests.unit.test_research_task_coordinator_m5_f4 import (
    _approve_report,
    _capture_report_inputs,
)


def _terminal_decision(action: str) -> dict[str, Any]:
    report = action in {"APPROVE_COMPLETE", "ACCEPT_PARTIAL_AND_CLOSE"}
    failed = action == "CONFIRM_FAILED"
    return {
        "researcher_id": "researcher-yue-md-phd",
        "action": action,
        "confirmed_exact_sources_and_contract": True,
        "confirmed_effect_for_this_contract_version": True,
        "confirmed_report_status_gaps_and_limits": report,
        "confirmed_retry_exhausted": failed,
        "confirmed_no_viable_alternative": failed,
        "confirmed_no_acceptable_partial_deliverable": failed,
        "decision_reason": f"Researcher selected the exact {action} action.",
    }


def _approve_partial_report(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    _capture(coordinator)
    _adjudicate(coordinator)
    _capture_report_inputs(coordinator)
    return _approve_report(coordinator)


def _cancel_replan(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    _capture(coordinator)
    after_matrix = _adjudicate(coordinator)
    return coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_matrix["control_revision"],
        action_type=ControlAction.DECIDE_REPLAN_OR_RESOLVE_EXECUTION,
        researcher_decision={
            "action": "CANCEL_TASK",
            "researcher_id": "researcher-yue-md-phd",
            "decision_reason": "Cancel without changing the verified coverage matrix.",
            "confirmation": {
                "confirmed_exact_coverage_matrix": True,
                "confirmed_no_coverage_override": True,
                "confirmed_selected_route": True,
            },
        },
    )


def test_m5_f5_approved_partial_report_reaches_honest_partial_terminal(
    tmp_path: Path,
) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    ready = _approve_partial_report(coordinator)

    prepared = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=ready["control_revision"],
        action_type=ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
    )
    assert prepared["status"] == "RESEARCH_TASK_TERMINAL_DECISION_REQUIRED"
    assert prepared["next_action"] == ControlAction.DECIDE_RESEARCH_TASK_TERMINAL.value
    assert prepared["permissions"]["control_decide_research_task_terminal"]
    assert "ACCEPT_PARTIAL_AND_CLOSE" in prepared["delegated_state"]["terminal_eligible_actions"]

    final = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
        researcher_decision=_terminal_decision("ACCEPT_PARTIAL_AND_CLOSE"),
    )
    assert final["status"] == "TERMINAL"
    assert final["next_action"] == "NONE"
    terminal = final["delegated_state"]["terminal"]
    assert terminal["task_status"] == "PARTIAL"
    manifest = coordinator._control.verify_child_artifact(
        task_id=TASK_ID,
        artifact=terminal["terminal_manifest_artifact"],
    )
    assert manifest["permissions"]["research_task_completed"] is False
    assert manifest["permissions"]["hypothesis_validated"] is False
    assert manifest["report_artifact"] is not None


def test_m5_f5_cancelled_replan_uses_source_bound_no_report_route(
    tmp_path: Path,
) -> None:
    coordinator, _, _ = _settled_coordinator(
        tmp_path,
        recommendation="REQUEST_REVISION",
    )
    cancelled = _cancel_replan(coordinator)

    prepared = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=cancelled["control_revision"],
        action_type=ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
    )
    state = coordinator._control.state(TASK_ID)
    preparation = coordinator._m5_terminal_preparation_binding(state)
    preparation_intent = coordinator._source_intent(state, preparation)
    packet = coordinator._control.verify_child_artifact(
        task_id=TASK_ID,
        artifact=preparation.child_artifact or {},
    )
    assert preparation_intent.task_completion_route == "BLOCKED_NO_REPORT"
    assert preparation_intent.task_completion_replan_decision_id
    assert packet["coverage_status"] == "REPLAN_REQUIRED"
    assert packet["report_source"] is None

    final = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
        researcher_decision=_terminal_decision("CANCEL_TASK"),
    )
    assert final["status"] == "TERMINAL"
    assert final["delegated_state"]["terminal"]["task_status"] == "CANCELLED"


def test_m5_f5_native_blocked_route_reaches_honest_failed_terminal(
    tmp_path: Path,
) -> None:
    coordinator, focused = _coordinator(tmp_path)
    _approve_delivery_scope(coordinator)
    plan = focused.result.plan
    runtime = PlanExecutionStore(tmp_path)
    for attempt_number in range(1, 4):
        attempt, _ = runtime.start_attempt(
            plan=plan,
            work_node_id=plan.nodes[0].work_node_id,
        )
        runtime.record_execution_failed(
            plan=plan,
            work_node_id=plan.nodes[0].work_node_id,
            attempt_id=attempt.attempt_id,
            error_code="SYNTHETIC_F5_BLOCK",
            error_message=f"Synthetic terminal failure {attempt_number}.",
        )
    coordinator._now = lambda: F3_NOW
    coordinator._control._now = coordinator._now
    _capture(coordinator)
    after_matrix = _adjudicate(coordinator)
    assert after_matrix["delegated_state"]["coverage_matrix"]["status"] == "BLOCKED"
    assert after_matrix["next_action"] == (
        ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION.value
    )

    prepared = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_matrix["control_revision"],
        action_type=ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
    )
    state = coordinator._control.state(TASK_ID)
    preparation = coordinator._m5_terminal_preparation_binding(state)
    preparation_intent = coordinator._source_intent(state, preparation)
    assert preparation_intent.task_completion_replan_decision_id is None
    assert "CONFIRM_FAILED" in prepared["delegated_state"]["terminal_eligible_actions"]

    final = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
        researcher_decision=_terminal_decision("CONFIRM_FAILED"),
    )
    assert final["status"] == "TERMINAL"
    assert final["delegated_state"]["terminal"]["task_status"] == "FAILED"


def test_m5_f5_recovers_both_child_persistence_seams_and_closes_continue_round(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, _, _ = _settled_coordinator(
        tmp_path,
        recommendation="REQUEST_REVISION",
    )
    cancelled = _cancel_replan(coordinator)
    original_append = ResearchTaskControlTransaction.append_action_binding
    crash_types = {
        "research_task_completion_packet",
        "research_task_terminal_nonterminal_decision",
    }
    crashed: set[str] = set()

    def _lose_response(
        transaction: ResearchTaskControlTransaction,
        **kwargs: Any,
    ) -> Any:
        child_type = str(kwargs.get("child_result_type"))
        if child_type in crash_types and child_type not in crashed:
            crashed.add(child_type)
            raise RuntimeError(f"simulated response loss after {child_type} persistence")
        return original_append(transaction, **kwargs)

    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        _lose_response,
    )
    with pytest.raises(RuntimeError, match="research_task_completion_packet"):
        coordinator.advance(
            task_id=TASK_ID,
            expected_control_revision=cancelled["control_revision"],
            action_type=ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
        )
    pending_prepare = coordinator.inspect(task_id=TASK_ID)
    prepared = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=pending_prepare["control_revision"],
        action_type=ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
    )
    decision = _terminal_decision("CONTINUE_OR_REPLAN")
    with pytest.raises(RuntimeError, match="research_task_terminal_nonterminal_decision"):
        coordinator.advance(
            task_id=TASK_ID,
            expected_control_revision=prepared["control_revision"],
            action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
            researcher_decision=decision,
        )
    pending_decision = coordinator.inspect(task_id=TASK_ID)
    closed = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=pending_decision["control_revision"],
        action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
        researcher_decision=decision,
    )
    assert crashed == crash_types
    assert closed["status"] == "E2Q_CONTINUE_OR_REPLAN_RECORDED"
    assert closed["next_action"] == "NONE"
    assert closed["delegated_state"]["terminal_created"] is False
    assert closed["delegated_state"]["source_round_closed"] is True
