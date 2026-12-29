"""Synthetic, offline control-chain continuation of the natural-input fixture."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pca_research_agent.coordinator import ControlAction, ResearchTaskCoordinator
from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.coordinator.service import ResearchTaskCoordinatorActionError
from pca_research_agent.coordinator.store import ResearchTaskControlTransaction
from pca_research_agent.planning.focus import research_question_graph_from_payload
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_delivery_scope_contract import _proposal
from tests.unit.test_research_task_coordinator_m5_f2 import PROPOSER, REVIEWER, _stage_receipt
from tests.unit.test_research_task_coordinator_m5_f5 import _terminal_decision


def check_evidence_scope_control(root, graph_payload):
    coordinator = ResearchTaskCoordinator(root)
    task = "host-evidence"
    state = coordinator.inspect(task_id=task)
    action = ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL
    assert state["next_action"] == action.value
    prepared = coordinator.prepare_research_task_model_action(
        task_id=task, expected_control_revision=state["control_revision"],
        action_type=action, executor_assertion=PROPOSER,
    )
    assert prepared == coordinator.prepare_research_task_model_action(
        task_id=task, expected_control_revision=state["control_revision"],
        action_type=action, executor_assertion=PROPOSER,
    )
    packet = prepared["context_packet"]
    assert packet["source_type"] == "EVIDENCE_ENTRY"
    assert packet["execution_authorized"] is False
    graph = research_question_graph_from_payload(graph_payload)
    proposal = _proposal(graph, SimpleNamespace(plan_id=packet["context"]["root_plan"]["plan_id"]))
    base_scope, base_delivery = proposal["scope_items"][0], proposal["delivery_items"][0]
    proposal["scope_items"], proposal["delivery_items"] = [], []
    for index, node in enumerate(graph.nodes):
        key = f"required_result_{index}"
        scope, delivery = deepcopy(base_scope), deepcopy(base_delivery)
        scope.update(question_node_id=node.node_id, required_delivery_keys=[key])
        scope["expected_record_bindings"][0]["question_node_id"] = node.node_id
        delivery.update(delivery_key=key, source_question_node_ids=[node.node_id])
        proposal["scope_items"].append(scope)
        proposal["delivery_items"].append(delivery)
    proposal["proposed_by"] = model_executor_identity(**PROPOSER)
    def adopt(result):
        return coordinator.adopt_research_task_model_action_result(
            task_id=task, expected_control_revision=prepared["control_revision"],
            action_type=action, action_key_sha256=prepared["action_key_sha256"],
            child_result_id="", structured_result=result,
            stage_receipts=_stage_receipt(prepared, result=result, executor=PROPOSER,
                                          session_digit="a", independence="NOT_APPLICABLE"),
        )

    for damage in ("proposer", "scope"):
        invalid = deepcopy(proposal)
        if damage == "proposer":
            invalid["proposed_by"] = "wrong-executor"
        else:
            invalid["scope_items"][0]["priority"] = "OPTIONAL"
        with pytest.raises((ResearchTaskCoordinatorActionError, ValueError)):
            adopt(invalid)
        assert coordinator._control.state(task).control_revision == prepared["control_revision"]

    artifact = prepared["model_action_request"]["task_completion_context_artifact"]
    path = root / artifact["relative_path"]
    content = path.read_bytes()
    try:
        path.write_bytes(content + b" ")
        with pytest.raises((ResearchTaskCoordinatorActionError, ValueError)):
            adopt(proposal)
        assert coordinator._control.state(task).control_revision == prepared["control_revision"]
    finally:
        path.write_bytes(content)
    append = ResearchTaskControlTransaction.append_action_binding

    def crash_before_binding(transaction, **kwargs):
        if kwargs.get("child_result_type") == "delivery_scope_contract":
            raise RuntimeError("synthetic crash after native contract persistence")
        return append(transaction, **kwargs)

    with (
        patch.object(ResearchTaskControlTransaction, "append_action_binding", crash_before_binding),
        pytest.raises(RuntimeError, match="synthetic crash"),
    ):
        adopt(proposal)
    coordinator = ResearchTaskCoordinator(root)
    state = adopt(proposal)
    assert adopt(proposal) == state
    assert state["next_action"] == "PREPARE_DELIVERY_SCOPE_REVIEW", state
    state = coordinator.advance(task_id=task, expected_control_revision=state["control_revision"],
                                action_type=ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW)
    prepared = coordinator.prepare_research_task_model_action(
        task_id=task, expected_control_revision=state["control_revision"],
        action_type=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW, executor_assertion=REVIEWER,
    )
    review = _review("APPROVE", reviewer_id=model_executor_identity(**REVIEWER))
    state = coordinator.adopt_research_task_model_action_result(
        task_id=task, expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        action_key_sha256=prepared["action_key_sha256"], child_result_id="",
        structured_result=review,
        stage_receipts=_stage_receipt(prepared, result=review, executor=REVIEWER,
                                      session_digit="b", independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED"),
    )
    state = coordinator.advance(
        task_id=task, expected_control_revision=state["control_revision"],
        action_type=ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
        researcher_decision=_decision("APPROVE", researcher_id="synthetic-researcher"),
    )
    assert state["next_action"] == "CAPTURE_EXECUTION_COVERAGE_EPOCH", state
    for action in (ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
                   ControlAction.ADJUDICATE_EXECUTION_COVERAGE):
        assert state["next_action"] == action.value, state
        state = coordinator.advance(task_id=task, expected_control_revision=state["control_revision"],
                                    action_type=action)
    assert state["next_action"] == "PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION", state
    state = coordinator.advance(
        task_id=task, expected_control_revision=state["control_revision"],
        action_type=ControlAction.PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION,
    )
    assert state["next_action"] == "DECIDE_RESEARCH_TASK_TERMINAL", state
    assert "APPROVE_COMPLETE" not in state["delegated_state"]["terminal_eligible_actions"]
    assert "CONFIRM_FAILED" not in state["delegated_state"]["terminal_eligible_actions"]
    for invalid_action in ("CONFIRM_FAILED", "APPROVE_COMPLETE"):
        with pytest.raises(ResearchTaskCoordinatorActionError, match="Pre-execution Evidence"):
            coordinator.advance(
                task_id=task, expected_control_revision=state["control_revision"],
                action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
                researcher_decision=_terminal_decision(invalid_action),
            )
        assert coordinator.inspect(task_id=task)["control_revision"] == state["control_revision"]
    final = coordinator.advance(
        task_id=task, expected_control_revision=state["control_revision"],
        action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
        researcher_decision=_terminal_decision("CANCEL_TASK"),
    )
    assert final["next_action"] == "NONE", final
    assert final["status"] == "TERMINAL", final
    terminal = final["delegated_state"]["terminal"]
    assert terminal["task_status"] == "CANCELLED"
    manifest = coordinator._control.verify_child_artifact(
        task_id=task, artifact=terminal["terminal_manifest_artifact"],
    )
    assert manifest["report_artifact"] is None
    assert manifest["permissions"]["research_task_completed"] is False
    assert coordinator.inspect(task_id=task) == final
    assert not any(final["permissions"].values())
