from __future__ import annotations

import copy
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.coordinator.store import ResearchTaskControlTransaction
from pca_research_agent.task_completion.report_validation import research_task_report_id
from pca_research_agent.task_completion.report_workflow import ResearchTaskReportWorkflow
from tests.unit.test_research_task_coordinator_m5_f2 import (
    PROPOSER,
    REVIEWER,
    TASK_ID,
    _stage_receipt,
)
from tests.unit.test_research_task_coordinator_m5_f3 import (
    F3_NOW,
    _adjudicate,
    _capture,
    _settled_coordinator,
)
from tests.unit.test_research_task_report_validation import _report
from tests.unit.test_research_task_report_workflow import _decision, _review


def _capture_report_inputs(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    snapshot = coordinator.inspect(task_id=TASK_ID)
    return coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=snapshot["control_revision"],
        action_type=ControlAction.CAPTURE_REPORT_WRITING_INPUTS,
    )


def _report_proposal(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    binding = coordinator._m5_active_report_bindings(coordinator._control.state(TASK_ID))[
        ControlAction.CAPTURE_REPORT_WRITING_INPUTS
    ]
    packet = coordinator._report_inputs.verify_current(
        task_id=TASK_ID,
        report_writing_packet_id=str(binding.child_result_id),
    ).packet
    proposal = _report(packet)
    source_scope = next(
        item for item in packet["scope_source_catalog"] if item["allowed_source_artifact_ids"]
    )
    scope_id = str(source_scope["scope_item_id"])
    artifact_id = str(source_scope["allowed_source_artifact_ids"][0])
    section_order = list(packet["writing_policy"]["required_body_sections"])
    units = []
    for position, section in enumerate(section_order, start=1):
        is_next_step = section == "NEXT_RESEARCH_STEPS"
        units.append(
            {
                "narrative_unit_id": f"narrative_unit_{position:016x}",
                "section": section,
                "position": 1,
                "text": (
                    "Further research is required before this question can be resolved."
                    if is_next_step
                    else "Current admitted sources do not support a complete claim for this section."
                ),
                "unit_role": "NEXT_STEP" if is_next_step else "LIMITATION",
                "source_scope_item_ids": [scope_id],
                "source_scope_record_link_ids": [],
                "source_claim_record_ids": [],
                "source_content_unit_ids": [],
                "source_artifact_ids": [artifact_id],
                "allowed_claim_strength": ("FUTURE_RESEARCH_ONLY" if is_next_step else "NON_CLAIM"),
                "scope": {
                    "scope_item_ids": [scope_id],
                    "claim_record_scopes": [],
                },
                "numeric_token_trace": [],
                "citation_trace": [],
                "review_status": "PENDING_INDEPENDENT_REVIEW",
            }
        )
    proposal["body_status"] = packet["writing_mode"]
    proposal["section_order"] = section_order
    proposal["sections"] = [
        {
            "section_id": section,
            "position": position,
            "heading": section.replace("_", " ").title(),
            "narrative_unit_ids": [units[position - 1]["narrative_unit_id"]],
        }
        for position, section in enumerate(section_order, start=1)
    ]
    proposal["narrative_units"] = units
    proposal["coverage_gaps"] = list(packet["coverage_gaps"])
    proposal["required_coverage_gaps"] = list(packet["required_coverage_gaps"])
    proposal["writing_mode_reason_codes"] = list(packet["writing_mode_reason_codes"])
    proposal["e2m_source_status"] = packet["e2m_source_status"]
    proposal["permissions"]["complete_body_generated"] = packet["writing_mode"] == "COMPLETE_BODY"
    proposal["task_id"] = TASK_ID
    proposal["generated_at_utc"] = F3_NOW.isoformat()
    proposal["report_id"] = research_task_report_id(proposal)
    return proposal


def _approve_report(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    proposal_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=coordinator.inspect(task_id=TASK_ID)["control_revision"],
        action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    proposal = _report_proposal(coordinator)
    after_proposal = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=proposal_prepare["control_revision"],
        action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        action_key_sha256=proposal_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=proposal,
        stage_receipts=_stage_receipt(
            proposal_prepare,
            result=proposal,
            executor=PROPOSER,
            session_digit="c",
            independence="NOT_APPLICABLE",
        ),
    )
    review_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_proposal["control_revision"],
        action_type=ControlAction.FINALIZE_REPORT_REVIEW,
        executor_assertion=REVIEWER,
    )
    review = _review(
        review_prepare["context_packet"]["review_contract"],
        reviewer_id=model_executor_identity(**REVIEWER),
    )
    after_review = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=review_prepare["control_revision"],
        action_type=ControlAction.FINALIZE_REPORT_REVIEW,
        action_key_sha256=review_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=review,
        stage_receipts=_stage_receipt(
            review_prepare,
            result=review,
            executor=REVIEWER,
            session_digit="d",
            independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
        ),
    )
    return coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_review["control_revision"],
        action_type=ControlAction.DECIDE_REPORT_RESULT,
        researcher_decision=_decision(
            "APPROVE",
            researcher_id="researcher-yue-md-phd",
        ),
    )


def test_m5_f4_approved_report_is_source_bound_and_opens_only_f5_preparation(
    tmp_path: Path,
) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    _capture(coordinator)
    after_matrix = _adjudicate(coordinator)
    assert after_matrix["next_action"] == ControlAction.CAPTURE_REPORT_WRITING_INPUTS.value
    after_inputs = _capture_report_inputs(coordinator)
    assert after_inputs["next_action"] == ControlAction.SUBMIT_REPORT_PROPOSAL.value
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="requires prepare_research_task_model_action",
    ):
        coordinator.advance(
            task_id=TASK_ID,
            expected_control_revision=after_inputs["control_revision"],
            action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        )

    final = _approve_report(coordinator)

    assert final["status"] == "RESEARCH_TASK_TERMINAL_PREPARATION_REQUIRED"
    assert final["next_action"] == (ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION.value)
    assert final["permissions"]["control_prepare_research_task_terminal_decision"]
    assert not final["permissions"]["control_decide_research_task_terminal"]
    report = final["delegated_state"]["report"]
    manifest = coordinator._report_workflow_store.verify_current_manifest(
        task_id=TASK_ID,
        workflow_id=report["workflow_id"],
        result_id=report["result_id"],
    )
    assert manifest["permissions"]["can_enter_e2q"]
    assert not manifest["permissions"]["research_task_completed"]
    writing_packet = coordinator._report_inputs.verify_current(
        task_id=TASK_ID,
        report_writing_packet_id=manifest["source_report_writing_packet_id"],
    ).packet
    assert manifest["final_report"]["coverage_gaps"] == writing_packet["coverage_gaps"]
    assert (
        manifest["final_report"]["required_coverage_gaps"]
        == (writing_packet["required_coverage_gaps"])
    )
    assert manifest["final_report"]["required_coverage_gaps"]
    assert not manifest["final_report"]["permissions"]["complete_body_generated"]
    assert manifest["final_report"]["permissions"]["causal_conclusion_authorized"] is False


def test_m5_f4_recovers_report_input_capture_after_child_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    _capture(coordinator)
    _adjudicate(coordinator)
    original_append = ResearchTaskControlTransaction.append_action_binding
    crashed = {"value": False}

    def _lose_response(
        transaction: ResearchTaskControlTransaction,
        **kwargs: Any,
    ) -> Any:
        if kwargs.get("child_result_type") == "report_writing_packet" and not crashed["value"]:
            crashed["value"] = True
            raise RuntimeError("simulated response loss after E2p packet persistence")
        return original_append(transaction, **kwargs)

    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        _lose_response,
    )
    with pytest.raises(RuntimeError, match="simulated response loss"):
        _capture_report_inputs(coordinator)
    pending = coordinator.inspect(task_id=TASK_ID)
    assert pending["next_action"] == ControlAction.CAPTURE_REPORT_WRITING_INPUTS.value
    recovered = _capture_report_inputs(coordinator)
    assert recovered["next_action"] == ControlAction.SUBMIT_REPORT_PROPOSAL.value


def test_m5_f4_recovers_proposal_and_review_after_child_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    _capture(coordinator)
    _adjudicate(coordinator)
    _capture_report_inputs(coordinator)
    original_append = ResearchTaskControlTransaction.append_action_binding
    crash_types = {
        "research_task_report_proposal",
        "research_task_report_independent_review",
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

    proposal_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=coordinator.inspect(task_id=TASK_ID)["control_revision"],
        action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    proposal = _report_proposal(coordinator)
    proposal_receipts = _stage_receipt(
        proposal_prepare,
        result=proposal,
        executor=PROPOSER,
        session_digit="1",
        independence="NOT_APPLICABLE",
    )
    with pytest.raises(RuntimeError, match="research_task_report_proposal"):
        coordinator.adopt_research_task_model_action_result(
            task_id=TASK_ID,
            expected_control_revision=proposal_prepare["control_revision"],
            action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
            action_key_sha256=proposal_prepare["action_key_sha256"],
            child_result_id="",
            structured_result=proposal,
            stage_receipts=proposal_receipts,
        )
    pending_proposal = coordinator.inspect(task_id=TASK_ID)
    assert pending_proposal["status"] == "MODEL_ACTION_RESULT_REQUIRED"
    after_proposal = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=pending_proposal["control_revision"],
        action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        action_key_sha256=proposal_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=proposal,
        stage_receipts=proposal_receipts,
    )

    review_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_proposal["control_revision"],
        action_type=ControlAction.FINALIZE_REPORT_REVIEW,
        executor_assertion=REVIEWER,
    )
    review = _review(
        review_prepare["context_packet"]["review_contract"],
        reviewer_id=model_executor_identity(**REVIEWER),
    )
    review_receipts = _stage_receipt(
        review_prepare,
        result=review,
        executor=REVIEWER,
        session_digit="2",
        independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
    )
    with pytest.raises(RuntimeError, match="research_task_report_independent_review"):
        coordinator.adopt_research_task_model_action_result(
            task_id=TASK_ID,
            expected_control_revision=review_prepare["control_revision"],
            action_type=ControlAction.FINALIZE_REPORT_REVIEW,
            action_key_sha256=review_prepare["action_key_sha256"],
            child_result_id="",
            structured_result=review,
            stage_receipts=review_receipts,
        )
    pending_review = coordinator.inspect(task_id=TASK_ID)
    assert pending_review["status"] == "MODEL_ACTION_RESULT_REQUIRED"
    after_review = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=pending_review["control_revision"],
        action_type=ControlAction.FINALIZE_REPORT_REVIEW,
        action_key_sha256=review_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=review,
        stage_receipts=review_receipts,
    )
    final = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_review["control_revision"],
        action_type=ControlAction.DECIDE_REPORT_RESULT,
        researcher_decision=_decision(
            "APPROVE",
            researcher_id="researcher-yue-md-phd",
        ),
    )
    assert crashed == crash_types
    assert final["status"] == "RESEARCH_TASK_TERMINAL_PREPARATION_REQUIRED"


def test_m5_f4_rejected_report_opens_a_new_report_round(tmp_path: Path) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    _capture(coordinator)
    _adjudicate(coordinator)
    _capture_report_inputs(coordinator)

    proposal_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=coordinator.inspect(task_id=TASK_ID)["control_revision"],
        action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    proposal = _report_proposal(coordinator)
    after_proposal = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=proposal_prepare["control_revision"],
        action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        action_key_sha256=proposal_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=proposal,
        stage_receipts=_stage_receipt(
            proposal_prepare,
            result=proposal,
            executor=PROPOSER,
            session_digit="e",
            independence="NOT_APPLICABLE",
        ),
    )
    review_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_proposal["control_revision"],
        action_type=ControlAction.FINALIZE_REPORT_REVIEW,
        executor_assertion=REVIEWER,
    )
    review = _review(
        review_prepare["context_packet"]["review_contract"],
        reviewer_id=model_executor_identity(**REVIEWER),
    )
    after_review = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=review_prepare["control_revision"],
        action_type=ControlAction.FINALIZE_REPORT_REVIEW,
        action_key_sha256=review_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=review,
        stage_receipts=_stage_receipt(
            review_prepare,
            result=review,
            executor=REVIEWER,
            session_digit="f",
            independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
        ),
    )
    rejected = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_review["control_revision"],
        action_type=ControlAction.DECIDE_REPORT_RESULT,
        researcher_decision=_decision(
            "REJECT",
            researcher_id="researcher-yue-md-phd",
        ),
    )
    assert rejected["next_action"] == ControlAction.CAPTURE_REPORT_WRITING_INPUTS.value
    assert rejected["delegated_state"]["m5_f4_completed_actions"] == []


def test_m5_f4_report_model_context_is_immutable_copy(tmp_path: Path) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    _capture(coordinator)
    _adjudicate(coordinator)
    _capture_report_inputs(coordinator)
    prepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=coordinator.inspect(task_id=TASK_ID)["control_revision"],
        action_type=ControlAction.SUBMIT_REPORT_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    context = copy.deepcopy(prepared["context_packet"])
    assert context["no_network"] is True
    assert context["live_model_access_authorized"] is False
    assert context["writing_packet"]["task_id"] == TASK_ID


def test_m5_f4_multiple_approved_reports_require_exact_researcher_selection(
    tmp_path: Path,
) -> None:
    coordinator, _, _ = _settled_coordinator(tmp_path)
    _capture(coordinator)
    _adjudicate(coordinator)
    _capture_report_inputs(coordinator)
    packet_binding = coordinator._m5_active_report_bindings(coordinator._control.state(TASK_ID))[
        ControlAction.CAPTURE_REPORT_WRITING_INPUTS
    ]
    packet_id = str(packet_binding.child_result_id)

    approved: list[dict[str, Any]] = []
    for index, suffix in enumerate(("first", "second"), start=1):
        workflow = ResearchTaskReportWorkflow(
            tmp_path,
            capability_registry=coordinator._capability_registry,
            workflow_registry=coordinator._workflow_registry,
            now=lambda index=index: F3_NOW + timedelta(minutes=1 + index),
        )
        proposal = _report_proposal(coordinator)
        submitted = workflow.submit_proposal(
            task_id=TASK_ID,
            report_writing_packet_id=packet_id,
            proposer_id=f"writer-{suffix}",
            report=proposal,
        )
        workflow.finalize_review(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            scientific_review=_review(
                submitted["review_contract"],
                reviewer_id=f"reviewer-{suffix}",
            ),
        )
        result = workflow.confirm_researcher_decision(
            task_id=TASK_ID,
            workflow_id=submitted["workflow_id"],
            researcher_decision=_decision(
                "APPROVE",
                researcher_id=f"researcher-{suffix}",
            ),
        )
        approved.append(dict(result["research_task_report_manifest"]))

    ambiguous = coordinator.inspect(task_id=TASK_ID)
    assert ambiguous["next_action"] == ControlAction.SELECT_APPROVED_REPORT.value
    selected_manifest = approved[1]
    selected = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=ambiguous["control_revision"],
        action_type=ControlAction.SELECT_APPROVED_REPORT,
        researcher_decision={
            "selected_report_workflow_id": selected_manifest["workflow_id"],
            "selected_report_result_id": selected_manifest["result_id"],
            "researcher_id": "researcher-yue-md-phd",
            "selection_reason": "Select the exact second current approved report.",
            "confirmation": {
                "confirmed_exact_candidate_inventory": True,
                "confirmed_selected_report_identity": True,
            },
        },
    )
    assert selected["status"] == "RESEARCH_TASK_TERMINAL_PREPARATION_REQUIRED"
    assert (
        selected["delegated_state"]["selected_report_workflow_id"]
        == (selected_manifest["workflow_id"])
    )
    selection = coordinator._m5_decisions.load_approved_report_selection(
        task_id=TASK_ID,
        selection_id=selected["delegated_state"]["approved_report_selection_id"],
    )
    assert len(selection.selection["candidate_reports"]) == 2
