"""Synthetic final decisions; no actual researcher or scientific claim approval."""

from copy import deepcopy

import pytest

import pca_research_agent.task_completion.abstract_terminal as native_terminal
from pca_research_agent.coordinator.abstract_report_review import review_abstract_report
from pca_research_agent.reporting.abstract_claim_admission import admit_abstract_direction_claims
from pca_research_agent.task_completion.report_workflow import ResearchTaskReportWorkflow
from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionWorkflow
from tests.unit.test_abstract_claim_admission import setup
from tests.unit.test_abstract_report_provider_review import Reviewer


@pytest.mark.parametrize("quantified", [True, False])
def test_native_final_decision_uses_existing_pointer_and_never_completes_science(tmp_path, monkeypatch, quantified):
    caller, plan, sdk, network = setup(tmp_path, monkeypatch, quantified=quantified)
    admit_abstract_direction_claims(runs_root=caller.root, task_id=caller.task_id, plan_id=plan.plan_id)
    reviewer = Reviewer("APPROVE")
    caller.client = reviewer
    report = review_abstract_report(caller, plan_id=plan.plan_id)
    wid = report["workflow_id"] if quantified else report["packet"]["workflow_id"]
    owner = ResearchTaskTerminalDecisionWorkflow(caller.root)
    ready = owner.prepare_abstract(task_id=caller.task_id, report_workflow_id=wid)
    packet = ready["packet"]
    assert "APPROVE_COMPLETE" not in ready["eligible_actions"]
    assert ("ACCEPT_PARTIAL_AND_CLOSE" in ready["eligible_actions"]) is quantified
    assert owner.prepare_abstract(task_id=caller.task_id, report_workflow_id=wid) == ready
    assert owner.store.load_current(task_id=caller.task_id) is None
    decision = {"researcher_id": "synthetic-researcher", "action": "ACCEPT_PARTIAL_AND_CLOSE" if quantified else "CANCEL_TASK",
                "source_packet_sha256": ready["packet_artifact"]["sha256"], "confirmed_limits": True,
                "decision_reason": "Synthetic explicit decision acknowledging every displayed limit"}
    for field, value in (("source_packet_sha256", "0" * 64), ("confirmed_limits", False), ("action", "APPROVE_COMPLETE")):
        forged = {**decision, field: value}
        with pytest.raises((ValueError, RuntimeError)):
            owner.decide_abstract(task_id=caller.task_id, workflow_id=packet["workflow_id"], researcher_input=forged)
    if not quantified:
        actual_update = native_terminal.update_current
        def interrupt_pointer(*args, **kwargs):
            raise RuntimeError("Synthetic crash after terminal event before pointer")
        monkeypatch.setattr(native_terminal, "update_current", interrupt_pointer)
        with pytest.raises(RuntimeError, match="Synthetic crash"):
            owner.decide_abstract(task_id=caller.task_id, workflow_id=packet["workflow_id"], researcher_input=decision)
        with pytest.raises((ValueError, RuntimeError)):
            caller.control.assert_scientific_can_continue(caller.task_id)
        monkeypatch.setattr(native_terminal, "update_current", actual_update)
    result = owner.decide_abstract(task_id=caller.task_id, workflow_id=packet["workflow_id"], researcher_input=decision)
    assert result["status"] == ("PARTIAL" if quantified else "CANCELLED")
    assert result["terminal_created"] and not result["research_task_completed"]
    assert owner.store.load_current(task_id=caller.task_id) == result["current"]
    assert owner.decide_abstract(task_id=caller.task_id, workflow_id=packet["workflow_id"], researcher_input=decision) == result
    with pytest.raises(ValueError, match="closed"):
        caller.control.assert_scientific_can_continue(caller.task_id)
    assert len(reviewer.calls) == (1 if quantified else 0)
    assert len(sdk.calls) == 8 and len(network.calls) == 3
    forged = deepcopy(result["manifest"])
    forged["permissions"]["research_task_completed"] = True
    with pytest.raises((ValueError, RuntimeError)):
        owner.store.verify_manifest(forged)
    view = ResearchTaskReportWorkflow(caller.root).load_abstract_review(task_id=caller.task_id, workflow_id=wid)
    assert not view["research_task_completed"]
