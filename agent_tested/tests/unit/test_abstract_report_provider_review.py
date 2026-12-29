"""Synthetic provider review, native accounting, recovery and no-release gates."""

import json
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.abstract_report_review import (
    ARTIFACT,
    load_review,
    review_abstract_report,
)
from pca_research_agent.reporting.abstract_claim_admission import admit_abstract_direction_claims
from pca_research_agent.task_completion.report_workflow import ResearchTaskReportWorkflow
from tests.unit.test_abstract_claim_admission import setup
from tests.unit.test_provider_budget_bridge import Response, Usage


class Reviewer:
    max_retries = 0

    def __init__(self, action):
        self.responses = self
        self.calls = []
        self.action = action

    def create(self, **body):
        self.calls.append(body)
        request = json.loads(body["input"][0]["content"][0]["text"])
        context = request["task_context"]
        assert body["text"]["format"]["name"] == "abstract_report_review_candidate"
        output = {"schema_version": "1.0.0", "workflow_id": context["workflow_id"],
                  "source_packet_sha256": context["source_packet_sha256"], "action": self.action,
                  "dimension_reviews": [{"dimension": name, "judgement": "PASS", "rationale": "Fixture only"}
                                        for name in request["output_contract"]["required_dimensions"]],
                  "review_reason": "Synthetic review; not researcher approval"}
        if self.action != "APPROVE":
            output["dimension_reviews"][0]["judgement"] = "CONCERN" if self.action == "REVISE" else "BLOCK"
        response = Response()
        response.id = "report_review_response_1"
        response.output_text = json.dumps(output)
        response.usage = Usage(response)
        return response


@pytest.mark.parametrize("action", ["APPROVE", "REVISE", "BLOCK"])
def test_report_review_is_source_bound_recoverable_and_not_researcher_approval(tmp_path, monkeypatch, action):
    caller, plan, sdk, network = setup(tmp_path, monkeypatch, quantified=True)
    admit_abstract_direction_claims(runs_root=caller.root, task_id=caller.task_id, plan_id=plan.plan_id)
    reviewer = Reviewer(action)
    caller.client = reviewer
    owner = ResearchTaskReportWorkflow(caller.root)
    if action == "APPROVE":
        settle = caller.control.settle_call
        monkeypatch.setattr(caller.control, "settle_call", lambda *a: (_ for _ in ()).throw(RuntimeError("fixture crash")))
        with pytest.raises(RuntimeError, match="fixture crash"):
            review_abstract_report(caller, plan_id=plan.plan_id)
        monkeypatch.setattr(caller.control, "settle_call", settle)
    result = review_abstract_report(caller, plan_id=plan.plan_id)
    assert result["status"] == ("AWAITING_RESEARCHER_REPORT_REVIEW" if action == "APPROVE" else "REPORT_REVIEW_" + action)
    assert not result["report_authorized"] and not result["research_task_completed"]
    assert result["review"]["independent_review"] is True
    assert review_abstract_report(caller, plan_id=plan.plan_id) == result
    assert len(reviewer.calls) == 1 and len(sdk.calls) == 8 and len(network.calls) == 3
    args = {"task_id": caller.task_id, "workflow_id": result["workflow_id"]}
    assert load_review(owner, **args) == result
    forged = deepcopy(result["review"])
    forged["review_reason"] = "A replacement review"
    with pytest.raises(ValueError, match="provider output"):
        owner.store.write_stage(**args, artifact_type=ARTIFACT, payload=forged)
    assert all("RESEARCHER" not in event.stage.value for event in owner._events.events(**args))
