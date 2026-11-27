"""Synthetic source-bound lane-to-final-review integration; no live science."""

import json

import pytest

import tests.unit.test_claim_direction_screening as direction_fixture
import tests.unit.test_scientific_literature_flow as science_fixture
import tests.unit.test_task_literature_executor as executor_fixture
from pca_research_agent.coordinator.task_report_execution import (
    execute_confirmed_research,
    execute_to_researcher_review,
)
from pca_research_agent.task_completion.terminal import (
    ResearchTaskTerminalDecisionStore,
    ResearchTaskTerminalDecisionWorkflow,
)
from tests.unit.test_abstract_report_provider_review import Reviewer
from tests.unit.test_citation_verification import _esearch, _FakeResponse
from tests.unit.test_task_query_planning import Planner


@pytest.mark.parametrize("all_bad", [False, True])
def test_native_execution_reaches_final_review_without_intermediate_human_decisions(tmp_path, monkeypatch, all_bad):
    span = direction_fixture.SUPPORT_SPAN + " In n = 494 tumors, P < 0.001."
    for module in (direction_fixture, science_fixture, executor_fixture):
        monkeypatch.setattr(module, "SUPPORT_SPAN", span)
    caller, network, plan, queries, sdk, transport = executor_fixture.prepared(tmp_path, all_bad=all_bad)
    reviewer = Reviewer("APPROVE")

    class Client:
        max_retries = 0

        def __init__(self):
            self.responses = self

        def create(self, **body):
            if body["text"]["format"]["name"] == "abstract_report_review_candidate":
                return reviewer.create(**body)
            return sdk.create(**body)

    caller.client = Client()
    args = {"caller": caller, "network": network, "plan_id": plan.plan_id, "queries": queries}
    result = execute_to_researcher_review(**args)
    assert result["status"] == "RESEARCHER_FINAL_DECISION_REQUIRED"
    assert not result["report_authorized"] and not result["research_task_completed"]
    final = result["final_review"]
    assert result["report_markdown"] == final["packet"]["source"]["rendered_markdown"]
    assert result["report_markdown"].strip()
    assert ("ACCEPT_PARTIAL_AND_CLOSE" in final["eligible_actions"]) is not all_bad
    assert "APPROVE_COMPLETE" not in final["eligible_actions"]
    assert execute_to_researcher_review(**args) == result
    assert len(transport.calls) == 3 and len(sdk.calls) == (0 if all_bad else 6)
    assert len(reviewer.calls) == (0 if all_bad else 1)
    assert ResearchTaskTerminalDecisionStore(caller.root).load_current(task_id=caller.task_id) is None
    with caller.control.read_state(caller.task_id) as state:
        assert all("DECIDE" not in (event.action_type.value if event.action_type else "") for event in state.events)


@pytest.mark.parametrize("all_bad", [False, True])
def test_confirmed_task_autonomously_plans_queries_and_reaches_report_review(tmp_path, monkeypatch, all_bad):
    span = direction_fixture.SUPPORT_SPAN + " In n = 494 tumors, P < 0.001."
    for module in (direction_fixture, science_fixture, executor_fixture):
        monkeypatch.setattr(module, "SUPPORT_SPAN", span)
    caller, network, _, _, sdk, transport = executor_fixture.prepared(tmp_path, all_bad=all_bad)
    raw = _esearch("111")
    raw["esearchresult"]["querytranslation"] = '"SPOP"[Title/Abstract] AND "prostate cancer"[Title/Abstract]'
    transport._responses[0] = _FakeResponse(200, content=json.dumps(raw).encode())
    planner, reviewer = Planner(), Reviewer("APPROVE")

    class Client:
        max_retries = 0

        def __init__(self):
            self.responses = self

        def create(self, **body):
            name = body["text"]["format"]["name"]
            if name == "pubmed_query_plan_candidate":
                return planner.create(**body)
            if name == "abstract_report_review_candidate":
                return reviewer.create(**body)
            return sdk.create(**body)

    caller.client = Client()
    result = execute_confirmed_research(caller=caller, network=network)
    assert result["status"] == "RESEARCHER_FINAL_DECISION_REQUIRED"
    assert not result["research_task_completed"] and result["report_markdown"].strip()
    assert execute_confirmed_research(caller=caller, network=network) == result
    assert len(planner.calls) == 1 and len(reviewer.calls) == (0 if all_bad else 1)
    assert len(sdk.calls) == (0 if all_bad else 6) and len(transport.calls) == 3
    assert ResearchTaskTerminalDecisionStore(caller.root).load_current(task_id=caller.task_id) is None
    if all_bad:
        final = result["final_review"]
        ResearchTaskTerminalDecisionWorkflow(caller.root).decide_abstract(
            task_id=caller.task_id, workflow_id=final["packet"]["workflow_id"],
            researcher_input={"researcher_id": "synthetic", "action": "CANCEL_TASK", "confirmed_limits": True,
                              "source_packet_sha256": final["packet_artifact"]["sha256"],
                              "decision_reason": "Synthetic explicit cancellation, not a real user decision"},
        )
        closed = execute_confirmed_research(caller=caller, network=network)
        assert closed["status"] == "TASK_ALREADY_CLOSED" and not closed["live_execution_started"]
        assert len(planner.calls) == 1 and not reviewer.calls and not sdk.calls and len(transport.calls) == 3
