"""Synthetic query planning and source/Boolean guards; no PubMed request."""

import json
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.task_query_planning import (
    build_query_request,
    plan_literature_queries,
    validate_query_candidate,
)
from pca_research_agent.providers.scientific_contracts import SCIENTIFIC_CONTRACTS
from tests.unit.test_provider_budget_bridge import Response, Usage
from tests.unit.test_task_literature_executor import prepared


def candidate(request):
    context = request["task_context"]
    return {"schema_version": "1.0.0", "workflow_id": context["workflow_id"],
            "source_plan_sha256": context["source_plan_sha256"],
            "queries": [{"question_node_id": qid,
                         "query": 'SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
                         "rationale": "Synthetic broad gene/disease search, not exhaustive retrieval"}
                        for qid in request["output_contract"]["question_node_ids"]]}


class Planner:
    max_retries = 0

    def __init__(self):
        self.responses = self
        self.calls = []

    def create(self, **body):
        self.calls.append(body)
        assert body["text"]["format"]["name"] == "pubmed_query_plan_candidate"
        request = json.loads(body["input"][0]["content"][0]["text"])
        result = Response()
        result.id = "synthetic_query_plan_response"
        result.output_text = json.dumps(candidate(request))
        result.usage = Usage(result)
        return result


def test_source_bound_query_planning_replays_without_network_or_extra_model_call(tmp_path, monkeypatch):
    caller, _, plan, _, _, network = prepared(tmp_path)
    planner = Planner()
    caller.client = planner
    settle = caller.control.settle_call
    monkeypatch.setattr(caller.control, "settle_call", lambda *args: (_ for _ in ()).throw(RuntimeError("landed fixture receipt")))
    with pytest.raises(RuntimeError, match="landed"):
        plan_literature_queries(caller, plan_id=plan.plan_id)
    monkeypatch.setattr(caller.control, "settle_call", settle)
    result = plan_literature_queries(caller, plan_id=plan.plan_id)
    assert result["queries"] and not result["scientific_completeness_assessed"]
    assert plan_literature_queries(caller, plan_id=plan.plan_id) == result
    assert len(planner.calls) == 1 and not network.calls
    assert caller.control.budget(caller.task_id).pending is None
    request = build_query_request(runs_root=caller.root, task_id=caller.task_id, plan_id=plan.plan_id)
    forged = deepcopy(request)
    forged["external_data"]["verified_gene"] = "AR"
    with pytest.raises(ValueError, match="differs"):
        caller.authorize_request(caller.control.confirmed_boundary(caller.task_id), "pubmed_query_plan", forged)


@pytest.mark.parametrize("query", [
    'AR[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
    'SPOP[Title/Abstract] OR "prostate cancer"[Title/Abstract]',
    'SPOP[Title/Abstract] AND ("prostate cancer"[Title/Abstract] OR breast[Title/Abstract])',
    'SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract] NOT mice[Title/Abstract]',
    'SPOP unfielded',
])
def test_unsafe_boolean_or_changed_subject_queries_are_rejected(query):
    request = {"task_context": {"workflow_id": "task_query_plan_" + "a" * 16,
                                "source_plan_sha256": "b" * 64},
               "external_data": {"verified_gene": "SPOP", "disease_terms": ["prostate cancer"],
                                 "retrieval_limits": {"retmax": 20}},
               "output_contract": {"question_node_ids": ["q1"]}}
    value = candidate(request)
    value["queries"][0]["query"] = query
    with pytest.raises((ValueError, RuntimeError)):
        validate_query_candidate(value, request)


def test_positive_boolean_branches_and_fixed_limits():
    request = {"task_context": {"workflow_id": "task_query_plan_" + "a" * 16,
                                "source_plan_sha256": "b" * 64},
               "external_data": {"verified_gene": "SPOP", "disease_terms": ["prostate cancer", "prostatic neoplasms"],
                                 "retrieval_limits": {"retmax": 7}},
               "output_contract": {"question_node_ids": ["q1"]}}
    value = candidate(request)
    value["queries"][0]["query"] = 'SPOP[Title/Abstract] AND ("prostate cancer"[Title/Abstract] OR "prostatic neoplasms"[MeSH Terms])'
    assert validate_query_candidate(value, request)["q1"]["retmax"] == 7
    value["queries"].append(deepcopy(value["queries"][0]))
    with pytest.raises(ValueError, match="exactly once"):
        validate_query_candidate(value, request)


def test_old_confirmed_envelope_does_not_gain_query_permission(tmp_path, monkeypatch):
    contract = SCIENTIFIC_CONTRACTS["pubmed_query_plan"]
    monkeypatch.delitem(SCIENTIFIC_CONTRACTS, "pubmed_query_plan")
    caller, _, plan, _, _, network = prepared(tmp_path)
    monkeypatch.setitem(SCIENTIFIC_CONTRACTS, "pubmed_query_plan", contract)
    planner = Planner()
    caller.client = planner
    with pytest.raises(ValueError, match="outside the confirmed model envelope"):
        plan_literature_queries(caller, plan_id=plan.plan_id)
    assert not planner.calls and not network.calls
