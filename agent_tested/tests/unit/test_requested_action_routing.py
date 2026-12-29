"""Synthetic action outputs prove wiring and rejection, not model accuracy."""
import json
from pathlib import Path

import pytest

from pca_research_agent.dispatcher.classifier import StructuredSemanticClassifier
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.requested_action import action_request
from pca_research_agent.dispatcher.service import Dispatcher

CASES = json.loads((Path(__file__).parents[2] /
    "eval/dev/cases/requested_action_pairs.json").read_text())["cases"]


class SyntheticClient:
    def __init__(self, action, change=None):
        self.action, self.change, self.calls = action, change, []

    def classify_dispatch(self, request):
        self.calls.append(request)
        output = {key: request[key] for key in ("contract_version", "input_sha256")}
        output.update(requested_action=self.action, evidence_spans=[request["raw_text"]],
                      confidence=0.9, rationale=["Synthetic action label; not a live model result"])
        if self.change:
            output.update(self.change)
        return output


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_paired_action_routes_through_existing_dispatcher(case):
    client = SyntheticClient(case["action"])
    dispatcher = Dispatcher(StructuredSemanticClassifier(client, action_aware=True))
    decision = dispatcher.dispatch(DispatchRequest(raw_text=case["question"]))
    expected = {"LITERATURE": "EXPERT_EVIDENCE_QA", "ANALYSIS": "ANALYSIS_PLANNING",
                "MIXED": "END_TO_END_RESEARCH", "UNRESOLVED": "MODEL_CLASSIFICATION_REQUIRED"}
    assert decision.route.value == expected[case["action"]]
    assert len(client.calls) == 1
    assert client.calls[0]["raw_text"] == case["question"]
    assert "Mentioning a method or dataset alone is insufficient" in client.calls[0]["system_rules"]


@pytest.mark.parametrize("change", [
    {"input_sha256": "0" * 64}, {"contract_version": "other"},
    {"evidence_spans": ["invented excerpt"]}, {"evidence_spans": []},
    {"requested_action": ["LITERATURE"]}, {"requested_action": "AUTO_RUN"},
    {"request_kind": "ANALYSIS_TASK"},
])
def test_invalid_bound_action_does_not_fall_back_to_keyword_route(change):
    client = SyntheticClient("LITERATURE", change)
    decision = Dispatcher(StructuredSemanticClassifier(client, action_aware=True)).dispatch(
        DispatchRequest(raw_text=CASES[2]["question"]))
    assert decision.status.value == "NEEDS_MODEL_CLASSIFICATION"
    assert "INVALID_SEMANTIC_MODEL_OUTPUT" in decision.reasons
    assert len(client.calls) == 1


def test_patient_gate_runs_before_action_model():
    client = SyntheticClient("LITERATURE")
    decision = Dispatcher(StructuredSemanticClassifier(client, action_aware=True)).dispatch(
        DispatchRequest(raw_text="我是前列腺癌患者，我该用什么药？"))
    assert decision.status.value == "OUT_OF_SCOPE"
    assert not client.calls


def test_action_binding_changes_with_original_text():
    assert action_request("TP53 文献")['input_sha256'] != action_request("TP53 分析")['input_sha256']
