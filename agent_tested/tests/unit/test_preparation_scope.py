"""Source-bound preparation guards over synthetic native receipts."""
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.preparation_scope import (
    SourceBoundPreparationScope,
    preparation_scope,
)
from pca_research_agent.coordinator.subscription_preparation import RecordedPreparationClient
from pca_research_agent.decomposition.strict_preparation import prepare_strict_research
from tests.unit.test_strict_preparation import TEXT
from tests.unit.test_subscription_preparation import prepared
from tests.unit.test_subscription_preparation import symbols as reference_fixture

symbols = reference_fixture


def setup(tmp_path, symbols, *, changed_envelope=False):
    scope = preparation_scope(TEXT, symbols=symbols)
    caller, transport = prepared(tmp_path, scope=None if changed_envelope else scope)
    caller.authorize_request = SourceBoundPreparationScope(
        runs_root=caller.root, task_id=caller.task_id, scope=scope, symbols=symbols)
    return caller, transport, scope


def test_source_bound_native_preparation_and_reuse(tmp_path, symbols):
    caller, transport, _ = setup(tmp_path, symbols)
    client = RecordedPreparationClient(caller)
    first = prepare_strict_research(TEXT, intent_client=client, graph_client=client, symbols=symbols)
    second = prepare_strict_research(TEXT, intent_client=client, graph_client=client, symbols=symbols)
    assert first == second and len(transport.calls) == 2
    assert first["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"


def test_arbitrary_intent_request_never_reaches_transport(tmp_path, symbols):
    caller, transport, _ = setup(tmp_path, symbols)
    with pytest.raises(ValueError, match="source reconstruction"):
        caller.execute("research_intent_extraction", {"raw_text": TEXT})
    assert not transport.calls


def test_wrong_envelope_pin_never_reaches_transport(tmp_path, symbols):
    caller, transport, _ = setup(tmp_path, symbols, changed_envelope=True)
    client = RecordedPreparationClient(caller)
    with pytest.raises(ValueError, match="pinned native envelope"):
        prepare_strict_research(TEXT, intent_client=client, graph_client=client, symbols=symbols)
    assert not transport.calls


def test_composition_requires_settled_intent(tmp_path, symbols):
    caller, transport, _ = setup(tmp_path, symbols)
    with pytest.raises(ValueError, match="first settled intent"):
        caller.execute("question_graph_composition", {})
    assert not transport.calls


def test_scope_mutation_cannot_change_authorized_question(tmp_path, symbols):
    caller, transport, scope = setup(tmp_path, symbols)
    scope["raw_text"] = "Changed question"
    client = RecordedPreparationClient(caller)
    result = prepare_strict_research(TEXT, intent_client=client, graph_client=client, symbols=symbols)
    assert len(transport.calls) == 2 and result["research_intent"]["raw_text"] == TEXT


def test_mutated_composition_request_is_denied(tmp_path, symbols):
    caller, transport, _ = setup(tmp_path, symbols)
    client = RecordedPreparationClient(caller)
    class MutatingGraph:
        def compose_question_graph(self, request):
            request = deepcopy(request)
            request["candidate_nodes"][0]["allowed_claim_level"] = "CAUSAL_PROOF"
            return client.compose_question_graph(request)
    with pytest.raises(ValueError, match="source reconstruction"):
        prepare_strict_research(TEXT, intent_client=client, graph_client=MutatingGraph(), symbols=symbols)
    assert len(transport.calls) == 1
