"""Synthetic subscription preparation: no process, network or live model."""
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.subscription_preparation import (
    PREPARATION_OPERATIONS,
    RecordedPreparationClient,
    SubscriptionPreparationCaller,
)
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.providers.codex_subscription import SEMANTICS, SubscriptionConfig
from pca_research_agent.runtime.model_budget import TaskModelEnvelope
from tests.unit.test_strict_preparation import TEXT, GraphClient, candidate
from tests.unit.test_subscription_native import raw_result


@pytest.fixture
def symbols(tmp_path):
    import hashlib

    from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols

    path = tmp_path / "synthetic_symbols.tsv"
    data = b"hgnc_id\tsymbol\tstatus\nHGNC:11254\tSPOP\tApproved\n"
    path.write_bytes(data)
    return HGNCApprovedSymbols(path, expected_sha256=hashlib.sha256(data).hexdigest())


def prepared(tmp_path, *, guard=None, scope=None):
    from pca_research_agent.coordinator.preparation_scope import preparation_scope_sha256

    control = TaskBudgetControlStore(tmp_path / "runs")
    control.start_session(task_id="semantic-preparation", raw_request=TEXT)
    control.bind_envelope("semantic-preparation", TaskModelEnvelope(
        task_id="semantic-preparation",
        boundary_sha256=preparation_scope_sha256(scope) if scope is not None else "a" * 64,
        pricing_sha256="b" * 64,
        model="gpt-5.6-sol", stages=tuple(sorted(PREPARATION_OPERATIONS)), cost_ceiling_usd=1,
        input_price_per_million=1, output_price_per_million=2, cost_control_semantics=SEMANTICS))

    class Transport:
        def __init__(self):
            self.calls = []

        def execute(self, request):
            self.calls.append(deepcopy(request))
            payload = candidate() if request["operation"] == "research_intent_extraction" else {
                "selected_nodes": [{"node_id": "synthetic", "question": "Synthetic question",
                                    "why_included": "Synthetic reason", "selection_reason": "Synthetic"}]}
            if "candidate_nodes" in request["input_payload"]:
                payload = GraphClient().compose_question_graph(request["input_payload"])
            return raw_result(payload, len(self.calls))

    transport = Transport()
    caller = SubscriptionPreparationCaller(
        runs_root=tmp_path / "runs", task_id="semantic-preparation",
        config=SubscriptionConfig(executable="/synthetic/codex"), client=transport,
        authorize_request=guard or (lambda context, op, request: None),
        input_token_bound=lambda _: 1000)
    return caller, transport


def test_both_preparation_operations_settle_and_replay(tmp_path):
    caller, transport = prepared(tmp_path)
    client = RecordedPreparationClient(caller)
    request = {"raw_text": TEXT}
    assert client.extract_research_intent(request) == candidate()
    assert client.extract_research_intent(request) == candidate()
    client.compose_question_graph({"synthetic": "graph request"})
    assert len(transport.calls) == 2
    assert set(client.bindings) == PREPARATION_OPERATIONS
    budget = caller.control.budget(caller.task_id)
    assert len(budget.settlements) == 2 and budget.pending is None
    with pytest.raises(ValueError, match="No researcher-confirmed"):
        caller.control.confirmed_boundary(caller.task_id)


def test_preparation_cannot_execute_review_or_retrieval(tmp_path):
    caller, transport = prepared(tmp_path)
    for operation in ("scientific_review", "pubmed_query_plan"):
        with pytest.raises(ValueError, match="cannot execute"):
            caller.execute(operation, {})
    assert not transport.calls


def test_scope_guard_precedes_transport(tmp_path):
    def deny(*args):
        raise ValueError("Synthetic denied scope")
    caller, transport = prepared(tmp_path, guard=deny)
    with pytest.raises(ValueError, match="denied scope"):
        caller.execute("research_intent_extraction", {"raw_text": TEXT})
    assert not transport.calls and not caller.control.model_calls(caller.task_id)


def test_incomplete_receipts_cannot_supply_a_binding(tmp_path, symbols):
    from pca_research_agent.coordinator.subscription_preparation import replay_recorded_preparation

    caller, transport = prepared(tmp_path)
    caller.execute("research_intent_extraction", {"raw_text": TEXT})
    with pytest.raises(ValueError, match="two settled"):
        replay_recorded_preparation(runs_root=caller.root, task_id=caller.task_id, symbols=symbols)
    assert len(transport.calls) == 1


def test_changed_input_does_not_start_second_work_unit(tmp_path):
    caller, transport = prepared(tmp_path)
    caller.execute("research_intent_extraction", {"raw_text": TEXT})
    with pytest.raises(ValueError, match="differs"):
        caller.execute("research_intent_extraction", {"raw_text": "changed"})
    assert len(transport.calls) == 1


def test_preparation_return_recovers_without_repeating_transport(tmp_path, monkeypatch):
    caller, transport = prepared(tmp_path)
    original = caller._persist_receipt
    def crash(*args):
        raise RuntimeError("Synthetic receipt persistence failure")
    monkeypatch.setattr(caller, "_persist_receipt", crash)
    with pytest.raises(RuntimeError):
        caller.execute("research_intent_extraction", {"raw_text": TEXT})
    assert caller.control.budget(caller.task_id).pending is not None
    monkeypatch.setattr(caller, "_persist_receipt", original)
    result = caller.execute("research_intent_extraction", {"raw_text": TEXT})
    assert result.reused and len(transport.calls) == 1
    assert caller.control.budget(caller.task_id).pending is None


def test_native_recorded_client_connects_both_semantic_stages(tmp_path, symbols):
    from pca_research_agent.decomposition.strict_preparation import prepare_strict_research

    caller, transport = prepared(tmp_path)
    client = RecordedPreparationClient(caller)
    result = prepare_strict_research(TEXT, intent_client=client, graph_client=client, symbols=symbols)
    assert result["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
    assert len(result["research_question_graph"]["nodes"]) == 4
    assert len(transport.calls) == len(client.bindings) == 2
    assert len(caller.control.budget(caller.task_id).settlements) == 2
    assert not any(result["permissions"].values())
    from pca_research_agent.coordinator.subscription_preparation import replay_recorded_preparation

    binding = replay_recorded_preparation(runs_root=caller.root, task_id=caller.task_id, symbols=symbols)
    assert binding["candidate"] == result
    assert binding["execution_authorized"] is False
    assert len(binding["receipts"]) == 2 and len(transport.calls) == 2
    with pytest.raises(ValueError):
        replay_recorded_preparation(runs_root=caller.root, task_id=caller.task_id, symbols=symbols,
                                    answer_rounds=[{"comparator": ["changed comparator"]}])
