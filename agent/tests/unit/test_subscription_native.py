"""Offline subscription/native-journal fixtures; no actual model access."""
import json
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
from pca_research_agent.coordinator.subscription_calls import SubscriptionScientificCaller
from pca_research_agent.coordinator.task_boundary_confirmation import (
    envelope_from_packet,
    prepare_confirmation_packet,
)
from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
from pca_research_agent.planning.focus import research_question_graph_from_payload
from pca_research_agent.providers.codex_subscription import (
    SEMANTICS,
    SubscriptionConfig,
    invocation,
    parse_events,
    subscription_environment,
)
from pca_research_agent.providers.scientific_contracts import SCIENTIFIC_CONTRACTS
from tests.unit.test_scientific_review import _approve_payload
from tests.unit.test_task_boundary_confirmation import confirm, setup


def raw_result(candidate, index=1):
    events = [{"type": "thread.started", "thread_id": f"synthetic-{index}"},
              {"type": "turn.started"},
              {"type": "item.completed", "item": {"type": "agent_message", "text": json.dumps(candidate)}},
              {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 50}}]
    raw = "\n".join(json.dumps(row) for row in events)
    return {"raw_jsonl": raw, "exit_code": 0, "observation": parse_events(raw.encode(), exit_code=0), "parsed_output": candidate}


def prepared(tmp_path):
    control, packet, symbols = setup(tmp_path)
    envelope = replace(envelope_from_packet(packet), model="gpt-5.6-sol",
                       stages=("scientific_review", *SCIENTIFIC_CONTRACTS), cost_control_semantics=SEMANTICS)
    packet = prepare_confirmation_packet(packet["front_door"], envelope, symbols=symbols)
    confirm(control, packet, symbols)
    control.bind_envelope("boundary-test", envelope)
    graph = research_question_graph_from_payload(packet["front_door"]["research_question_graph"])

    class Client:
        def __init__(self):
            self.calls = []

        def execute(self, request):
            self.calls.append(request)
            return raw_result(_approve_payload(graph), len(self.calls))

    client = Client()
    caller = SubscriptionScientificCaller(
        runs_root=tmp_path / "runs", task_id="boundary-test",
        config=SubscriptionConfig(executable="/synthetic/codex"), client=client,
        authorize_request=ConfirmedScientificScope(runs_root=tmp_path / "runs", task_id="boundary-test"),
        input_token_bound=lambda _: 1000,
    )
    return caller, client


def test_subscription_graph_review_and_native_replay(tmp_path):
    caller, client = prepared(tmp_path)
    result = review_confirmed_task_graph(caller)
    assert result["status"] == "APPROVED"
    assert review_confirmed_task_graph(caller) == result
    assert len(client.calls) == 1
    row = caller.control.budget(caller.task_id).settlements[0]
    assert row.reported_cost_usd is None
    assert row.cost_source == "SUBSCRIPTION_USAGE_API_EQUIVALENT_ESTIMATE_NOT_BILL"
    bundle = caller.providers.load(task_id=caller.task_id, call_id=result["provider_call_id"])
    assert bundle.receipt.schema_version == "2.0.0"
    assert bundle.receipt.model_returned is None
    assert "sdk_response" not in bundle.outcome


def test_landed_subscription_receipt_recovers_without_second_call(tmp_path, monkeypatch):
    caller, client = prepared(tmp_path)
    settle = caller.control.settle_call
    def crash(*args):
        raise RuntimeError("Synthetic crash after receipt")
    monkeypatch.setattr(caller.control, "settle_call", crash)
    with pytest.raises(RuntimeError):
        review_confirmed_task_graph(caller)
    monkeypatch.setattr(caller.control, "settle_call", settle)
    assert review_confirmed_task_graph(caller)["status"] == "APPROVED"
    assert len(client.calls) == 1


@pytest.mark.parametrize("failure", ["validation", "write"])
def test_returned_output_survives_receipt_failure_and_recovers(tmp_path, monkeypatch, failure):
    from pca_research_agent.providers.subscription_receipts import SubscriptionCallStore

    caller, client = prepared(tmp_path)
    method = "_validate_receipt" if failure == "validation" else "persist"
    original = getattr(SubscriptionCallStore, method)
    def crash(*args, **kwargs):
        raise RuntimeError("Synthetic receipt failure")
    monkeypatch.setattr(SubscriptionCallStore, method, crash)
    with pytest.raises(RuntimeError, match="Synthetic receipt failure"):
        review_confirmed_task_graph(caller)
    captures = list((caller.root / caller.task_id / "model_budget_artifacts").glob("subscription_returned_*.json"))
    assert len(captures) == 1
    content = json.loads(captures[0].read_text())
    assert content["status"] == "CAPTURED_NOT_SETTLED"
    assert content["request"] == client.calls[0]
    assert content["outcome"]["raw_jsonl"]
    assert captures[0].stat().st_mode & 0o777 == 0o600
    assert caller.control.budget(caller.task_id).pending is not None
    assert not caller.control.budget(caller.task_id).settlements
    monkeypatch.setattr(SubscriptionCallStore, method, original)
    assert review_confirmed_task_graph(caller)["status"] == "APPROVED"
    assert len(client.calls) == 1


def test_tampered_returned_capture_blocks_without_new_call(tmp_path, monkeypatch):
    caller, client = prepared(tmp_path)
    original = caller._persist_receipt
    monkeypatch.setattr(caller, "_persist_receipt", lambda *args: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError):
        review_confirmed_task_graph(caller)
    path, = (caller.root / caller.task_id / "model_budget_artifacts").glob("subscription_returned_*.json")
    path.write_text(path.read_text() + " ")
    monkeypatch.setattr(caller, "_persist_receipt", original)
    with pytest.raises(ValueError, match="binding mismatch"):
        review_confirmed_task_graph(caller)
    assert len(client.calls) == 1
    assert caller.control.budget(caller.task_id).pending is not None


def test_optional_cache_write_usage_is_preserved_in_receipt(tmp_path):
    caller, client = prepared(tmp_path)
    execute = client.execute
    def with_usage(request):
        outcome = execute(request)
        events = [json.loads(row) for row in outcome["raw_jsonl"].splitlines()]
        events[-1]["usage"].update(cache_write_input_tokens=12, reasoning_output_tokens=5)
        outcome["raw_jsonl"] = "\n".join(json.dumps(row) for row in events)
        outcome["observation"] = parse_events(outcome["raw_jsonl"].encode(), exit_code=0)
        return outcome
    client.execute = with_usage
    result = review_confirmed_task_graph(caller)
    bundle = caller.providers.load(task_id=caller.task_id, call_id=result["provider_call_id"])
    assert bundle.receipt.usage["cache_write_input_tokens"] == 12
    assert review_confirmed_task_graph(caller) == result
    assert len(client.calls) == 1


def test_unknown_exit_never_retries(tmp_path):
    caller, client = prepared(tmp_path)
    def timeout(request):
        client.calls.append(request)
        raise TimeoutError("Synthetic unknown outcome")
    client.execute = timeout
    with pytest.raises(TimeoutError):
        review_confirmed_task_graph(caller)
    with pytest.raises(FileNotFoundError):
        review_confirmed_task_graph(caller)
    assert len(client.calls) == 1
    assert caller.control.budget(caller.task_id).pending is not None


def test_task_turn_limit_blocks_new_call_but_keeps_readback(tmp_path):
    from pca_research_agent.evidence.relevance import relevance_proposal_model_request
    from tests.unit.test_relevance_blind_assessment import _snapshot
    caller, client = prepared(tmp_path)
    result = review_confirmed_task_graph(caller)
    caller.config = replace(caller.config, max_task_calls=1)
    assert review_confirmed_task_graph(caller) == result
    caller.authorize_request = lambda *args: None  # synthetic scope, no transport permitted
    with pytest.raises(ValueError, match="turn limit"):
        caller.execute("pubmed_relevance_proposal", relevance_proposal_model_request(_snapshot()))
    assert len(client.calls) == 1


def test_api_credentials_and_custom_endpoints_are_not_inherited():
    env = subscription_environment({"HOME": "/synthetic", "PATH": "/bin", "OPENAI_API_KEY": "secret",
                                    "CODEX_API_KEY": "secret", "OPENAI_BASE_URL": "https://wrong",
                                    "CODEX_HOME": "/wrong", "HTTPS_PROXY": "https://wrong"})
    assert env == {"HOME": "/synthetic", "PATH": "/bin"}


def test_command_requires_subscription_and_disables_ambient_configuration(tmp_path):
    cmd = invocation(SubscriptionConfig(executable="/synthetic/codex"), tmp_path, tmp_path / "schema.json")
    assert "--ignore-user-config" in cmd and "--ephemeral" in cmd
    assert 'forced_login_method="chatgpt"' in cmd
    assert "read-only" in cmd and "shell_tool" in cmd and "multi_agent" in cmd
    assert "--dangerously-bypass-approvals-and-sandbox" not in cmd


@pytest.mark.parametrize("all_bad", [False, True])
def test_subscription_end_to_end_to_researcher_review(tmp_path, monkeypatch, all_bad):
    import tests.unit.test_claim_direction_screening as direction_fixture
    import tests.unit.test_scientific_literature_flow as science_fixture
    import tests.unit.test_task_literature_executor as executor_fixture
    from pca_research_agent.coordinator.task_report_execution import execute_confirmed_research
    from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
    from tests.unit.test_abstract_report_provider_review import Reviewer
    from tests.unit.test_citation_verification import _esearch, _FakeResponse
    from tests.unit.test_task_query_planning import Planner

    span = direction_fixture.SUPPORT_SPAN + " In n = 494 tumors, P < 0.001."
    for module in (direction_fixture, science_fixture, executor_fixture):
        monkeypatch.setattr(module, "SUPPORT_SPAN", span)
    caller, client = prepared(tmp_path)
    review = review_confirmed_task_graph(caller)
    bundle = TaskDecompositionBundleStore(caller.root).load(
        task_id=caller.task_id, decomposition_bundle_id=review["decomposition_bundle_id"])
    caller.authorize_request.decomposition_bundle_id = bundle.decomposition_bundle_id
    monkeypatch.setattr(executor_fixture, "reviewed", lambda _: (caller, caller.authorize_request, bundle, client, None))
    _, network, _, _, sdk, http = executor_fixture.prepared(tmp_path, all_bad=all_bad)
    search = _esearch("111")
    search["esearchresult"]["querytranslation"] = '"SPOP"[Title/Abstract] AND "prostate cancer"[Title/Abstract]'
    http._responses[0] = _FakeResponse(200, content=json.dumps(search).encode())
    planner, reviewer = Planner(), Reviewer("APPROVE")
    class ScientificClient:
        def __init__(self):
            self.calls = []
        def execute(self, request):
            self.calls.append(request)
            op = request["operation"]
            body = {"text": {"format": {"name": op + "_candidate"}},
                    "input": [{"content": [{"text": json.dumps(request["input_payload"])}]}]}
            source = planner if op == "pubmed_query_plan" else reviewer if op == "abstract_report_review" else sdk
            payload = json.loads(source.create(**body).output_text)
            if op == "pubmed_relevance_blind_review":
                payload["schema_version"] = "1.0.0"  # native existing host contract
            return raw_result(payload, len(self.calls)+1)
    transport = ScientificClient()
    caller.client = transport
    result = execute_confirmed_research(caller=caller, network=network)
    assert result["status"] == "RESEARCHER_FINAL_DECISION_REQUIRED"
    assert not result["research_task_completed"]
    before = len(transport.calls)
    assert execute_confirmed_research(caller=caller, network=network) == result
    assert len(transport.calls) == before
    assert len(http.calls) == 3
