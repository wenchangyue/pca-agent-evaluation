"""Synthetic HTTP responses; no live retrieval or scientific claims."""

import json
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.coordinator.task_network_calls import (
    TaskNetworkCaller,
    TaskNetworkTransportError,
)
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient
from tests.unit.test_budgeted_scientific_caller import TASK
from tests.unit.test_citation_verification import _esearch, _FakeClient, _FakeResponse
from tests.unit.test_scientific_scope import reviewed


def setup(tmp_path, responses=None):
    caller, guard, bundle, _, graph = reviewed(tmp_path)
    node = next(n for n in graph.nodes if "evidence_search" in n.candidate_capability_classes)
    raw = _esearch("111")
    raw["esearchresult"]["querytranslation"] = '"SPOP"[Title/Abstract]'
    fake = _FakeClient(responses or [_FakeResponse(200, content=json.dumps(raw).encode())])
    client = GlobalNCBIHTTPClient(runs_root=caller.root, client=fake,
                                  wall_clock=lambda: 100000.0, sleep=lambda _: None)
    network = TaskNetworkCaller(runs_root=caller.root, task_id=TASK, client=client,
                                email="synthetic@example.org", api_key="synthetic-private-value")
    arguments = {"source_decomposition_bundle_id": bundle.decomposition_bundle_id,
                 "graph_id": graph.graph_id, "node_id": node.node_id, "operation": "PUBMED_ESEARCH",
                 "parameters": {"query": "SPOP[Title/Abstract]", "retmax": 20, "sort": "relevance"}}
    return network, arguments, fake, guard


def test_http_intent_precedes_transport_and_success_reuses_same_native_chain(tmp_path):
    network, arguments, fake, _ = setup(tmp_path)
    get = fake.get

    def checked(*args, **kwargs):
        rows = network.control.network_calls(TASK)
        assert len(rows) == 1 and rows[0]["result"] is None
        return get(*args, **kwargs)

    fake.get = checked
    result = network.execute(**arguments)
    assert result["result"]["outcome"] == "SUCCESS"
    assert network.execute(**arguments) == result and len(fake.calls) == 1
    store = TaskBudgetControlStore(network.control._runs_root)
    with store.read_state(TASK) as state:
        assert state.pending_action_intent is None
        assert state.events[-1].action_type.value == "EXECUTE_TASK_NETWORK_CALL"
    for path in network.control._runs_root.rglob("*.json"):
        assert "synthetic-private-value" not in path.read_text()


def test_landed_response_recovers_without_duplicate_http(tmp_path, monkeypatch):
    network, arguments, fake, _ = setup(tmp_path)
    settle = network.control.settle_network_call
    monkeypatch.setattr(network.control, "settle_network_call",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic crash")))
    with pytest.raises(RuntimeError, match="synthetic crash"):
        network.execute(**arguments)
    assert network.control.pending_network_receipt(TASK) is not None
    monkeypatch.setattr(network.control, "settle_network_call", settle)
    assert network.execute(**arguments)["result"]["outcome"] == "SUCCESS"
    assert len(fake.calls) == 1


def test_unknown_outcome_stays_pending_and_blocks_models(tmp_path):
    network, arguments, fake, guard = setup(tmp_path)
    fake.get = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("unknown"))
    with pytest.raises(TaskNetworkTransportError):
        network.execute(**arguments)
    with pytest.raises(ValueError, match="unresolved"):
        network.execute(**arguments)
    with pytest.raises(ValueError, match="unresolved"):
        guard.reviewed_bundle()


@pytest.mark.parametrize("kind", ["count", "translation", "malformed"])
def test_bad_esearch_stops_before_followup_and_model_calls(tmp_path, kind):
    raw = _esearch("111")
    raw["esearchresult"]["querytranslation"] = '"SPOP"[Title/Abstract]'
    if kind == "count":
        raw["esearchresult"]["count"] = "21"
    elif kind == "translation":
        raw["esearchresult"]["querytranslation"] = '"AR"[Title/Abstract]'
    else:
        raw = {"malformed": True}
    network, arguments, fake, guard = setup(tmp_path, [_FakeResponse(200, content=json.dumps(raw).encode())])
    with pytest.raises(ValueError, match="blocks further"):
        network.execute(**arguments)
    rows = network.control.network_calls(TASK)
    assert rows[0]["result"]["outcome"] == "BLOCKED" and len(fake.calls) == 1
    with pytest.raises(ValueError, match="blocks further"):
        guard.reviewed_bundle()


def test_known_http_failures_use_bounded_attempts(tmp_path):
    network, arguments, fake, _ = setup(tmp_path, [_FakeResponse(503, content=b"busy")] * 2)
    with pytest.raises(ValueError, match="attempts exhausted"):
        network.execute(**arguments)
    assert len(fake.calls) == 2
    assert [r["request"]["attempt_index"] for r in network.control.network_calls(TASK)] == [1, 2]


@pytest.mark.parametrize("change", ["node", "graph", "retmax", "credential"])
def test_out_of_scope_request_never_reaches_transport(tmp_path, change):
    network, arguments, fake, _ = setup(tmp_path)
    if change == "node":
        arguments["node_id"] = "not_confirmed"
    elif change == "graph":
        arguments["graph_id"] = "not_confirmed"
    elif change == "retmax":
        arguments["parameters"]["retmax"] = 21
    else:
        arguments["parameters"]["api_key"] = "do-not-persist"
    with pytest.raises((ValueError, RuntimeError)):
        network.execute(**arguments)
    assert not fake.calls


def test_followup_requires_exact_search_pmids(tmp_path):
    network, arguments, fake, _ = setup(tmp_path)
    search = network.execute(**arguments)
    arguments.update(operation="PUBMED_EFETCH", parameters={
        "search_receipt_sha256": search["receipt_sha256"], "pmids": ["222"],
    })
    with pytest.raises(ValueError, match="PMIDs differ"):
        network.execute(**arguments)
    assert len(fake.calls) == 1
    arguments["parameters"]["pmids"] = ["111"]
    fake._responses.append(_FakeResponse(200, content=b"<PubmedArticleSet/>"))
    result = network.execute(**arguments)
    assert result["result"]["outcome"] == "SUCCESS" and len(fake.calls) == 2
    # HTTP success is not citation verification or report admission.
    assert result["result"]["assessment"] == {"reason": "HTTP_RESPONSE_RECORDED"}


def test_response_corruption_is_not_a_reusable_success(tmp_path):
    network, arguments, fake, _ = setup(tmp_path)
    result = network.execute(**arguments)
    path = network.control._runs_root / result["receipt_artifact"]["relative_path"]
    path.write_bytes(path.read_bytes().replace(b"SPOP", b"TP53"))
    with pytest.raises(RuntimeError, match="integrity"):
        network.execute(**arguments)
    assert len(fake.calls) == 1


def test_unsupported_query_and_unknown_operation_stop_before_io(tmp_path):
    network, arguments, fake, _ = setup(tmp_path)
    arguments["parameters"]["query"] = "unquoted multiword text"
    with pytest.raises(ValueError, match="prospective semantic"):
        network.execute(**arguments)
    arguments["operation"] = "ARBITRARY_DOWNLOAD"
    with pytest.raises(ValueError, match="allowlist"):
        network.execute(**arguments)
    assert not fake.calls


def test_pending_network_blocks_model_reservation_in_same_journal(tmp_path):
    network, arguments, _, _ = setup(tmp_path)
    network.control.reserve_network_call(TASK, {
        "schema_version": "1.0.0", "task_id": TASK, "attempt_index": 1, **arguments,
    })
    request = deepcopy(network.control.model_calls(TASK)[0]["request"])
    request["call_id"] = "provider_call_network_pending_probe"
    with pytest.raises(ValueError, match="unresolved|parallel"):
        network.control.reserve_call(TASK, request, input_token_ceiling=1000, work_unit_id="another-unit")


def test_changed_request_cannot_recover_other_pending_response(tmp_path, monkeypatch):
    network, arguments, fake, _ = setup(tmp_path)
    monkeypatch.setattr(network.control, "settle_network_call",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic crash")))
    with pytest.raises(RuntimeError):
        network.execute(**arguments)
    arguments["parameters"]["query"] = "AR[Title/Abstract]"
    with pytest.raises(ValueError, match="different network"):
        network.execute(**arguments)
    assert len(fake.calls) == 1


def test_forged_assessment_and_replacement_receipt_are_rejected(tmp_path, monkeypatch):
    network, arguments, _, _ = setup(tmp_path)
    monkeypatch.setattr(network.control, "settle_network_call",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic crash")))
    with pytest.raises(RuntimeError):
        network.execute(**arguments)
    ref = network.control.pending_network_receipt(TASK)
    result = json.loads((network.control._runs_root / ref["relative_path"]).read_text())
    assert network.control.record_network_receipt(TASK, result) == ref
    forged = deepcopy(result)
    forged["assessment"]["pmids"] = ["222"]
    with pytest.raises(ValueError, match="assessment differs"):
        network.control.record_network_receipt(TASK, forged)
    replacement = deepcopy(result)
    replacement["received_at_utc"] = "2026-09-18T00:00:00+00:00"
    with pytest.raises(ValueError, match="different HTTP receipt"):
        network.control.record_network_receipt(TASK, replacement)


def test_oversize_http_body_keeps_unknown_outcome_pending(tmp_path):
    from pca_research_agent.coordinator.task_network_contract import MAX_RESPONSE_BYTES

    network, arguments, fake, _ = setup(tmp_path, [_FakeResponse(200, content=b"x" * (MAX_RESPONSE_BYTES + 1))])
    with pytest.raises(ValueError, match="bounded receipt"):
        network.execute(**arguments)
    with pytest.raises(ValueError, match="unresolved"):
        network.execute(**arguments)
    assert len(fake.calls) == 1


def test_credential_echo_does_not_enter_a_response_artifact(tmp_path):
    network, arguments, fake, _ = setup(tmp_path, [_FakeResponse(503, content=b"synthetic-private-value")])
    with pytest.raises(ValueError, match="Credential value in HTTP response"):
        network.execute(**arguments)
    assert network.control.pending_network_receipt(TASK) is None
    for path in network.control._runs_root.rglob("*.json"):
        assert "synthetic-private-value" not in path.read_text()
    assert len(fake.calls) == 1


def test_transport_exception_traceback_does_not_reveal_credentials(tmp_path):
    import traceback

    network, arguments, fake, _ = setup(tmp_path)
    fake.get = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("URL api_key=synthetic-private-value"))
    with pytest.raises(TaskNetworkTransportError) as caught:
        network.execute(**arguments)
    assert "synthetic-private-value" not in "".join(traceback.format_exception(caught.value))
    assert caught.value.__suppress_context__
    assert network.control.pending_network_receipt(TASK) is None
    assert network.control.network_calls(TASK)[0]["result"] is None


def test_url_encoded_contact_echo_is_not_persisted(tmp_path):
    network, arguments, _, _ = setup(tmp_path, [_FakeResponse(503, content=b"synthetic%40example.org")])
    with pytest.raises(ValueError, match="Credential value"):
        network.execute(**arguments)
    assert network.control.pending_network_receipt(TASK) is None


def test_native_pubmed_search_uses_task_authority_without_legacy_decisions(tmp_path):
    from pca_research_agent.coordinator.task_pubmed_search import search_confirmed_pubmed
    from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
    from tests.unit.test_citation_verification import _esummary

    network, arguments, fake, guard = setup(tmp_path)
    fake._responses.insert(0, _FakeResponse(503, content=b"synthetic retry"))
    fake._responses.append(_FakeResponse(200, content=json.dumps(_esummary("111")).encode()))
    request = QuestionBoundPubMedSearchRequest(
        query=arguments["parameters"]["query"],
        source_decomposition_bundle_id=arguments["source_decomposition_bundle_id"],
        research_question_graph_id=arguments["graph_id"],
        research_question_node_id=arguments["node_id"], retmax=20,
    )
    result = search_confirmed_pubmed(network, request)
    assert result.schema_version == "2.0.0" and len(result.records) == 1
    assert result.execution_provenance.source_decomposition_bundle_id == request.source_decomposition_bundle_id
    assert len(network.control.network_calls(TASK)) == len(fake.calls) == result.request_count == 3
    assert result.api_key_used
    assert search_confirmed_pubmed(network, request) == result
    assert len(fake.calls) == 3
    node = next(n for n in guard.reviewed_bundle().question_graph["nodes"] if n["node_id"] == arguments["node_id"])
    assessment = guard.inspect_search_semantics(
        evidence_manifest_id=result.manifest_id, research_question_graph_id=arguments["graph_id"],
        research_question_node_id=arguments["node_id"], research_question=node["question"],
    )
    assert assessment["assessment"]["prospective_pass"]
    assert not assessment["durable_execution_proof"]
    with network.control.read_state(TASK) as state:
        assert all("DECIDE" not in (e.action_type.value if e.action_type else "") for e in state.events)
