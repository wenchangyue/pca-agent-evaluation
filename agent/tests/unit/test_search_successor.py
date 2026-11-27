import json

import pytest

from tests.unit.test_citation_verification import _efetch_xml, _esearch, _esummary, _FakeResponse
from tests.unit.test_task_network_calls import TASK, setup


def test_successor_authority_replays_without_resetting_model_budget(tmp_path):
    network, arguments, fake, _ = setup(tmp_path)
    row = network.execute(**arguments)
    before = network.control.budget(TASK).envelope
    params = {"query": 'SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
              "retmax": 20, "sort": "pub_date"}
    kwargs = {"source_receipt_sha256": row["receipt_sha256"], "parameters": params,
              "researcher_id": "synthetic-researcher", "approval": "Synthetic coverage continuation"}
    ref = network.control.authorize_search_successor(TASK, **kwargs)
    assert network.control.authorize_search_successor(TASK, **kwargs) == ref
    assert network.control.budget(TASK).envelope == before
    bindings = network.control.search_successors(TASK)
    assert len(bindings) == 1 and bindings[0]["artifact"] == ref
    assert bindings[0]["request"]["parameters"] == params
    assert len(fake.calls) == 1
    assert len(network.control.network_calls(TASK)) == 1
    with pytest.raises(ValueError, match="One bounded successor"):
        network.control.authorize_search_successor(TASK, **{**kwargs,
            "parameters": {**params, "query": params["query"] + ' AND recurrence[Title/Abstract]'}})


def test_successor_requires_actual_source_and_same_gene(tmp_path):
    network, arguments, fake, _ = setup(tmp_path)
    row = network.execute(**arguments)
    kwargs = {"source_receipt_sha256": row["receipt_sha256"],
              "parameters": {"query": 'AR[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
                             "retmax": 20, "sort": "pub_date"},
              "researcher_id": "synthetic", "approval": "Synthetic test"}
    with pytest.raises(ValueError, match="anchors"):
        network.control.authorize_search_successor(TASK, **kwargs)
    with pytest.raises(ValueError, match="predecessor"):
        network.control.authorize_search_successor(TASK, **{**kwargs, "source_receipt_sha256": "0" * 64})
    assert len(fake.calls) == 1


@pytest.mark.parametrize("overflow", [False, True])
def test_successor_network_execution_is_bound_replayable_and_capped(tmp_path, overflow):
    network, arguments, fake, _ = setup(tmp_path)
    first = network.execute(**arguments)
    params = {"query": 'SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
              "retmax": 20, "sort": "pub_date"}
    with pytest.raises(ValueError, match="Missing exact successor"):
        network.execute(**{**arguments, "parameters": params,
                           "successor_authorization_sha256": "0" * 64})
    assert len(fake.calls) == 1
    ref = network.control.authorize_search_successor(TASK,
        source_receipt_sha256=first["receipt_sha256"], parameters=params,
        researcher_id="synthetic", approval="Synthetic complementary query")
    raw = _esearch("222")
    raw["esearchresult"]["querytranslation"] = params["query"]
    if overflow:
        raw["esearchresult"].update(count="20", idlist=[str(x) for x in range(200, 220)], retmax="20")
    fake._responses.append(_FakeResponse(200, content=json.dumps(raw).encode()))
    second_args = {**arguments, "parameters": params, "successor_authorization_sha256": ref["sha256"]}
    if overflow:
        with pytest.raises(ValueError, match="blocks further"):
            network.execute(**second_args)
        row = network.control.network_calls(TASK)[-1]
        assert row["result"]["assessment"]["reason"] == "CUMULATIVE_RETRIEVAL_LIMIT_EXCEEDED"
    else:
        second = network.execute(**second_args)
        assert second["result"]["assessment"]["cumulative_unique_records"] == 2
        assert network.execute(**second_args) == second
    assert len(fake.calls) == 2
    assert network.control.network_calls(TASK)[0] == first


def test_successor_search_summary_and_citation_replay(tmp_path):
    from pca_research_agent.coordinator.task_pubmed_citations import (
        verify_confirmed_pubmed_citations,
    )
    from pca_research_agent.coordinator.task_pubmed_search import search_confirmed_pubmed
    from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
    from tests.unit.test_task_pubmed_citations import searched

    network, fake, old = searched(tmp_path)
    first = network.control.network_calls(TASK)[0]
    params = {"query": 'SPOP[Title/Abstract] AND "prostate cancer"[Title/Abstract]',
              "retmax": 20, "sort": "pub_date"}
    ref = network.control.authorize_search_successor(TASK, source_receipt_sha256=first["receipt_sha256"],
        parameters=params, researcher_id="synthetic", approval="Synthetic successor pilot")
    raw = _esearch("222")
    raw["esearchresult"]["querytranslation"] = params["query"]
    fake._responses.extend([
        _FakeResponse(200, content=json.dumps(raw).encode()),
        _FakeResponse(200, content=json.dumps(_esummary("222")).encode()),
        _FakeResponse(200, content=_efetch_xml("222")),
    ])
    source = first["request"]
    request = QuestionBoundPubMedSearchRequest(**params,
        source_decomposition_bundle_id=source["source_decomposition_bundle_id"],
        research_question_graph_id=source["graph_id"], research_question_node_id=source["node_id"])
    new = search_confirmed_pubmed(network, request, successor_authorization_sha256=ref["sha256"])
    assert new.manifest_id != old.manifest_id and new.request_count == 2
    result = verify_confirmed_pubmed_citations(network, evidence_manifest_id=new.manifest_id)
    assert result[0].request_count == 1
    assert verify_confirmed_pubmed_citations(network, evidence_manifest_id=new.manifest_id) == result
    admission = network.control.bind_literature_admission(TASK,
        evidence_manifest_id=new.manifest_id, citation_verification_id=result[0].verification_id)
    assert admission["sha256"]
    assert len(fake.calls) == 5
