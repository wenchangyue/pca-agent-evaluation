"""Native identity/scope checks using synthetic scientific responses.

The test abstracts/query are intentionally fixtures, not an evaluation of the
biological correctness of a SPOP question, NEPC query or AR abstract.
"""

from copy import deepcopy

import pytest

from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.evidence.artifacts import EvidenceArtifactError, EvidenceArtifactStore
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter
from pca_research_agent.evidence.query_semantics import QuerySemanticValidationError
from pca_research_agent.planning.focus import scientific_review_from_payload
from pca_research_agent.review.service import ScientificReviewer
from tests.unit.test_budgeted_scientific_caller import TASK
from tests.unit.test_citation_verification import _esearch, _esummary, _FakeClient, _FakeResponse
from tests.unit.test_scientific_literature_flow import prepared as prepared_flow
from tests.unit.test_task_graph_review import prepared as prepared_review


def reviewed(tmp_path):
    caller, client, graph = prepared_review(tmp_path)
    guard = ConfirmedScientificScope(runs_root=caller.root, task_id=TASK)
    caller.authorize_request = guard
    outcome = review_confirmed_task_graph(caller)
    bundle = TaskDecompositionBundleStore(caller.root).load(
        task_id=TASK, decomposition_bundle_id=outcome["decomposition_bundle_id"],
    )
    guard.decomposition_bundle_id = bundle.decomposition_bundle_id
    return caller, guard, bundle, client, graph


def integrated(tmp_path, monkeypatch):
    caller, guard, bundle, _, _ = reviewed(tmp_path)
    flow, arguments, client = prepared_flow(tmp_path, monkeypatch, caller=caller, source_bundle=bundle)
    caller.authorize_request = guard
    return flow, arguments, client, guard


def test_graph_review_bootstrap_and_all_six_source_bound_calls(tmp_path, monkeypatch):
    flow, arguments, client, guard = integrated(tmp_path, monkeypatch)
    guard.validate_evidence_source(**{k: v for k, v in arguments.items() if k != "citation_verification_id"})
    result = flow.run(**arguments)
    assert len(client.calls) == 6 and len(result["directions"]) == 1
    assert len(guard.control.model_calls(TASK)) == 7
    assert flow.run(**arguments) == result and len(client.calls) == 6
    assert not result["report_authorized"]


@pytest.mark.parametrize("field,value", [
    ("research_question", "A substituted research question?"),
    ("research_question_graph_id", "graph_wrong"),
    ("research_question_node_id", "node_wrong"),
])
def test_scope_substitution_rejected_before_model_call(tmp_path, monkeypatch, field, value):
    flow, arguments, client, _ = integrated(tmp_path, monkeypatch)
    arguments[field] = value
    with pytest.raises(ValueError, match="differs from the confirmed graph"):
        flow.run(**arguments)
    assert not client.calls


def test_native_source_from_another_graph_cannot_be_relabelled(tmp_path, monkeypatch):
    caller, guard, _, _, graph = reviewed(tmp_path)
    flow, arguments, client = prepared_flow(tmp_path, monkeypatch, caller=caller)
    caller.authorize_request = guard
    node = next(n for n in graph.nodes if "evidence_search" in n.candidate_capability_classes)
    arguments.update(research_question_graph_id=graph.graph_id,
                     research_question_node_id=node.node_id, research_question=node.question)
    with pytest.raises(ValueError, match="Search provenance differs"):
        flow.run(**arguments)
    assert not client.calls


def test_missing_reviewed_bundle_blocks_scientific_inputs(tmp_path):
    caller, _, _ = prepared_review(tmp_path)
    guard = ConfirmedScientificScope(runs_root=caller.root, task_id=TASK)
    with pytest.raises(ValueError, match="reviewed decomposition"):
        guard(caller.control.confirmed_boundary(TASK), "pubmed_relevance_proposal", {})


def test_forged_confirmation_is_not_an_authority(tmp_path):
    caller, _, graph = prepared_review(tmp_path)
    guard = ConfirmedScientificScope(runs_root=caller.root, task_id=TASK)
    confirmation = deepcopy(caller.control.confirmed_boundary(TASK))
    confirmation["report_authorized"] = True
    with pytest.raises(ValueError, match="exact recorded confirmation"):
        guard(confirmation, "scientific_review", ScientificReviewer().build_model_request(graph))


@pytest.mark.parametrize("retmax,total", [(21, 1), (20, 21)])
def test_original_search_limits_cannot_be_hidden_by_small_returned_list(tmp_path, retmax, total):
    caller, guard, bundle, _, graph = reviewed(tmp_path)
    node = next(n for n in graph.nodes if "evidence_search" in n.candidate_capability_classes)
    response = _esearch("111")
    response["esearchresult"]["count"] = str(total)
    source = PubMedEUtilitiesAdapter(
        email="synthetic@example.org", enforce_rate_limit=False,
        client=_FakeClient([_FakeResponse(200, payload=response), _FakeResponse(200, payload=_esummary("111"))]),
    ).search(QuestionBoundPubMedSearchRequest(
        query="SPOP[Title/Abstract]", source_decomposition_bundle_id=bundle.decomposition_bundle_id,
        research_question_graph_id=graph.graph_id, research_question_node_id=node.node_id, retmax=retmax,
    ), artifact_store=EvidenceArtifactStore(caller.root), task_id=TASK)
    assert len(source.records) == 1
    with pytest.raises(ValueError, match="retrieval limits"):
        guard.validate_evidence_source(
            evidence_manifest_id=source.manifest_id, research_question_graph_id=graph.graph_id,
            research_question_node_id=node.node_id, research_question=node.question,
        )


def test_migrated_approval_cannot_replace_task_budgeted_review(tmp_path):
    caller, guard, approved, _, graph = reviewed(tmp_path)
    migrated = TaskDecompositionBundleStore(caller.root).persist(
        task_id=TASK, intent=graph.intent, question_graph=graph,
        scientific_review=scientific_review_from_payload(approved.scientific_review),
        source_type=DecompositionBundleSourceType.MIGRATED_SOURCE,
    )
    guard.decomposition_bundle_id = migrated.decomposition_bundle_id
    with pytest.raises(ValueError, match="provider-reviewed exact confirmed graph"):
        guard.reviewed_bundle()


@pytest.mark.parametrize("failure,match", [("unknown_usage", "unresolved"), ("invalid_output", "attempts exhausted")])
def test_model_stop_also_blocks_downstream_source_execution(tmp_path, monkeypatch, failure, match):
    flow, arguments, client, guard = integrated(tmp_path, monkeypatch)
    create = client.create

    def failed(**body):
        response = create(**body)
        if failure == "unknown_usage":
            response.changes = {"input_tokens": None}
        else:
            response.output_text = "{}"
        return response

    monkeypatch.setattr(client, "create", failed)
    with pytest.raises(ValueError):
        flow.run(**arguments)
    with pytest.raises(ValueError, match=match):
        guard.validate_evidence_source(**{k: v for k, v in arguments.items() if k != "citation_verification_id"})
    assert len(client.calls) == (1 if failure == "unknown_usage" else 2)


@pytest.mark.parametrize("source_kind,error", [
    ("citation", EvidenceArtifactError), ("semantic_proof", QuerySemanticValidationError),
])
def test_source_corruption_between_stages_stops_before_second_call(tmp_path, monkeypatch, source_kind, error):
    flow, arguments, client, guard = integrated(tmp_path, monkeypatch)
    store = EvidenceArtifactStore(flow.root)
    citation = store.load_citation_manifest(
        task_id=TASK, evidence_manifest_id=arguments["evidence_manifest_id"],
        verification_id=arguments["citation_verification_id"],
    )
    raw = flow.root / citation.source_artifact.relative_path
    if source_kind == "semantic_proof":
        reports = list((flow.root / TASK).rglob("query_semantic_validation_report.json"))
        assert len(reports) == 1
        raw = reports[0]
    original_create = client.create

    def mutate_source(**body):
        response = original_create(**body)
        raw.write_bytes(b"corrupted synthetic source")
        return response

    monkeypatch.setattr(client, "create", mutate_source)
    with pytest.raises(error):
        flow.run(**arguments)
    assert len(client.calls) == 1
    assert len(guard.control.model_calls(TASK)) == 2  # graph review + first scientific call


@pytest.mark.parametrize("translation,status", [
    ('"SPOP"[Title/Abstract]', "PASS"),
    ('"AR"[Title/Abstract]', "BLOCKED"),
])
def test_task_bound_query_assessment_needs_no_legacy_action_decision(tmp_path, translation, status):
    caller, guard, bundle, _, graph = reviewed(tmp_path)
    node = next(n for n in graph.nodes if "evidence_search" in n.candidate_capability_classes)
    raw = _esearch("111")
    raw["esearchresult"]["querytranslation"] = translation
    client = _FakeClient([_FakeResponse(200, payload=raw), _FakeResponse(200, payload=_esummary("111"))])
    store = EvidenceArtifactStore(caller.root)
    source = PubMedEUtilitiesAdapter(email="synthetic@example.org", enforce_rate_limit=False,
                                    client=client).search(
        QuestionBoundPubMedSearchRequest(
            query="SPOP[Title/Abstract]", source_decomposition_bundle_id=bundle.decomposition_bundle_id,
            research_question_graph_id=graph.graph_id, research_question_node_id=node.node_id,
        ), artifact_store=store, task_id=TASK,
    )
    arguments = {"evidence_manifest_id": source.manifest_id, "research_question_graph_id": graph.graph_id,
                 "research_question_node_id": node.node_id, "research_question": node.question}
    result = guard.inspect_search_semantics(**arguments)
    assert result["assessment"]["status"] == status
    assert result["assessment"]["prospective_pass"] is (status == "PASS")
    assert not result["network_execution_authorized"] and not result["durable_execution_proof"]
    assert "decision_id" not in result and "execution_release_id" not in result
    assert len(client.calls) == 2  # ESearch + ESummary; no citation fetch.
    raw_path = caller.root / next(ref.relative_path for ref in source.raw_response_artifacts
                                 if ref.artifact_type == "ncbi_esearch_response")
    raw_path.write_bytes(b"corrupted synthetic ESearch")
    with pytest.raises(EvidenceArtifactError):
        guard.inspect_search_semantics(**arguments)


def test_scope_guard_allows_receipt_recovery_but_not_a_duplicate_call(tmp_path, monkeypatch):
    flow, arguments, client, guard = integrated(tmp_path, monkeypatch)
    original = flow.caller.control.settle_call
    monkeypatch.setattr(flow.caller.control, "settle_call",
                        lambda *a: (_ for _ in ()).throw(RuntimeError("synthetic crash after receipt")))
    with pytest.raises(RuntimeError, match="synthetic crash"):
        flow.run(**arguments)
    assert len(client.calls) == 1 and guard.control.budget(TASK).pending is not None
    monkeypatch.setattr(flow.caller.control, "settle_call", original)
    result = flow.run(**arguments)
    assert len(client.calls) == 6 and len(result["directions"]) == 1
    assert guard.control.budget(TASK).pending is None
