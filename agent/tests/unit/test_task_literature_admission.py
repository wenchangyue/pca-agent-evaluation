"""Synthetic new-route search -> admission -> six scientific stages, no legacy grants."""

import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.scientific_flow import ScientificLiteratureFlow
from pca_research_agent.coordinator.task_network_calls import TaskNetworkCaller
from pca_research_agent.coordinator.task_pubmed_citations import verify_confirmed_pubmed_citations
from pca_research_agent.coordinator.task_pubmed_search import search_confirmed_pubmed
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient
from pca_research_agent.evidence.relevance import PubMedRelevanceWorkflow, _extract_abstract_records
from pca_research_agent.evidence.relevance_models import RelevanceAbstractSnapshot
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeClient,
    _FakeResponse,
)
from tests.unit.test_claim_direction_screening import SUPPORT_SPAN
from tests.unit.test_scientific_literature_flow import ScientificSDK
from tests.unit.test_scientific_scope import reviewed


def prepared(tmp_path, *, excluded="retracted", all_bad=False, bind=True, case_revalidation=False):
    caller, guard, bundle, _, graph = reviewed(tmp_path)
    node = next(n for n in graph.nodes if "evidence_search" in n.candidate_capability_classes)
    raw = _esearch("111")
    raw["esearchresult"].update(count="2", retmax="2", idlist=["111", "222"],
                                querytranslation='"SPOP"[Title/Abstract]')
    if case_revalidation:
        raw["esearchresult"]["querytranslation"] = '"spop"[Title/Abstract]'
    summary = _esummary("111")
    summary["result"]["uids"].append("222")
    summary["result"]["222"] = _esummary("222")["result"]["222"]
    xml = ET.fromstring(_efetch_xml("111", publication_types=("Retracted Publication",) if all_bad else ("Journal Article",)))
    abstract = ET.SubElement(xml.find(".//Article"), "Abstract")
    ET.SubElement(abstract, "AbstractText").text = SUPPORT_SPAN
    if excluded != "missing":
        xml.extend(ET.fromstring(_efetch_xml("222", publication_types=("Retracted Publication",))))
    fake = _FakeClient([_FakeResponse(200, content=json.dumps(raw).encode()),
                        _FakeResponse(200, content=json.dumps(summary).encode()),
                        _FakeResponse(200, content=ET.tostring(xml))])
    network = TaskNetworkCaller(runs_root=caller.root, task_id=caller.task_id, email="synthetic@example.org",
                                client=GlobalNCBIHTTPClient(runs_root=caller.root, client=fake,
                                                            wall_clock=lambda: 100000.0, sleep=lambda _: None))
    request = QuestionBoundPubMedSearchRequest(
        query="SPOP[Title/Abstract]", retmax=20, source_decomposition_bundle_id=bundle.decomposition_bundle_id,
        research_question_graph_id=graph.graph_id, research_question_node_id=node.node_id,
    )
    if case_revalidation:
        from pca_research_agent.evidence.pubmed import EvidenceTransportError

        with pytest.raises(EvidenceTransportError):
            search_confirmed_pubmed(network, request)
        source = caller.control.network_calls(caller.task_id)[0]
        caller.control.revalidate_pubmed_case(caller.task_id,
            source_receipt_sha256=source["receipt_sha256"], operator_id="synthetic operator")
    search = search_confirmed_pubmed(network, request)
    citation, _ = verify_confirmed_pubmed_citations(network, evidence_manifest_id=search.manifest_id)
    args = {"evidence_manifest_id": search.manifest_id, "citation_verification_id": citation.verification_id,
            "research_question_graph_id": graph.graph_id, "research_question_node_id": node.node_id,
            "research_question": node.question}
    if bind:
        args["task_literature_admission_artifact"] = caller.control.bind_literature_admission(
            caller.task_id, evidence_manifest_id=search.manifest_id, citation_verification_id=citation.verification_id,
        )
    sdk = ScientificSDK()
    caller.client = sdk
    return ScientificLiteratureFlow(runs_root=caller.root, caller=caller), args, sdk, guard, fake


@pytest.mark.parametrize("excluded", ["retracted", "missing"])
def test_native_new_route_keeps_exclusions_and_runs_six_source_guarded_stages(tmp_path, excluded):
    flow, args, sdk, guard, fake = prepared(tmp_path, excluded=excluded)
    result = flow.run(**args)
    assert result["status"] == "DIRECTION_SCREENING_RECORDED" and len(sdk.calls) == 6
    assert result["directions"][0]["supports_count"] == 1
    assert result["excluded_citations"][0]["record"]["pmid"] == "222"
    assert not result["report_authorized"] and not result["task_completion_authorized"]
    assert flow.run(**args) == result and len(sdk.calls) == 6 and len(fake.calls) == 3
    assert len(guard.control.model_calls(flow.caller.task_id)) == 7  # Graph review + six stages.
    with guard.control.read_state(flow.caller.task_id) as state:
        assert all("DECIDE" not in (e.action_type.value if e.action_type else "") for e in state.events)


def test_all_excluded_stops_before_model_spending(tmp_path):
    flow, args, sdk, _, _ = prepared(tmp_path, all_bad=True)
    result = flow.run(**args)
    assert result["status"] == "NO_ELIGIBLE_CITATIONS" and len(result["excluded_citations"]) == 2
    assert not sdk.calls and not result["directions"] and not result["report_authorized"]


def test_admission_is_idempotent_and_not_just_a_readable_local_file(tmp_path):
    flow, args, _, _, _ = prepared(tmp_path)
    control, task = flow.caller.control, flow.caller.task_id
    reference = args["task_literature_admission_artifact"]
    assert control.bind_literature_admission(task, **{k: args[k] for k in ("evidence_manifest_id", "citation_verification_id")}) == reference
    payload = control.literature_admission(task, reference)
    assert payload["admission"]["original_pmids"] == ["111", "222"]
    assert payload["admission"]["eligible_pmids"] == ["111"]
    copied = control._persist(task, "task_literature_admission", {**payload, "unbound": True})
    with pytest.raises(ValueError, match="not bound"):
        control.literature_admission(task, copied)


def test_landed_admission_intent_recovers_without_another_binding(tmp_path, monkeypatch):
    flow, args, _, _, _ = prepared(tmp_path, bind=False)
    control, task = flow.caller.control, flow.caller.task_id
    append = control._append

    def crash(state, action, ref, **kwargs):
        if kwargs.get("result_ref") is not None:
            raise RuntimeError("synthetic crash")
        return append(state, action, ref, **kwargs)

    monkeypatch.setattr(control, "_append", crash)
    keys = {k: args[k] for k in ("evidence_manifest_id", "citation_verification_id")}
    with pytest.raises(RuntimeError, match="synthetic crash"):
        control.bind_literature_admission(task, **keys)
    monkeypatch.setattr(control, "_append", append)
    ref = control.bind_literature_admission(task, **keys)
    assert control.literature_admission(task, ref)["admission"]["eligible_pmids"] == ["111"]


def test_changed_admission_or_source_is_rejected_before_models(tmp_path):
    flow, args, sdk, _, _ = prepared(tmp_path)
    ref = args["task_literature_admission_artifact"]
    path = flow.root / ref["relative_path"]
    path.write_bytes(path.read_bytes().replace(b"PUBLICATION_RETRACTED", b"PUBLICATION_ACCEPTED"))
    with pytest.raises(RuntimeError, match="integrity"):
        flow.run(**args)
    assert not sdk.calls


def test_source_guard_rejects_snapshot_subset_rewrite(tmp_path, monkeypatch):
    flow, args, sdk, guard, _ = prepared(tmp_path)
    relevance = PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(flow.root))
    result = relevance.prepare(task_id=flow.caller.task_id, **args)
    request = result["model_request"]
    snapshot = relevance.prepared_snapshot(task_id=flow.caller.task_id, workflow_id=request["task_context"]["workflow_id"])
    assert snapshot.schema_version == "3.1.0"
    changed = replace(snapshot, records=(replace(snapshot.records[0], abstract_text="forged"),))
    import pca_research_agent.coordinator.scientific_scope as scope_module
    monkeypatch.setattr(scope_module, "validate_native_scientific_request", lambda **kw: changed)
    with pytest.raises(ValueError, match="admitted original abstracts"):
        guard(guard.control.confirmed_boundary(flow.caller.task_id), "pubmed_relevance_proposal", request)
    assert not sdk.calls


def test_snapshot_versions_do_not_accept_each_others_proof_fields(tmp_path):
    from pca_research_agent.runtime.events import RunEventStore, RunStage

    flow, args, _, _, _ = prepared(tmp_path)
    relevance = PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(flow.root))
    result = relevance.prepare(task_id=flow.caller.task_id, **args)
    snapshot = relevance.prepared_snapshot(task_id=flow.caller.task_id, workflow_id=result["model_request"]["task_context"]["workflow_id"])
    events = RunEventStore(flow.root).events(task_id=flow.caller.task_id, workflow_id=snapshot.workflow_id)
    citation_event = next(e for e in events if e.stage is RunStage.CITATION_VERIFIED)
    assert citation_event.payload_sha256 == args["task_literature_admission_artifact"]["sha256"]
    payload = deepcopy(snapshot.to_dict())
    payload["schema_version"] = "2.0.0"
    with pytest.raises(ValueError, match="fields"):
        RelevanceAbstractSnapshot.from_dict(payload)


def test_forged_admission_intent_cannot_enter_native_journal(tmp_path):
    from pca_research_agent.coordinator.models import ControlAction
    from pca_research_agent.coordinator.task_literature_admission import derive_admission

    flow, args, _, _, _ = prepared(tmp_path, bind=False)
    control, task = flow.caller.control, flow.caller.task_id
    proof = derive_admission(
        root=flow.root, task_id=task, confirmation=control.confirmed_boundary(task),
        budget=control.budget(task), network_rows=control.network_calls(task),
        evidence_manifest_id=args["evidence_manifest_id"], citation_verification_id=args["citation_verification_id"],
    )
    proof["eligible_pmids"].append("222")
    request = {"schema_version": "1.0.0", "task_id": task, "evidence_manifest_id": args["evidence_manifest_id"],
               "citation_verification_id": args["citation_verification_id"], "admission": proof}
    ref = control._persist(task, "task_literature_admission", request)
    with control._lock(task, shared=False, create=False):
        state = control._load_state_unlocked(task)
        with pytest.raises(ValueError, match="differs from original"):
            control._append(state, ControlAction.BIND_TASK_LITERATURE_ADMISSION, ref)
        assert control._load_state_unlocked(task).events == state.events


def test_selected_abstracts_cannot_hide_unexpected_ids(tmp_path):
    flow, args, _, _, _ = prepared(tmp_path)
    evidence = EvidenceArtifactStore(flow.root).load_evidence_manifest(task_id=flow.caller.task_id, manifest_id=args["evidence_manifest_id"])
    xml = ET.fromstring(_efetch_xml("111"))
    xml.extend(ET.fromstring(_efetch_xml("999")))
    with pytest.raises(RuntimeError, match="original source universe"):
        _extract_abstract_records(ET.tostring(xml), evidence, eligible_pmids=("111",))
