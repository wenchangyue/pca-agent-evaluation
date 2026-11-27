"""Synthetic client outputs test preparation boundaries, not scientific quality."""
import hashlib
from copy import deepcopy

import pytest
from jsonschema import ValidationError

from pca_research_agent.decomposition.composer import QuestionGraphCompositionError
from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
from pca_research_agent.decomposition.strict_preparation import prepare_strict_research

TEXT = "请检索已发表文献：SPOP 突变是否与前列腺癌根治术后的生化复发相关？"


def candidate():
    fields = ["disease", "disease_stage", "subtype", "specimen_site", "treatment_context", "species_model", "comparator", "clinical_endpoint", "time_origin", "analysis_unit", "data_modality", "biological_compartment"]
    context = {key: {"values": [], "status": "UNRESOLVED", "evidence": []} for key in fields}
    for key, value, span in (
        ("disease", "prostate_cancer", "前列腺癌"),
        ("clinical_endpoint", "BCR", "生化复发"),
        ("treatment_context", "radical_prostatectomy", "根治术"),
    ):
        context[key] = {"values": [value], "status": "EXPLICIT", "evidence": [span]}
    return {"language": "zh", "confidence": 0.8,
            "subjects": [{"input_name": "SPOP", "normalized_name": "SPOP",
                          "subject_type": "gene_or_protein",
                          "identity_status": "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"}],
            "question_types": ["evidence_landscape", "prognosis"], "context": context,
            "desired_outputs": ["literature evidence"], "constraints": [],
            "critical_ambiguities": [], "notes": ["Exposure: SPOP mutation, not expression"]}


class IntentClient:
    def __init__(self, payload=None):
        self.payload = candidate() if payload is None else payload
        self.calls = []

    def extract_research_intent(self, request):
        self.calls.append(request)
        return deepcopy(self.payload)


class GraphClient:
    def __init__(self):
        self.calls = []

    def compose_question_graph(self, request):
        self.calls.append(request)
        by_id = {row["node_id"]: row for row in request["candidate_nodes"]}
        selected = set()
        def include(key):
            if key not in selected:
                selected.add(key)
                for dep in by_id[key]["dependencies"]:
                    include(dep)
        include("single_gene_or_protein__evidence_landscape")
        return {"selected_nodes": [{"node_id": key,
                "question": "Synthetic SPOP mutation/BCR question for " + key,
                "why_included": "Synthetic literature prerequisite",
                "selection_reason": "Synthetic selection"} for key in sorted(selected)]}


@pytest.fixture
def symbols(tmp_path):
    path = tmp_path / "synthetic_hgnc.tsv"
    data = b"hgnc_id\tsymbol\tstatus\nHGNC:11254\tSPOP\tApproved\n"
    path.write_bytes(data)
    return HGNCApprovedSymbols(path, expected_sha256=hashlib.sha256(data).hexdigest())


def test_strict_pipeline_retains_scope_and_no_approval(symbols):
    intent, graph = IntentClient(), GraphClient()
    intent.payload["critical_ambiguities"] = [
        {"field": "comparator", "reason": "Changes comparison", "question": "Which comparison group?"}]
    result = prepare_strict_research(TEXT, intent_client=intent, graph_client=graph, symbols=symbols,
                                    answer_rounds=[{"comparator": ["SPOP wild-type patients"]}])
    assert len(intent.calls) == len(graph.calls) == 1
    assert result["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
    assert result["task_boundary"] is None and not any(result["permissions"].values())
    assert result["scientific_review_required"] is True
    assert len(result["research_question_graph"]["nodes"]) == 4
    context = result["research_intent"]["context"]
    assert context["disease_stage"]["status"] == "UNRESOLVED"
    assert tuple(context["clinical_endpoint"]["values"]) == ("BCR",)
    assert tuple(graph.calls[0]["research_intent"]["context"]["comparator"]["values"]) == ("SPOP wild-type patients",)


def test_model_cannot_self_verify_identity():
    graph = GraphClient()
    result = prepare_strict_research(TEXT, intent_client=IntentClient(), graph_client=graph)
    assert result["status"] == "ENTITY_REFERENCE_REQUIRED" and not graph.calls
    assert result["research_intent"]["subjects"][0]["identity_status"] == "UNVERIFIED"


def test_unanswered_ambiguity_stops_before_composition(symbols):
    payload = candidate()
    payload["critical_ambiguities"] = [{"field": "comparator", "reason": "Changes comparison",
                                       "question": "Which comparison group?"}]
    graph = GraphClient()
    result = prepare_strict_research(TEXT, intent_client=IntentClient(payload), graph_client=graph,
                                    symbols=symbols)
    assert result["status"] == "NEEDS_CLARIFICATION" and not graph.calls


@pytest.mark.parametrize("corruption", ["fabricated", "empty", "schema", "stage"])
def test_invalid_intent_does_not_reach_composition(corruption, symbols):
    payload = candidate()
    if corruption == "fabricated":
        payload["context"]["clinical_endpoint"]["evidence"] = ["invented source"]
    elif corruption == "empty":
        payload["context"]["clinical_endpoint"]["evidence"] = []
    elif corruption == "schema":
        payload["approved"] = True
    else:
        payload["context"]["disease_stage"] = deepcopy(payload["context"]["clinical_endpoint"])
    graph = GraphClient()
    with pytest.raises((ValidationError, QuestionGraphCompositionError)):
        prepare_strict_research(TEXT, intent_client=IntentClient(payload), graph_client=graph,
                                symbols=symbols)
    assert not graph.calls


def test_abandonment_never_composes(symbols):
    graph = GraphClient()
    result = prepare_strict_research(TEXT, intent_client=IntentClient(), graph_client=graph,
                                    symbols=symbols, answer_rounds=[{"abandon": True}])
    assert result["status"] == "RESEARCHER_ABANDONED_DRAFT" and not graph.calls


def test_unknown_dispatch_remains_closed_without_model_calls():
    intent, graph = IntentClient(), GraphClient()
    result = prepare_strict_research("an unclear task", intent_client=intent, graph_client=graph)
    assert result["status"] == "DISPATCH_BLOCKED"
    assert not intent.calls and not graph.calls


def test_explicit_data_analysis_cannot_be_replaced_by_literature():
    text = "请下载 TCGA-PRAD 数据，分析 PTEN 表达与前列腺癌预后的关系。"
    intent, graph = IntentClient(), GraphClient()
    result = prepare_strict_research(text, intent_client=intent, graph_client=graph)
    assert result["status"] == "V01_SCOPE_REVIEW_REQUIRED"
    assert result["requested_text"] == text and result["task_boundary"] is None
    assert not any(result["permissions"].values())
    assert not intent.calls and not graph.calls


def test_candidate_cannot_enter_legacy_confirmation(symbols):
    from pca_research_agent.coordinator.task_boundary_confirmation import (
        validate_confirmation_packet,
    )

    candidate_result = prepare_strict_research(TEXT, intent_client=IntentClient(),
                                             graph_client=GraphClient(), symbols=symbols)
    with pytest.raises(ValueError, match="not ready"):
        validate_confirmation_packet({"schema_version": "1.1.0", "task_id": "synthetic",
                                      "front_door": candidate_result, "model_envelope": {},
                                      "delivery_scope": {}})


@pytest.mark.parametrize("with_reference", [False, True])
def test_literal_gene_label_uses_canonical_playbook_without_self_verification(symbols, with_reference):
    payload = candidate()
    payload["subjects"][0]["subject_type"] = "gene"
    original = deepcopy(payload)
    graph = GraphClient()
    result = prepare_strict_research(TEXT, intent_client=IntentClient(payload), graph_client=graph,
                                    symbols=symbols if with_reference else None)
    assert payload == original
    subject = result["research_intent"]["subjects"][0]
    assert subject["subject_type"] == "gene_or_protein" and subject["input_name"] == "SPOP"
    assert result["research_intent"]["notes"] == tuple(payload["notes"])
    assert not any(result["permissions"].values())
    if with_reference:
        assert result["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
        assert subject["identity_status"] == "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"
        assert len(graph.calls) == 1
    else:
        assert result["status"] == "ENTITY_REFERENCE_REQUIRED" and not graph.calls
        assert subject["identity_status"] == "UNVERIFIED"


@pytest.mark.parametrize("label", ["protein", "variant", "unknown", "基因/基因组变异暴露"])
def test_other_subject_labels_are_not_silently_treated_as_gene(label, symbols):
    payload = candidate()
    payload["subjects"][0]["subject_type"] = label
    graph = GraphClient()
    with pytest.raises(ValidationError):
        prepare_strict_research(TEXT, intent_client=IntentClient(payload), graph_client=graph,
                                symbols=symbols)
    assert not graph.calls


def test_gene_alias_does_not_clear_scientific_ambiguity(symbols):
    payload = candidate()
    payload["subjects"][0]["subject_type"] = "gene"
    payload["critical_ambiguities"] = [{"field": "exposure_definition", "reason": "Mutation definition",
                                       "question": "Which mutation classes?"}]
    graph = GraphClient()
    result = prepare_strict_research(TEXT, intent_client=IntentClient(payload), graph_client=graph,
                                    symbols=symbols)
    assert result["status"] == "NEEDS_CLARIFICATION" and not graph.calls
    assert result["clarification_slots"] == ["exposure_definition"]


def test_exposure_answer_is_preserved_without_overwriting_endpoint_or_modality(symbols):
    payload = candidate()
    payload["subjects"][0]["subject_type"] = "gene"
    payload["critical_ambiguities"] = [{"field": "exposure_definition", "reason": "Mutation definition",
                                       "question": "Which mutation classes?"}]
    answer = {"exposure_definition": ["All reported mutation classes; record each study definition separately"]}
    graph = GraphClient()
    result = prepare_strict_research(TEXT, intent_client=IntentClient(payload), graph_client=graph,
                                    symbols=symbols, answer_rounds=[answer])
    assert result["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
    intent = result["research_intent"]
    assert not intent["critical_ambiguities"]
    assert tuple(intent["context"]["clinical_endpoint"]["values"]) == ("BCR",)
    assert intent["context"]["data_modality"]["status"] == "UNRESOLVED"
    assert intent["notes"][-1].startswith("researcher_exposure_definition: ")
    assert answer["exposure_definition"][0] in intent["notes"][-1]
    assert graph.calls[0]["research_intent"]["notes"] == intent["notes"]
    assert result["answer_transcript"][0]["answers"] == answer
    assert not any(result["permissions"].values())


def test_exposure_answer_cannot_invent_a_pending_slot(symbols):
    with pytest.raises(ValueError, match="pending clarification"):
        prepare_strict_research(TEXT, intent_client=IntentClient(), graph_client=GraphClient(),
            symbols=symbols, answer_rounds=[{"exposure_definition": ["somatic only"]}])


def test_recorded_gene_alias_failure_replays_offline_to_honest_clarification(symbols):
    import json
    from pathlib import Path

    fixture = json.loads((Path(__file__).parents[1] / "fixtures/semantic_gene_alias_20260921.json").read_text())
    graph = GraphClient()
    result = prepare_strict_research(fixture["raw_text"], intent_client=IntentClient(fixture["output"]),
                                    graph_client=graph, symbols=symbols)
    assert result["status"] == "NEEDS_CLARIFICATION" and not graph.calls
    assert result["clarification_slots"] == ["exposure_definition"]
    assert result["research_intent"]["subjects"][0]["identity_status"] == "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"
    assert not any(result["permissions"].values())
