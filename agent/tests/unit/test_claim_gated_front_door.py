"""Offline contract checks, not evidence of live semantic/scientific ability."""

import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from pca_research_agent.decomposition.clarification import apply_clarification
from pca_research_agent.decomposition.entity_symbols import HGNCApprovedSymbols
from pca_research_agent.decomposition.front_door import (
    _ResolvedIntent,
    prepare_research,
    save_draft,
)
from pca_research_agent.decomposition.intent import (
    IntentExtractionError,
    StructuredResearchIntentExtractor,
)
from pca_research_agent.decomposition.models import GraphStatus, ResearchSubject
from pca_research_agent.decomposition.prompts import RESEARCH_INTENT_SYSTEM_RULES
from pca_research_agent.decomposition.question_types import QUESTION_TYPES
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.task_boundary import (
    draft_task_boundary,
    validate_task_boundary,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from tests.unit.test_decomposition import _FakeIntentClient, _structured_nepc_payload

ROOT = Path(__file__).resolve().parents[2]
QUESTION = "我们科最近几个 SPOP 突变的病人术后好像复发得特别快，这个现象值得深挖吗？"
ANSWERS = [{"clinical_endpoint": ["BCR"], "comparator": ["SPOP wild-type patients"],
            "research_goal": ["prognostic_association"]}]


def test_vocabulary_matches_registry_schema_and_prompt():
    expected = {q for path in (ROOT / "registry/research_playbooks").glob("*.json")
                for axis in json.loads(path.read_text())["axes"] for q in axis["question_types"]}
    schema = json.loads((ROOT / "schemas/research_intent_candidate.schema.json").read_text())
    assert expected == set(QUESTION_TYPES) == set(schema["properties"]["question_types"]["items"]["enum"])
    assert all(q in RESEARCH_INTENT_SYSTEM_RULES for q in expected)


def test_analysis_request_is_not_silently_replaced_by_literature_boundary():
    question = "下载 TCGA-PRAD 数据，分析 PTEN 表达与生化复发的关系。"
    result = prepare_research(question)
    assert result["status"] == "V01_SCOPE_REVIEW_REQUIRED"
    assert result["requested_text"] == question
    assert result["task_boundary"] is None
    assert not any(result["permissions"].values())
    assert "DatasetPassport" in result["scope_explanation"]
    assert "cannot replace" in result["scope_explanation"]


@pytest.mark.parametrize("word", ["recurrence_predictor", "PROGNOSIS", "", "new_axis"])
def test_unknown_question_type_rejected_by_schema_and_adapter(word):
    payload = _structured_nepc_payload()
    payload["question_types"] = [word]
    schema = json.loads((ROOT / "schemas/research_intent_candidate.schema.json").read_text())
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(payload)
    request = DispatchRequest(raw_text="NEPC characteristics")
    with pytest.raises(IntentExtractionError):
        StructuredResearchIntentExtractor(_FakeIntentClient(payload)).extract(
            request, request.raw_text, Dispatcher().dispatch(request),
        )


def test_three_structured_questions_reach_candidate_without_claiming_identity():
    first = prepare_research(QUESTION)
    assert first["status"] == "NEEDS_CLARIFICATION"
    assert set(first["clarification_slots"]) == {"clinical_endpoint", "comparator", "research_goal"}
    assert first["task_boundary"] is None
    final = prepare_research(QUESTION, answer_rounds=ANSWERS)
    assert final["research_question_graph"]["status"] == "CANDIDATE"
    assert final["status"] == "ENTITY_REFERENCE_REQUIRED"
    assert final["task_boundary"]["status"] == "DRAFT_REQUIRES_RESEARCHER_CONFIRMATION"
    assert final["research_question_graph"]["intent"]["raw_text"] == QUESTION
    assert not any(final["permissions"].values())
    assert final["scientific_review_required"] is True
    assert final["unverified_symbols"] == ["SPOP"]


def test_partial_rounds_and_abandonment():
    partial = prepare_research(QUESTION, answer_rounds=[{"clinical_endpoint": ["BCR"]}])
    assert set(partial["clarification_slots"]) == {"comparator", "research_goal"}
    split = [{k: v} for k, v in ANSWERS[0].items()]
    result = prepare_research(QUESTION, answer_rounds=split)
    assert result["research_question_graph"]["status"] == "CANDIDATE"
    assert len(result["answer_transcript"]) == 3
    assert prepare_research(QUESTION, answer_rounds=[{"abandon": True}])["status"] == (
        "RESEARCHER_ABANDONED_DRAFT"
    )


@pytest.mark.parametrize("rounds", [
    [{"clinical_endpoint": "BCR"}], [{"invented": ["value"]}],
    [{"clinical_endpoint": ["BCR"]}, {"clinical_endpoint": ["OS"]}],
    [{"research_goal": ["public_data_analysis"]}], [{"research_goal": []}],
    [{"abandon": True}, {"clinical_endpoint": ["BCR"]}],
])
def test_malformed_or_overwriting_answers_rejected(rounds):
    with pytest.raises(ValueError):
        prepare_research(QUESTION, answer_rounds=rounds)


def _graph():
    request = DispatchRequest(raw_text="Review the literature on SPOP expression in prostate cancer.")
    dispatch = Dispatcher().dispatch(request)
    initial = ScientificDecomposer().decompose(request, dispatch)
    clarified = apply_clarification(
        initial.intent, {"research_goal": ["evidence_landscape"]},
        expected_intent_id=initial.intent.intent_id,
    )
    return ScientificDecomposer(intent_extractor=_ResolvedIntent(clarified)).decompose(
        request, dispatch,
    )


def test_stale_clarification_refused():
    with pytest.raises(ValueError, match="Stale"):
        apply_clarification(_graph().intent, {"clinical_endpoint": ["BCR"]},
                            expected_intent_id="wrong")


def test_boundary_uses_registry_claims_and_rejects_forgery():
    graph = _graph()
    assert graph.status is GraphStatus.CANDIDATE
    boundary = draft_task_boundary(graph)
    schema = ROOT / "schemas/task_boundary_draft.schema.json"
    validate_task_boundary(boundary, graph, schema_path=schema)
    boundary["claim_ceilings"][0]["allowed_claim_level"] = "CAUSAL_PROOF"
    with pytest.raises(ValueError):
        validate_task_boundary(boundary, graph, schema_path=schema)
    node = replace(graph.nodes[0], allowed_claim_level="CAUSAL_PROOF")
    with pytest.raises(ValueError, match="Registry"):
        draft_task_boundary(replace(graph, nodes=(node, *graph.nodes[1:])))


@pytest.mark.parametrize("field,value", [
    ("retmax", 21), ("maximum_unbounded_total_count", 21), ("max_records", 21),
])
def test_boundary_retrieval_limits_fail_closed(field, value):
    graph = _graph()
    boundary = draft_task_boundary(graph)
    boundary["retrieval_limits"][field] = value
    with pytest.raises(ValidationError):
        validate_task_boundary(boundary, graph,
                               schema_path=ROOT / "schemas/task_boundary_draft.schema.json")


def test_hgnc_pinned_synthetic_parser_fixture(tmp_path):
    # Invented test symbol/id exercise parsing only, not an authentic HGNC release.
    path = tmp_path / "synthetic.tsv"
    path.write_text("hgnc_id\tsymbol\tstatus\nHGNC:999999999\tTESTGENE\tApproved\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    catalog = HGNCApprovedSymbols(path, expected_sha256=digest)
    subject = ResearchSubject("TESTGENE", "gene_or_protein", "LLM_RENAME")
    verified = catalog.normalize(subject)
    assert verified.normalized_name == "TESTGENE"
    assert verified.identity_status == "VERIFIED_IN_PINNED_HGNC_SNAPSHOT"
    assert catalog.normalize(replace(subject, input_name="UNKNOWN")).identity_status == "UNVERIFIED"
    assert catalog.normalize(replace(subject, input_name="testgene")).identity_status == "UNVERIFIED"
    prepared = prepare_research(QUESTION.replace("SPOP", "TESTGENE"),
                                answer_rounds=ANSWERS, symbols=catalog)
    assert prepared["status"] == "AWAITING_TASK_BOUNDARY_CONFIRMATION"
    assert not any(prepared["permissions"].values())
    with pytest.raises(ValueError, match="hash"):
        HGNCApprovedSymbols(path, expected_sha256="0" * 64)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0, True])
def test_boundary_invalid_cost_is_rejected(value):
    with pytest.raises(ValueError):
        draft_task_boundary(_graph(), cost_ceiling_usd=value)


def test_draft_replay_is_private_and_immutable(tmp_path):
    result = prepare_research(QUESTION, answer_rounds=ANSWERS)
    root = tmp_path / "drafts"
    path = save_draft(root, result)
    assert path.stat().st_mode & 0o777 == 0o600
    assert save_draft(root, result) == path
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="integrity"):
        save_draft(root, result)


def test_cli_research_is_offline_clarification():
    process = subprocess.run([sys.executable, "-m", "pca_research_agent", "research", QUESTION],
                             cwd=ROOT, text=True, capture_output=True, check=False)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["status"] == "NEEDS_CLARIFICATION"
    assert not any(result["permissions"].values())
