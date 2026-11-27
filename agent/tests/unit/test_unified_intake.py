"""Offline intake contracts and source-bound counterexamples; no model calls."""
import asyncio
import copy
import hashlib
import json
from pathlib import Path

import pytest

from pca_research_agent.host_bridge import CodexHostBridge

FIXTURE = Path(__file__).parents[1] / "fixtures/unified_intake_cases.json"
CASES = json.loads(FIXTURE.read_text())["cases"]
SOURCES = json.loads(FIXTURE.with_name("unified_intake_source_assessments.json").read_text())


def assessment(case):
    source = copy.deepcopy(SOURCES[case["id"]])
    source["input_sha256"] = hashlib.sha256(case["text"].encode()).hexdigest()
    if source["purpose"] in {"ANALYSIS", "MIXED", "LITERATURE"}:
        source["requested_action"] = {
            "contract_version": "requested_action.v1",
            "input_sha256": source["input_sha256"],
            "requested_action": source["purpose"],
            "evidence_spans": source["purpose_evidence"],
            "confidence": 0.9, "rationale": ["Synthetic declared action fixture"],
        }
    return source


def prepare(bridge, case, intent=None, source=None):
    return bridge.research_task_intake(
        case["text"], intent if intent is not None else case["research_intent"],
        source_assessment=source if source is not None else assessment(case),
    )


def complete(bridge, case):
    source = assessment(case)
    staged = prepare(bridge, case, source=source)
    if staged["status"] != "HOST_SELECTION_REQUIRED":
        return staged
    return bridge.research_task_intake(
        case["text"], staged["validated_intent"], case["selected_nodes"],
        source_assessment=source,
        expected_intent_id=staged["validated_intent"]["intent_id"],
    )


def test_fixture_content_hash_is_fixed():
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == (
        "d3beff80d905fdf44e150c2a96dfc53efc86a3964e5717a8fb39fc2dd02ff1b9"
    )
    assert len(CASES) == 10


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["id"])
def test_original_ten_cases_with_source_assessments(case):
    result = complete(CodexHostBridge(), case)
    expected = case["expected"]
    assert result["original_question"] == case["text"]
    for key in ("status", "handoff_kind", "permissions"):
        assert result[key] == expected[key]
    assert set(result["missing_dependencies"]) == set(expected["missing_dependencies"])
    assert {a["field"] for a in result["clarifications"]} == set(expected["clarification_fields"])
    branches = {node["node_id"] for node in result["branches"]}
    assert branches == set(expected["branch_ids"])
    assert not branches.intersection(expected["forbidden_branch_ids"])
    if case["id"] != "clinical":
        assert result["validated_intent"]["subjects"] == tuple(case["research_intent"]["subjects"])
        assert result["expected_outputs"] == case["research_intent"]["desired_outputs"]
        assert result["execution_constraints"] == case["research_intent"]["constraints"]
    if expected["status"] == "HANDOFF_READY":
        assert result["question_graph"]["source"] == "STRUCTURED_MODEL"
        assert result["question_graph"]["requires_scientific_review"] is True
        assert result["capability_requirements"]


def test_single_field_correction_changes_playbook_candidates():
    bridge = CodexHostBridge()
    case = copy.deepcopy(CASES[0])
    case["text"] = "Study AR in prostate cancer."
    source = assessment(case)
    source["scope_evidence"] = source["purpose_evidence"] = [case["text"]]
    source["subject_anchors"] = {"AR": ["AR"]}
    intent = case["research_intent"]
    first = prepare(bridge, case, intent, source)
    corrected = copy.deepcopy(intent)
    corrected["question_types"] = ["expression", "prognosis"]
    second = prepare(bridge, case, corrected, source)
    assert first["validated_intent"]["subjects"] == second["validated_intent"]["subjects"]
    assert first["validated_intent"]["context"] == second["validated_intent"]["context"]
    before = {n["node_id"] for n in first["candidate_nodes"]}
    after = {n["node_id"] for n in second["candidate_nodes"]}
    assert "biomarker_or_outcome__intended_use" in after - before


def test_multiple_clarifications_and_stale_context():
    bridge = CodexHostBridge()
    case = CASES[8]
    intent = copy.deepcopy(case["research_intent"])
    intent["critical_ambiguities"].append({
        "field": "disease_stage", "reason": "Stage changes eligibility.",
        "question": "Which disease stage?",
    })
    initial = prepare(bridge, case, intent)
    first = bridge.research_task_intake(
        case["text"], initial["validated_intent"], source_assessment=assessment(case),
        clarification_answers={"clinical_endpoint": ["BCR"]},
        expected_intent_id=initial["validated_intent"]["intent_id"],
    )
    assert [a["field"] for a in first["clarifications"]] == ["disease_stage"]
    with pytest.raises(ValueError, match="Stale"):
        bridge.research_task_intake(
            case["text"], first["validated_intent"], source_assessment=assessment(case),
            clarification_answers={"disease_stage": ["localized"]},
            expected_intent_id=initial["validated_intent"]["intent_id"],
        )
    second = bridge.research_task_intake(
        case["text"], first["validated_intent"], source_assessment=assessment(case),
        clarification_answers={"disease_stage": ["localized"]},
        expected_intent_id=first["validated_intent"]["intent_id"],
    )
    assert second["status"] == "HOST_SELECTION_REQUIRED"
    assert second["validated_intent"]["context"]["clinical_endpoint"]["values"] == ("BCR",)
    assert not any(second["permissions"].values())


def test_invalid_host_fields_and_unknown_nodes():
    bridge = CodexHostBridge()
    case = CASES[0]
    invalid = copy.deepcopy(case["research_intent"])
    invalid["confidence"] = 4.2
    with pytest.raises(ValueError, match="confidence"):
        prepare(bridge, case, invalid)
    prepared = prepare(bridge, case)
    invalid_nodes = copy.deepcopy(case["selected_nodes"])
    invalid_nodes[0]["node_id"] = "invented_analysis_authorized"
    with pytest.raises(ValueError, match="outside retrieved playbooks"):
        bridge.research_task_intake(
            case["text"], prepared["validated_intent"], invalid_nodes,
            source_assessment=assessment(case),
            expected_intent_id=prepared["validated_intent"]["intent_id"],
        )
    prohibited = CASES[9]
    invalid = copy.deepcopy(prohibited["research_intent"])
    invalid["constraints"] = []
    with pytest.raises(ValueError, match="omitted explicit execution constraints"):
        prepare(bridge, prohibited, invalid)


def test_goal_clarification_preserves_all_requested_purposes():
    bridge = CodexHostBridge()
    case = copy.deepcopy(CASES[0])
    intent = case["research_intent"]
    intent["question_types"] = ["expression", "mechanism"]
    intent["critical_ambiguities"] = [{
        "field": "research_goal", "question": "Which additional goal?",
        "reason": "The researcher requested clarification of the additional goal.",
    }]
    initial = prepare(bridge, case, intent)
    result = bridge.research_task_intake(
        case["text"], initial["validated_intent"], source_assessment=assessment(case),
        clarification_answers={"research_goal": ["prognostic_association"]},
        expected_intent_id=initial["validated_intent"]["intent_id"],
    )
    assert result["status"] == "HOST_SELECTION_REQUIRED"
    assert set(result["validated_intent"]["question_types"]) == {
        "expression", "mechanism", "prognosis", "evidence_landscape",
    }
    assert result["expected_outputs"] == initial["expected_outputs"]
    assert not any(result["permissions"].values())


def test_mcp_is_registered_and_delegates(monkeypatch):
    from pca_research_agent import mcp_server

    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert "execute_task_recipe" in {tool.name for tool in tools}
    intake = next(tool for tool in tools if tool.name == "research_task_intake")
    assert "source_assessment" in intake.inputSchema["properties"]
    seen = []
    def capture(*args, **kwargs):
        seen.append((args, kwargs))
        return {"status": "delegated"}
    monkeypatch.setattr(mcp_server.bridge, "research_task_intake", capture)
    assert mcp_server.research_task_intake("question", source_assessment={"x": 1}) == {"status": "delegated"}
    assert seen[0][1]["source_assessment"] == {"x": 1}


def test_no_runtime_mutation(tmp_path):
    sentinel = tmp_path / "historical_artifact.json"
    sentinel.write_text('{"historical": true}')
    before = sentinel.read_bytes()
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    for case in CASES:
        complete(bridge, case)
    assert list(tmp_path.iterdir()) == [sentinel]
    assert sentinel.read_bytes() == before


@pytest.mark.parametrize("question_endpoint,intent_endpoint", [
    ("overall survival", "PFS"), ("OS", "PFS"),
    ("progression-free survival", "OS"), ("disease-free survival", "BCR"),
    ("biochemical recurrence", "DFS"),
])
def test_endpoint_question_intent_mismatch(question_endpoint, intent_endpoint):
    case = copy.deepcopy(CASES[0])
    case["text"] = f"Study AR and {question_endpoint} in prostate cancer."
    case["research_intent"]["context"]["clinical_endpoint"] = {
        "values": [intent_endpoint], "status": "EXPLICIT", "evidence": [case["text"]]}
    source = assessment(case)
    source["scope_evidence"] = source["purpose_evidence"] = [case["text"]]
    source["subject_anchors"] = {"AR": ["AR"]}
    if "requested_action" in source:
        source["requested_action"]["evidence_spans"] = [case["text"]]
    result = prepare(CodexHostBridge(), case, source=source)
    assert result["status"] == "HOST_REPAIR"
    assert "clinical_endpoint mismatch" in result["repair_reason"]
    assert intent_endpoint in result["repair_reason"]


@pytest.mark.parametrize("values,text", [
    (["OS"], "overall survival"), (["PFS"], "progression-free survival"),
    (["BCR"], "BCRFS"), (["OS", "PFS"], "OS and PFS"),
    (["OS"], "survival"), (["unknown"], "overall survival"),
    (["OS"], "POST treatment"),
])
def test_endpoint_vocabulary_no_guesses(values, text):
    from pca_research_agent.decomposition.intake_grounding import endpoint_mismatch
    assert endpoint_mismatch(values, text) is None
