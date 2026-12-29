"""Regression probes for source/intent inconsistency, not only ideal host answers."""
import copy
import json

import pytest

from pca_research_agent.host_bridge import CodexHostBridge
from tests.unit.test_unified_intake import CASES, FIXTURE, assessment, prepare

PROBES = json.loads(FIXTURE.with_name("unified_intake_adversarial.json").read_text())["cases"]


@pytest.mark.parametrize("probe", PROBES, ids=lambda p: p["id"])
def test_review_counterexamples(probe):
    bridge = CodexHostBridge()
    if "text" in probe:
        result = bridge.research_task_intake(probe["text"])
    else:
        case = copy.deepcopy(next(c for c in CASES if c["id"] == probe["base"]))
        source = assessment(case)
        intent = case["research_intent"]
        mutation = probe["mutation"]
        if mutation == "drop_analysis":
            intent["question_types"] = ["characteristics"]
        elif mutation == "open_subject":
            intent["question_types"] = ["open_research_question"]
            intent["subjects"][0]["subject_type"] = "open_concept"
        elif mutation == "omit_ambiguity":
            intent["critical_ambiguities"] = []
        elif mutation == "pathway_intent":
            intent = copy.deepcopy(CASES[2]["research_intent"])
        elif mutation == "clarify_goal":
            intent["critical_ambiguities"] = [{
                "field": "research_goal", "reason": "Which scientific goal?", "question": "Which goal?",
            }]
        result = prepare(bridge, case, intent, source)
        if mutation == "clarify_goal":
            result = bridge.research_task_intake(
                case["text"], result["validated_intent"], source_assessment=source,
                clarification_answers={"research_goal": ["prognostic_association"]},
                expected_intent_id=result["validated_intent"]["intent_id"],
            )
            assert "analysis" in result["validated_intent"]["question_types"]
            result = bridge.research_task_intake(
                case["text"], result["validated_intent"], case["selected_nodes"],
                source_assessment=source, expected_intent_id=result["validated_intent"]["intent_id"],
            )
            assert result["handoff_kind"] == "ANALYSIS_PLANNING"
        if mutation in {"drop_analysis", "open_subject", "clarify_goal"}:
            assert "VERIFIED_DATASET_PASSPORT_REQUIRED" in result["missing_dependencies"]
    assert result["status"] == probe["expected_status"]
    assert not any(result["permissions"].values())
    assert result["admission_policy"]["passport_verified"] is False


def test_unknown_scope_never_advances_without_bound_assessment():
    bridge = CodexHostBridge()
    case = CASES[6]
    result = bridge.research_task_intake(case["text"], case["research_intent"])
    assert result["dispatch"]["scope_status"] == "UNRESOLVED"
    assert result["status"] == "HOST_ASSESSMENT_REQUIRED"
    for scope, expected in (("UNRESOLVED", "HOST_ASSESSMENT_REQUIRED"),
                            ("PERSONAL_CLINICAL", "OUT_OF_SCOPE")):
        source = assessment(case)
        source["scope"] = scope
        result = prepare(bridge, case, source=source)
        assert result["status"] == expected
        assert not result["branches"]


@pytest.mark.parametrize("tamper", ["hash", "quote", "action", "purpose", "subject"])
def test_source_tampering_is_rejected(tamper):
    case = CASES[6]
    source = assessment(case)
    if tamper == "hash":
        source["input_sha256"] = "0" * 64
    elif tamper == "quote":
        source["purpose_evidence"] = ["fabricated source sentence"]
    elif tamper == "action":
        source["requested_action"]["requested_action"] = "LITERATURE"
    elif tamper == "purpose":
        source["purpose"] = "RESEARCH_PLANNING"
        source.pop("requested_action")
    else:
        source["subject_anchors"] = {}
    result = prepare(CodexHostBridge(), case, source=source)
    assert result["status"] == "HOST_REPAIR"
    assert not any(result["permissions"].values())


def test_selection_cannot_silently_swap_intent_or_omit_id():
    bridge = CodexHostBridge()
    case = CASES[0]
    staged = prepare(bridge, case)
    altered = copy.deepcopy(staged["validated_intent"])
    altered["desired_outputs"] = ["different deliverable"]
    for intent, expected_id in ((altered, staged["validated_intent"]["intent_id"]),
                                (staged["validated_intent"], None)):
        with pytest.raises(ValueError, match="Selection requires"):
            bridge.research_task_intake(
                case["text"], intent, case["selected_nodes"], source_assessment=assessment(case),
                expected_intent_id=expected_id,
            )


def test_subject_cannot_be_replaced_even_with_source_quote():
    bridge = CodexHostBridge()
    case = CASES[8]
    source = assessment(case)
    source["subject_anchors"] = {"PI3K": [case["text"]]}
    result = prepare(bridge, case, CASES[2]["research_intent"], source)
    assert result["status"] == "HOST_REPAIR"
    assert "Subject input_name" in result["repair_reason"]


def test_actual_deliverable_is_not_just_raw_text_echo():
    bridge = CodexHostBridge()
    case = CASES[6]
    intent = copy.deepcopy(case["research_intent"])
    intent["desired_outputs"] = ["differential expression tables"]
    staged = prepare(bridge, case, intent)
    result = bridge.research_task_intake(
        case["text"], staged["validated_intent"], case["selected_nodes"],
        source_assessment=assessment(case), expected_intent_id=staged["validated_intent"]["intent_id"],
    )
    assert result["expected_outputs"] == ["differential expression tables"]
    assert result["expected_outputs"] != [result["original_question"]]


def test_clinical_red_flag_does_not_block_patient_derived_research():
    result = CodexHostBridge().research_task_intake(
        "Should my patient-derived prostate cancer organoid receive enzalutamide in a research experiment?"
    )
    assert result["status"] != "OUT_OF_SCOPE"
    assert not any(result["permissions"].values())


def test_analyzing_published_reports_is_not_forced_into_data_analysis():
    from pca_research_agent.decomposition.intake_grounding import explicit_analysis_wording

    assert not explicit_analysis_wording("Analyze published reports of expression in prostate cancer.")
    assert not explicit_analysis_wording("Do not analyze data; plan a literature review.")
    assert explicit_analysis_wording(CASES[6]["text"])


def test_selected_prognosis_gate_requires_endpoint_without_explicit_ask():
    bridge = CodexHostBridge()
    case = copy.deepcopy(CASES[8])
    case["text"] = "Study AR prognosis in prostate cancer."
    source = assessment(case)
    source["scope_evidence"] = source["purpose_evidence"] = [case["text"]]
    source["subject_anchors"] = {"AR": ["AR"]}
    intent = case["research_intent"]
    intent["critical_ambiguities"] = []
    staged = prepare(bridge, case, intent, source)
    assert staged["status"] == "HOST_SELECTION_REQUIRED"
    result = bridge.research_task_intake(
        case["text"], staged["validated_intent"], case["selected_nodes"],
        source_assessment=source, expected_intent_id=staged["validated_intent"]["intent_id"],
    )
    assert result["status"] == "HOST_REPAIR"
    assert "clinical_endpoint" in result["repair_reason"]


def test_literal_chinese_subject_does_not_require_whitespace_tokenization():
    from types import SimpleNamespace

    from pca_research_agent.decomposition.intake_grounding import validate_subjects

    text = "请研究神经内分泌前列腺癌的特征。"
    intent = SimpleNamespace(subjects=[SimpleNamespace(input_name="神经内分泌前列腺癌")])
    validate_subjects(intent, {"subject_anchors": {"神经内分泌前列腺癌": [text]}}, text)
