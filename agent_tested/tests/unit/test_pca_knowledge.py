"""Domain retrieval and its effect on the existing host planning entry."""
import copy
import json
from importlib.resources import files

from pca_research_agent.decomposition.knowledge import knowledge_for_intent
from pca_research_agent.decomposition.models import (
    ContextValue,
    DecompositionSource,
    InformationStatus,
    ProstateCancerContext,
    ResearchIntent,
    ResearchSubject,
)
from pca_research_agent.decomposition.playbooks import PlaybookRegistry
from pca_research_agent.host_bridge import CodexHostBridge
from tests.unit.test_unified_intake import CASES, assessment, prepare


def intent(types=("expression",), **context):
    return ResearchIntent(
        schema_version="1", intent_id="test", raw_text="PCa", normalized_text="PCa",
        language="en", source=DecompositionSource.STRUCTURED_MODEL, confidence=0.9,
        task_mode="BROAD_RESEARCH", subjects=(ResearchSubject("AR", "gene_or_protein", "AR"),),
        question_types=types, context=ProstateCancerContext(
            disease=ContextValue(("prostate_cancer",), InformationStatus.EXPLICIT),
            **{k: ContextValue((v,), InformationStatus.EXPLICIT) for k, v in context.items()},
        ),
    )


def ids(pack):
    return {c["id"] for c in pack["cards"]}


def test_selective_context_and_source_retrieval():
    baseline = knowledge_for_intent(intent())
    assert ids(baseline) == {"disease_state"}
    assert "organoid_pairs" not in baseline["sources"]
    assert "endpoint_identity" in ids(knowledge_for_intent(intent(("prognosis",))))
    assert "treatment_timing" in ids(knowledge_for_intent(intent(treatment_context="ADT")))
    for model in ("mouse", "cell_line", "organoid", "pdx"):
        assert "model_translation" in ids(knowledge_for_intent(intent(species_model=model)))
    assert "model_translation" not in ids(knowledge_for_intent(intent(species_model="human")))
    assert "specimen_and_unit" in ids(knowledge_for_intent(intent(specimen_site="bone")))


def test_all_cards_have_auditable_sources_and_policy_boundaries():
    catalog = json.loads(files("pca_research_agent.decomposition").joinpath("pca_knowledge.json").read_text())
    axes = {axis.axis_id for playbook in PlaybookRegistry().all() for axis in playbook.axes}
    assert len({c["id"] for c in catalog["cards"]}) == len(catalog["cards"])
    for card in catalog["cards"]:
        assert card["source_ids"] and card["axes"] and card["refresh_when"]
        assert set(card["axes"]) <= axes
        assert card["rule_basis"].startswith("PROJECT_")
        for source_id in card["source_ids"]:
            source = catalog["sources"][source_id]
            assert source["url"].startswith("https://")
            assert source["locator"] and source["support"]
            assert source["publication_status"] == "NOT_CHECKED"


def test_knowledge_changes_guided_branch_choice_without_changing_subject(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    case = copy.deepcopy(CASES[0])
    case["text"] = "Plan AR expression in prostate cancer and its association with BCR after prostatectomy."
    source = assessment(case)
    source["scope_evidence"] = source["purpose_evidence"] = [case["text"]]
    source["subject_anchors"] = {"AR": ["AR"]}
    base = case["research_intent"]
    base["question_types"] = ["expression"]
    first = prepare(bridge, case, base, source)
    corrected = copy.deepcopy(base)
    corrected["question_types"] = ["expression", "prognosis"]
    corrected["context"]["clinical_endpoint"] = {
        "values": ["BCR"], "status": "EXPLICIT", "evidence": ["BCR"],
    }
    second = prepare(bridge, case, corrected, source)
    assert "endpoint_identity" not in ids(first["domain_knowledge"])
    assert "endpoint_identity" in ids(second["domain_knowledge"])
    guided = [n for n in second["candidate_nodes"] if "endpoint_identity" in n["domain_guidance_ids"]]
    chosen = next(n for n in guided if n["axis"] == "clinical_association")
    result = bridge.research_task_intake(
        case["text"], second["validated_intent"], [{
            "node_id": chosen["node_id"],
            "question": "How is AR associated with BCR after prostatectomy?",
            "why_included": "endpoint_identity: preserve BCR rather than substitute OS.",
            "selection_reason": "Keep event definition and time origin explicit before later analysis.",
        }], source_assessment=source,
        expected_intent_id=second["validated_intent"]["intent_id"],
    )
    assert result["status"] == "HANDOFF_READY"
    assert result["validated_intent"]["subjects"] == first["validated_intent"]["subjects"]
    assert chosen["node_id"] in {n["node_id"] for n in result["branches"]}
    assert result["domain_knowledge"]["content_sha256"] == second["domain_knowledge"]["content_sha256"]
    assert not any(result["permissions"].values())
    assert list(tmp_path.iterdir()) == []
