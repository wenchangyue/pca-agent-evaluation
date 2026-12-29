"""Versioned context normalization does not rewrite frozen preparation receipts."""
from copy import deepcopy
from datetime import date

import pytest

from pca_research_agent.coordinator.preparation_scope import (
    preparation_scope,
    preparation_scope_sha256,
)
from pca_research_agent.coordinator.semantic_preparation_entry import prepare_semantic_request
from pca_research_agent.decomposition.preparation_profiles import (
    CLINICAL_ABSTRACT_PROFILE,
    CLINICAL_ABSTRACT_V4,
    CLINICAL_APPLICABILITY_PROFILE,
    CLINICAL_APPLICABILITY_V3,
)
from pca_research_agent.decomposition.strict_preparation import prepare_strict_research
from tests.unit.test_strict_preparation import GraphClient, IntentClient, candidate
from tests.unit.test_strict_preparation import symbols as reference_fixture

symbols = reference_fixture
TEXT = "检索人类患者前列腺癌根治术后 SPOP 突变与生化复发的文献"


def prepare(symbols, values, profile=CLINICAL_ABSTRACT_PROFILE, extra_types=()):
    payload = candidate()
    payload["context"]["species_model"] = {
        "values": values, "status": "EXPLICIT" if values else "UNRESOLVED",
        "evidence": ["人类患者"] if values else []}
    payload["question_types"].extend(extra_types)
    original = deepcopy(payload)
    graph = GraphClient()
    result = prepare_strict_research(TEXT, symbols=symbols, intent_client=IntentClient(payload),
        graph_client=graph, preparation_profile=profile)
    assert payload == original
    return result, graph.calls[0]


@pytest.mark.parametrize("alias", ["人类患者", "人类", "human", "Homo sapiens"])
def test_human_alias_uses_existing_orthology_rule(symbols, alias):
    result, request = prepare(symbols, [alias])
    species = result["research_intent"]["context"]["species_model"]
    assert species["values"] == ("human",)
    assert species["evidence"] == ("人类患者",) and species["status"] == "EXPLICIT"
    identity = next(n for n in request["candidate_nodes"] if n["axis"] == "identity_cross_species")
    assert "orthology_records" not in identity["evidence_needs"]
    assert "orthology_resolution" not in identity["candidate_capability_classes"]
    assert "protein_records" in identity["evidence_needs"]  # no requirement waiver
    assert request["preparation_profile"] == CLINICAL_ABSTRACT_PROFILE
    assert "Nonsignificance" in request["profile_rules"]
    assert result["scientific_review_required"]
    assert not any(result["permissions"].values())


@pytest.mark.parametrize("values,types", [([], ()), (["人类患者", "mouse"], ()),
    (["possibly human"], ()), (["human"], ("cross_species_translation",))])
def test_unknown_mixed_or_cross_species_never_loses_orthology(symbols, values, types):
    _, request = prepare(symbols, values, extra_types=types)
    identity = next(n for n in request["candidate_nodes"] if n["axis"] == "identity_cross_species")
    assert "orthology_records" in identity["evidence_needs"]


def test_legacy_profile_preserves_chinese_context_and_request(symbols):
    result, request = prepare(symbols, ["人类患者"], profile=None)
    assert result["research_intent"]["context"]["species_model"]["values"] == ("人类患者",)
    assert "preparation_profile" not in request and "profile_rules" not in request
    identity = next(n for n in request["candidate_nodes"] if n["axis"] == "identity_cross_species")
    assert "orthology_records" in identity["evidence_needs"]


def test_profile_changes_scope_and_task_identity_not_legacy_default(symbols):
    legacy = preparation_scope(TEXT, symbols=symbols)
    current = preparation_scope(TEXT, symbols=symbols, preparation_profile=CLINICAL_ABSTRACT_PROFILE)
    assert legacy["schema_version"] == "1.1.0" and "preparation_profile" not in legacy
    assert current["schema_version"] == "1.2.0"
    assert preparation_scope_sha256(legacy) != preparation_scope_sha256(current)
    old_packet = prepare_semantic_request(TEXT, symbols=symbols, today=date(2026, 9, 18))
    new_packet = prepare_semantic_request(TEXT, symbols=symbols, today=date(2026, 9, 18),
                                        preparation_profile=CLINICAL_ABSTRACT_PROFILE)
    assert old_packet["model_envelope"]["task_id"] != new_packet["model_envelope"]["task_id"]


def test_unknown_profile_fails_before_model_io(symbols):
    client = IntentClient()
    with pytest.raises(ValueError, match="Unknown semantic preparation profile"):
        prepare_strict_research(TEXT, symbols=symbols, intent_client=client,
                               graph_client=GraphClient(), preparation_profile="invented")
    assert not client.calls


def test_v2_resolves_intake_without_asserting_template_evidence_complete(symbols):
    result, request = prepare(symbols, ["人类患者"], profile=CLINICAL_APPLICABILITY_PROFILE,
                              extra_types=("genomic",))
    graph = result["research_question_graph"]
    assert result["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
    nodes = {n["node_id"]: n for n in graph["nodes"]}
    population = "biomarker_or_outcome__population_endpoint"
    evidence = "single_gene_or_protein__evidence_landscape"
    assert set(nodes) == {population, evidence}
    assert not nodes[population]["dependencies"]
    assert nodes[evidence]["dependencies"] == (population,)
    assert len(graph["edges"]) == 1
    record = request["projection_record"]
    assert len(record["omitted_template_nodes"]) == 2
    assert all(not n["all_original_evidence_fulfilled"] for n in record["omitted_template_nodes"])
    assert any("protein_records" in n["node"]["evidence_needs"] for n in record["omitted_template_nodes"])
    assert record["adapted_skip_rules"][0]["original"] == "Required endpoint or assay information is unavailable."
    assert "missing abstract details remain unknown" in " ".join(nodes[population]["skip_conditions"])
    assert not record["scientific_approval"]
    assert "never as independent cohorts or unique patients" in request["profile_rules"]
    assert nodes[evidence]["allowed_claim_level"] == "EVIDENCE_WEIGHTED_ASSOCIATION"
    assert "verified_literature" in nodes[evidence]["evidence_needs"]


@pytest.mark.parametrize("values,extra", [(["human"], ()), (["human", "mouse"], ("genomic",)),
    ([], ("genomic",)), (["human"], ("genomic", "cross_species_translation"))])
def test_v2_cannot_apply_to_other_scopes(symbols, values, extra):
    with pytest.raises(ValueError, match="requires verified human genomic prognosis scope"):
        prepare(symbols, values, profile=CLINICAL_APPLICABILITY_PROFILE, extra_types=extra)


def test_v4_explains_extra_analysis_type_without_deleting_or_spending(symbols):
    payload = candidate()
    payload["question_types"] = ["biomarker", "genomic", "prognosis", "evidence_landscape", "analysis"]
    payload["context"]["species_model"] = {
        "values": ["human"], "status": "EXPLICIT", "evidence": ["人类患者"]}
    original = deepcopy(payload)
    graph = GraphClient()
    with pytest.raises(ValueError, match=r"unexpected=\['analysis'\]"):
        prepare_strict_research(TEXT, symbols=symbols, intent_client=IntentClient(payload),
            graph_client=graph, preparation_profile=CLINICAL_ABSTRACT_V4)
    assert graph.calls == []
    assert payload == original


def test_v2_model_cannot_reintroduce_resolved_template_node(symbols):
    from pca_research_agent.decomposition.composer import QuestionGraphCompositionError

    payload = candidate()
    payload["question_types"].append("genomic")
    payload["context"]["species_model"] = {"values": ["human"], "status": "INFERRED", "evidence": []}
    class Reintroduce:
        def compose_question_graph(self, request):
            return {"selected_nodes": [{"node_id": "single_gene_or_protein__identity_cross_species",
                "question": "Wrongly reintroduced", "why_included": "Unapproved",
                "selection_reason": "Unapproved"}]}
    with pytest.raises(QuestionGraphCompositionError, match="unknown selected node"):
        prepare_strict_research(TEXT, intent_client=IntentClient(payload), graph_client=Reintroduce(),
                               symbols=symbols, preparation_profile=CLINICAL_APPLICABILITY_PROFILE)


@pytest.mark.parametrize("extra", [("genomic",), ("genomic", "biomarker")])
def test_v3_accepts_only_optional_overlapping_biomarker_type(symbols, extra):
    result, request = prepare(symbols, ["human"], profile=CLINICAL_APPLICABILITY_V3, extra_types=extra)
    assert len(result["research_question_graph"]["nodes"]) == 2
    assert request["projection_record"]["profile"] == CLINICAL_APPLICABILITY_V3


def test_v3_still_rejects_cross_species_scope(symbols):
    with pytest.raises(ValueError, match="requires verified human genomic prognosis scope"):
        prepare(symbols, ["human"], profile=CLINICAL_APPLICABILITY_V3,
                extra_types=("genomic", "biomarker", "cross_species_translation"))


def test_real_overlapping_biomarker_intent_preserves_v2_failure_and_v3_candidate(symbols):
    import json
    from pathlib import Path

    fixture = json.loads((Path(__file__).parents[1] / "fixtures/semantic_biomarker_overlap_20260921.json").read_text())
    assert fixture["evidence_kind"] == "REAL_INTENT_FAILURE_REGRESSION_NOT_SCIENTIFIC_APPROVAL"
    with pytest.raises(ValueError, match="requires verified human genomic prognosis scope"):
        prepare_strict_research(fixture["raw_text"], intent_client=IntentClient(fixture["intent"]),
            graph_client=GraphClient(), symbols=symbols, preparation_profile=CLINICAL_APPLICABILITY_PROFILE)
    result = prepare_strict_research(fixture["raw_text"], intent_client=IntentClient(fixture["intent"]),
        graph_client=GraphClient(), symbols=symbols, preparation_profile=CLINICAL_APPLICABILITY_V3)
    assert result["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
    assert len(result["research_question_graph"]["nodes"]) == 2
    assert result["scientific_review_required"] and not any(result["permissions"].values())


def test_v4_neutral_guidance_preserves_controlled_projection(symbols):
    legacy, prior = prepare(symbols, ["human"], profile=CLINICAL_APPLICABILITY_V3,
                            extra_types=("genomic",))
    current, request = prepare(symbols, ["human"], profile=CLINICAL_ABSTRACT_V4,
                               extra_types=("genomic",))
    assert request["candidate_nodes"] == prior["candidate_nodes"]
    assert current["research_question_graph"] == legacy["research_question_graph"]
    assert "Never use support/opposition" in request["profile_rules"]
    assert "Do not invent a cutoff date" in request["profile_rules"]
    assert "never validated unique patients" in request["profile_rules"]
    assert "Never use support/opposition" not in prior["profile_rules"]
    assert not request["projection_record"]["scientific_approval"]
