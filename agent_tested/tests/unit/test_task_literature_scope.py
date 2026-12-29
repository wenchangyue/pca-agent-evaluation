"""Offline scope and one-time confirmation tests; no scientific permission."""

from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.capabilities.models import CapabilityMaturity
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.coordinator.task_boundary_confirmation import (
    envelope_from_packet,
    packet_sha256,
    prepare_confirmation_packet,
    validate_confirmation_packet,
)
from pca_research_agent.planning.task_literature_scope import draft_literature_scope
from tests.unit.test_task_boundary_confirmation import setup


@pytest.fixture
def graph(tmp_path):
    _, packet, _ = setup(tmp_path)
    return packet["front_door"]["research_question_graph"]


def test_complete_original_scope_retained_without_completion(graph):
    before = deepcopy(graph)
    scope = draft_literature_scope(graph)
    assert graph == before
    assert len(scope["original_question_scope"]) == len(graph["nodes"])
    assert scope["requested_class_count"] == sum(len(n["candidate_capability_classes"]) for n in graph["nodes"])
    assert scope["matched_requested_class_count"] < scope["requested_class_count"]
    assert len(scope["capability_scope"]) == 4
    assert all(n["original_question_completed"] is False for n in scope["original_question_scope"])
    assert scope["execution_authorized"] is scope["report_authorized"] is scope["full_scope_claim"] is False
    assert len(scope["original_dependency_obligations"]) == len(graph["edges"])
    assert all(e["status"] == "UNSATISFIED_NOT_WAIVED" for e in scope["original_dependency_obligations"])
    retained = {n["question_node_id"]: n for n in scope["original_question_scope"]}
    for node in graph["nodes"]:
        row = retained[node["node_id"]]
        assert row["allowed_claim_level"] == node["allowed_claim_level"]
        assert row["original_dependencies"] == node["dependencies"]
        assert set(row["matched_requested_classes"]) | {r["capability_class"] for r in row["unfulfilled_requested_classes"]} == set(node["candidate_capability_classes"])


def test_explicit_screening_preserves_original_obligations_and_legacy_scope(graph):
    before = deepcopy(graph)
    legacy = draft_literature_scope(graph)
    current = draft_literature_scope(graph, explicit_screening=True)
    assert graph == before and draft_literature_scope(graph) == legacy
    assert "screening_questions" not in legacy
    assert current["original_question_scope"] == legacy["original_question_scope"]
    assert current["original_dependency_obligations"] == legacy["original_dependency_obligations"]
    assert len(current["screening_questions"]) == len(current["included_literature_nodes"])
    for row in current["screening_questions"]:
        assert row["original_question"] in row["question"]
        assert row["question"] != row["original_question"]
        assert row["claim_level"] == "DESCRIPTIVE_SOURCE_CLASSIFICATION"
        assert not row["original_dependencies_waived"] and not row["original_question_completed"]


@pytest.mark.parametrize("mutation", ["duplicate_node", "unknown_dependency", "self_dependency", "duplicate_dependency", "missing_edge", "duplicate_edge", "cycle", "duplicate_class", "not_candidate"])
def test_invalid_graph_is_not_a_scope_candidate(graph, mutation):
    nodes = graph["nodes"]
    if mutation == "duplicate_node":
        nodes.append(deepcopy(nodes[0]))
    elif mutation == "unknown_dependency":
        nodes[0]["dependencies"].append("absent")
    elif mutation == "self_dependency":
        nodes[0]["dependencies"].append(nodes[0]["node_id"])
    elif mutation == "duplicate_dependency":
        node = next(n for n in nodes if n["dependencies"])
        node["dependencies"].append(node["dependencies"][0])
    elif mutation == "missing_edge":
        graph["edges"].pop()
    elif mutation == "duplicate_edge":
        graph["edges"].append(deepcopy(graph["edges"][0]))
    elif mutation == "cycle":
        for i, node in enumerate(nodes):
            node["dependencies"] = [nodes[(i + 1) % len(nodes)]["node_id"]]
        graph["edges"] = [{"source": n["dependencies"][0], "target": n["node_id"], "relation": "DEPENDS_ON"} for n in nodes]
    elif mutation == "duplicate_class":
        nodes[0]["candidate_capability_classes"] *= 2
    else:
        graph["status"] = "NEEDS_CLARIFICATION"
    with pytest.raises(ValueError):
        draft_literature_scope(graph)


@pytest.mark.parametrize("maturity", [CapabilityMaturity.UNAVAILABLE, CapabilityMaturity.DEPRECATED])
def test_nonexecuting_capability_not_offered(graph, maturity):
    registry = CapabilityRegistry()
    original = registry.capabilities
    registry.capabilities = lambda: tuple(replace(d, maturity=maturity) if d.capability_id == "pca.evidence.pubmed_search" else d for d in original())
    with pytest.raises(ValueError, match="not executable"):
        draft_literature_scope(graph, registry=registry)


def test_exact_version_required(graph):
    registry = CapabilityRegistry()
    original = registry.capabilities
    registry.capabilities = lambda: tuple(d for d in original() if d.capability_id != "pca.evidence.pubmed_search")
    with pytest.raises(ValueError, match="absent"):
        draft_literature_scope(graph, registry=registry)


def test_scope_output_does_not_alias_mutable_input(graph):
    scope = draft_literature_scope(graph)
    row = next(n for n in scope["original_question_scope"] if n["original_dependencies"])
    row["original_dependencies"].clear()
    source = next(n for n in graph["nodes"] if n["node_id"] == row["question_node_id"])
    assert source["dependencies"]


def test_versioned_boundary_roundtrip_retains_scope_and_one_decision(tmp_path):
    store, packet, symbols = setup(tmp_path)
    assert packet["schema_version"] == "1.1.0"
    assert packet["delivery_scope"]["full_scope_claim"] is False
    confirmed = store.confirm_task_boundary(
        "boundary-test", packet, expected_sha256=packet_sha256(packet),
        researcher_id="synthetic-test-operator", symbols=symbols,
    )
    assert store.confirmed_boundary("boundary-test") == confirmed
    assert confirmed["packet"]["delivery_scope"] == packet["delivery_scope"]
    assert confirmed["report_authorized"] is False
    with store.read_state("boundary-test") as state:
        assert len(state.events) == 3


@pytest.mark.parametrize("mutation", ["omit_scope", "drop_question", "waive_dependency", "raise_coverage", "change_version", "change_descriptor", "claim_report", "change_policy"])
def test_scope_cannot_be_rewritten_before_confirmation(tmp_path, mutation):
    _, packet, _ = setup(tmp_path)
    scope = packet["delivery_scope"]
    if mutation == "omit_scope":
        del packet["delivery_scope"]
    elif mutation == "drop_question":
        scope["original_question_scope"].pop()
    elif mutation == "waive_dependency":
        scope["original_dependency_obligations"][0]["status"] = "SATISFIED"
    elif mutation == "raise_coverage":
        scope["matched_requested_class_count"] = scope["requested_class_count"]
    elif mutation == "change_version":
        scope["capability_scope"][0]["capability_version"] = "999.0.0"
    elif mutation == "change_descriptor":
        scope["capability_scope"][0]["descriptor_sha256"] = "0" * 64
    elif mutation == "claim_report":
        scope["report_authorized"] = True
    else:
        scope["selection_policy_registry_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        validate_confirmation_packet(packet)


def test_historical_packet_retains_exact_v1_contract(tmp_path):
    store, current, symbols = setup(tmp_path)
    historical = prepare_confirmation_packet(
        current["front_door"], envelope_from_packet(current), symbols=symbols,
        schema_version="1.0.0",
    )
    assert "delivery_scope" not in historical
    validate_confirmation_packet(historical)
    record = store.confirm_task_boundary(
        "boundary-test", historical, expected_sha256=packet_sha256(historical),
        researcher_id="synthetic-test-operator", symbols=symbols,
    )
    assert store.confirmed_boundary("boundary-test") == record
    assert record["packet"]["schema_version"] == "1.0.0"
    with pytest.raises(ValueError, match="different boundary"):
        store.confirm_task_boundary(
            "boundary-test", current, expected_sha256=packet_sha256(current),
            researcher_id="synthetic-test-operator", symbols=symbols,
        )
