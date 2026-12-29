"""Synthetic branch tests; no scientific claim or live authorization."""

from dataclasses import replace

import pytest

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.coordinator.route_a import assess_route_a
from pca_research_agent.decomposition.models import (
    GraphStatus,
    QuestionGraphEdge,
    ResearchSubject,
)
from pca_research_agent.evidence.runtime_registry import EvidenceRuntimeRegistry
from pca_research_agent.review.service import ScientificReviewer
from tests.fixtures.non_recipe_registry import non_recipe_registries
from tests.unit.test_evidence_entry import _nepc_inputs, _ReviewClient


def _inputs():
    # Deliberately synthetic mixed graph backed by real Registry descriptors.
    graph, _, _ = _nepc_inputs()
    graph = replace(
        graph,
        intent=replace(
            graph.intent,
            subjects=(
                ResearchSubject("SPOP", "gene", "SPOP"),
                ResearchSubject("ERG", "gene", "ERG"),
            ),
            question_types=("genomic", "characteristics"),
        ),
        nodes=graph.nodes
        + (
            replace(
                graph.nodes[0],
                node_id="analysis",
                dependencies=(),
                candidate_capability_classes=("genomic_analysis",),
            ),
        ),
    )
    return graph


def _assess(graph, *, review=None, registries=None):
    registry, workflows = registries or (None, None)
    registry = registry or CapabilityRegistry()
    return assess_route_a(
        graph,
        review or ScientificReviewer(_ReviewClient(graph)).review(graph),
        capability_registry=registry,
        workflow_registry=workflows or AnalysisWorkflowRegistry(registry),
        evidence_registry=EvidenceRuntimeRegistry(registry),
    )


def _dependencies(graph, changes):
    nodes = tuple(
        replace(node, dependencies=changes.get(node.node_id, node.dependencies))
        for node in graph.nodes
    )
    return replace(
        graph,
        nodes=nodes,
        edges=tuple(
            QuestionGraphEdge(dep, node.node_id) for node in nodes for dep in node.dependencies
        ),
    )


def test_passport_gap_does_not_erase_independent_literature(tmp_path):
    registries = non_recipe_registries(tmp_path)
    graph = _inputs()
    before = graph.to_dict()
    result = _assess(graph, registries=registries)
    assert result.blockers == ()
    assert len(result.independent_lane_ids) == 2
    assert "analysis" in {gap.node_id for gap in result.analysis_gaps}
    assert all(gap.coverage == "UNCOVERED" for gap in result.analysis_gaps)
    assert all(
        gap.capability_versions == (("pca.genomics.spop_erg_mutual_exclusivity", "0.1.0"),)
        for gap in result.analysis_gaps
    )
    assert result.execution_authorized is False
    assert graph.to_dict() == before
    assert result.to_dict() == _assess(graph, registries=registries).to_dict()


@pytest.mark.parametrize("transitive", [False, True])
def test_analysis_dependency_removes_lane(transitive):
    graph = _inputs()
    lanes = _assess(graph).independent_lane_ids
    changes = {node: ("analysis",) for node in lanes}
    if transitive:
        bridge = graph.nodes[-2].node_id
        changes = {node: (bridge,) for node in lanes}
        changes[bridge] = ("analysis",)
    result = _assess(_dependencies(graph, changes))
    assert result.independent_lane_ids == ()
    assert "NO_INDEPENDENT_EVIDENCE_LANE" in result.blockers
    assert result.analysis_gaps


def test_independent_neighbor_survives_dependent_lane():
    graph = _inputs()
    lanes = _assess(graph).independent_lane_ids
    result = _assess(_dependencies(graph, {lanes[0]: ("analysis",), lanes[1]: ()}))
    assert result.independent_lane_ids == (lanes[1],)


@pytest.mark.parametrize("restriction", ["DATA_ANALYSIS_PROHIBITED", "DATA_DOWNLOAD_PROHIBITED"])
def test_absolute_constraints_are_not_bypassed(restriction):
    graph = _inputs()
    result = _assess(replace(graph, intent=replace(graph.intent, constraints=(restriction,))))
    assert restriction in result.blockers
    assert result.independent_lane_ids == ()


@pytest.mark.parametrize("status", [GraphStatus.INVALID, GraphStatus.NEEDS_CLARIFICATION])
def test_global_invalid_graph_cannot_offer_route(status):
    result = _assess(replace(_inputs(), status=status))
    assert result.independent_lane_ids == ()
    assert "UNRESOLVED_QUESTION_CONTEXT" in result.blockers


@pytest.mark.parametrize("damage", ["unknown", "cycle", "edges", "duplicate", "relation"])
def test_malformed_dependency_graph_fails_closed(damage):
    graph = _inputs()
    if damage == "unknown":
        graph = _dependencies(graph, {"analysis": ("missing",)})
    elif damage == "cycle":
        graph = _dependencies(graph, {"analysis": ("analysis",)})
    elif damage == "edges":
        graph = replace(graph, edges=())
    elif damage == "duplicate":
        graph = replace(graph, nodes=graph.nodes + (graph.nodes[0],))
    else:
        graph = replace(
            graph, edges=(replace(graph.edges[0], relation="UNKNOWN"),) + graph.edges[1:]
        )
    with pytest.raises(ValueError):
        _assess(graph)


def test_no_blocked_analysis_is_not_a_route_a_exception(tmp_path):
    graph, _, _ = _nepc_inputs()
    result = _assess(graph, registries=non_recipe_registries(tmp_path))
    assert "NO_BLOCKED_ANALYSIS_BRANCH" in result.blockers
    assert result.independent_lane_ids == ()


def test_no_matching_evidence_does_not_create_lane():
    graph = _inputs()
    graph = replace(graph, nodes=(graph.nodes[-1],), edges=())
    result = _assess(graph)
    assert "NO_INDEPENDENT_EVIDENCE_LANE" in result.blockers
    assert result.analysis_gaps


def test_stale_review_identity_rejected():
    graph = _inputs()
    review = ScientificReviewer(_ReviewClient(graph)).review(graph)
    with pytest.raises(ValueError):
        _assess(graph, review=replace(review, graph_id="rqg_stale"))


def test_source_hash_changes_without_reusing_graph_label():
    graph = _inputs()
    first = _assess(graph)
    modified = replace(
        graph, nodes=(replace(graph.nodes[0], question="Synthetic revision"),) + graph.nodes[1:]
    )
    second = _assess(modified)
    assert first.graph_id == second.graph_id
    assert first.graph_sha256 != second.graph_sha256


def test_assessment_has_no_execution_side_effects(monkeypatch):
    import socket
    import subprocess
    from pathlib import Path

    graph = _inputs()

    def forbidden(*args, **kwargs):
        raise AssertionError("Read-only branch assessment attempted a side effect")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "write_bytes", forbidden)
    result = _assess(graph)
    assert result.blockers == ()
    assert result.execution_authorized is False


def test_real_registry_keeps_fixed_and_recipe_analysis_gaps():
    result = _assess(_inputs())
    gaps = [gap for gap in result.analysis_gaps if gap.node_id == "analysis"]
    assert {version for gap in gaps for version in gap.capability_versions} == {
        ("pca.genomics.spop_erg_mutual_exclusivity", "0.1.0"),
        ("pca.recipe.genomic_association", "0.1.0"),
    }
    assert all(gap.coverage == "UNCOVERED" for gap in result.analysis_gaps)
    assert len(result.independent_lane_ids) == 2
    assert result.blockers == ()


def test_real_registry_nepc_recipes_are_passport_blocked():
    graph, _, _ = _nepc_inputs()
    result = _assess(graph)
    recipe_gaps = [
        gap for gap in result.analysis_gaps
        if any(key.startswith("pca.recipe.") for key, _ in gap.capability_versions)
    ]
    assert recipe_gaps
    assert all(
        "DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS" in gap.constraints
        for gap in recipe_gaps
    )
