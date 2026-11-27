"""Read-only branch assessment for the versioned Route A integration.

This module grants no execution authority. Coordinator m5-0.3.0 binds its
assessment at Evidence entry/adoption gates; legacy contracts remain unchanged.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.execution_constraints import (
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
)
from pca_research_agent.decomposition.models import GraphStatus, ResearchQuestionGraph
from pca_research_agent.evidence.entry import evidence_entry_runtime_eligible_lanes
from pca_research_agent.evidence.runtime_registry import EvidenceRuntimeRegistry
from pca_research_agent.planning.focus import (
    focused_plan_runtime_blocking_execution_constraints,
)
from pca_research_agent.review.models import ScientificReview

_PASSPORT_ONLY = frozenset(
    {
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
    }
)


@dataclass(frozen=True)
class RouteAGap:
    node_id: str
    constraints: tuple[str, ...]
    capability_versions: tuple[tuple[str, str], ...]
    coverage: str = "UNCOVERED"


@dataclass(frozen=True)
class RouteAAssessment:
    graph_id: str
    review_id: str
    registry_sha256: str
    graph_sha256: str
    review_sha256: str
    evidence_registry_sha256: str
    selection_policy_sha256: str
    independent_lane_ids: tuple[str, ...]
    analysis_gaps: tuple[RouteAGap, ...]
    blockers: tuple[str, ...]
    policy_version: str = "route-a-preview-0.1.0"
    execution_authorized: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def assess_route_a(
    graph: ResearchQuestionGraph,
    review: ScientificReview,
    *,
    capability_registry: CapabilityRegistry,
    workflow_registry: AnalysisWorkflowRegistry,
    evidence_registry: EvidenceRuntimeRegistry,
) -> RouteAAssessment:
    """Recompute eligibility, retain blocked nodes and reject dependent lanes.

    Receives typed, reviewed inputs, not caller-supplied eligibility booleans.
    This is a diagnostic, not a substitute for Store integrity or task permission.
    """
    nodes = {node.node_id: node for node in graph.nodes}
    if len(nodes) != len(graph.nodes):
        raise ValueError("Duplicate question-node identity")
    expected_edges = {
        (dependency, node.node_id) for node in graph.nodes for dependency in node.dependencies
    }
    observed_edges = {(edge.source, edge.target) for edge in graph.edges}
    if (
        any(dep not in nodes for dep, _ in expected_edges)
        or expected_edges != observed_edges
        or len(observed_edges) != len(graph.edges)
        or any(edge.relation != "DEPENDS_ON" for edge in graph.edges)
    ):
        raise ValueError("Question dependency edges are inconsistent")

    ancestors: dict[str, frozenset[str]] = {}
    visiting: set[str] = set()

    def visit(node_id: str) -> frozenset[str]:
        if node_id in visiting:
            raise ValueError("Cyclic question dependencies")
        if node_id not in ancestors:
            visiting.add(node_id)
            result: set[str] = set()
            for dep in nodes[node_id].dependencies:
                result.add(dep)
                result.update(visit(dep))
            visiting.remove(node_id)
            ancestors[node_id] = frozenset(result)
        return ancestors[node_id]

    for node_id in nodes:
        visit(node_id)
    retrieval = CapabilityRetriever(capability_registry).retrieve(graph, review)
    lanes = evidence_entry_runtime_eligible_lanes(
        graph,
        review,
        retrieval,
        capability_registry=capability_registry,
        runtime_registry=evidence_registry,
    )
    gaps: list[RouteAGap] = []
    blockers: set[str] = set()
    for match in retrieval.node_matches:
        for candidate in match.candidates:
            # Attribute constraints to one exact candidate, not its neighbors.
            single = replace(
                retrieval,
                node_matches=(replace(match, candidates=(candidate,)),),
            )
            constraints = focused_plan_runtime_blocking_execution_constraints(
                single,
                graph.intent,
                workflow_registry,
                capability_registry=capability_registry,
            )
            if constraints:
                gaps.append(
                    RouteAGap(
                        match.node_id,
                        constraints,
                        ((candidate.capability_id, candidate.version),),
                    )
                )
                blockers.update(set(constraints) - _PASSPORT_ONLY)
    if (
        graph.status is not GraphStatus.CANDIDATE
        or graph.intent.critical_ambiguities
        or graph.clarification_questions
    ):
        blockers.add("UNRESOLVED_QUESTION_CONTEXT")
    if any(str(item.severity) == "ERROR" for item in graph.validation_results):
        blockers.add("QUESTION_VALIDATION_ERROR")
    blocked_ids = {gap.node_id for gap in gaps}
    independent = tuple(
        lane.node_id
        for lane in lanes
        if lane.node_id not in blocked_ids and not (ancestors[lane.node_id] & blocked_ids)
    )
    if not gaps:
        blockers.add("NO_BLOCKED_ANALYSIS_BRANCH")
    if not independent:
        blockers.add("NO_INDEPENDENT_EVIDENCE_LANE")
    return RouteAAssessment(
        graph.graph_id,
        review.review_id,
        capability_registry.registry_sha256,
        _digest(graph.to_dict()),
        _digest(review.to_dict()),
        evidence_registry.registry_sha256,
        capability_registry.selection_policy_registry_sha256,
        independent if not blockers else (),
        tuple(gaps),
        tuple(sorted(blockers)),
    )


def _digest(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
