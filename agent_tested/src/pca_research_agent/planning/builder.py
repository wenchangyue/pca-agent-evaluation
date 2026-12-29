"""Build a fail-closed executable plan from reviewed questions and Registry entries."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.models import CapabilityMaturity
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.execution_constraints import (
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
    blocking_execution_constraints,
    capability_execution_scope,
)
from pca_research_agent.decomposition.models import ResearchQuestionGraph
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanEdge,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
)
from pca_research_agent.review.models import ScientificReview, ScientificReviewStatus


class ResearchPlanError(ValueError):
    """Raised when plan inputs have invalid identities or selections."""


@dataclass(frozen=True, slots=True)
class CapabilitySelection:
    node_id: str
    capability_id: str
    version: str


class ResearchPlanBuilder:
    """Compile exact capability selections into deterministic WorkNodes."""

    def __init__(self, registry: CapabilityRegistry | None = None) -> None:
        self._registry = registry or CapabilityRegistry()

    def build(
        self,
        *,
        task_id: str,
        graph: ResearchQuestionGraph,
        review: ScientificReview,
        selections: tuple[CapabilitySelection, ...],
        experimental_approvals: tuple[str, ...] = (),
    ) -> ResearchPlanGraph:
        if review.graph_id != graph.graph_id:
            raise ResearchPlanError("Scientific review does not belong to this graph")
        if (
            review.status is not ScientificReviewStatus.APPROVED
            or not review.can_proceed_to_capability_retrieval
        ):
            raise ResearchPlanError("ResearchPlanGraph requires an APPROVED review")
        if not task_id.strip():
            raise ResearchPlanError("task_id must not be empty")

        retrieval = CapabilityRetriever(self._registry).retrieve(graph, review)
        graph_nodes = {node.node_id: node for node in graph.nodes}
        candidates = {
            (match.node_id, candidate.capability_id, candidate.version)
            for match in retrieval.node_matches
            for candidate in match.candidates
        }
        seen: set[tuple[str, str, str]] = set()
        descriptors: dict[tuple[str, str, str], object] = {}
        for selection in selections:
            key = (selection.node_id, selection.capability_id, selection.version)
            if key in seen:
                raise ResearchPlanError("Duplicate capability selection; each (node_id, capability_id, version) must be unique")
            seen.add(key)
            if selection.node_id not in graph_nodes:
                raise ResearchPlanError(
                    "Selection references unknown question node; copy node_id from question_graph.nodes"
                )
            if key not in candidates:
                raise ResearchPlanError(
                    "Selection is not an exact candidate from CapabilityRetriever; copy node_id, "
                    "capability_id and version together from capability_retrieval.node_matches candidates"
                )
            descriptor = next(
                (
                    item
                    for item in self._registry.capabilities()
                    if item.capability_id == selection.capability_id
                    and item.version == selection.version
                ),
                None,
            )
            if descriptor is None:
                raise ResearchPlanError(
                    "Capability version is absent from Registry; copy capability_id and version "
                    "from capability_retrieval.node_matches candidates"
                )
            execution_scope = capability_execution_scope(
                capability_class=descriptor.capability_class,
                network_required=descriptor.network_required,
                resource_ids=descriptor.resource_ids,
            )
            execution_constraints = blocking_execution_constraints(
                graph.intent.constraints,
                is_data_analysis=execution_scope.is_data_analysis,
                requires_download=execution_scope.requires_data_download,
                uses_registered_dataset=execution_scope.uses_registered_dataset,
            )
            if execution_constraints and AnalysisWorkflowRegistry(
                self._registry
            ).requires_native_admission(selection.capability_id, selection.version):
                execution_constraints = tuple(
                    code for code in execution_constraints
                    if code not in {
                        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
                        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
                    }
                )
            if execution_constraints:
                raise ResearchPlanError(
                    "Capability selection is blocked by ResearchIntent execution "
                    f"constraints: {list(execution_constraints)}"
                )
            descriptors[key] = descriptor

        selected_by_question: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
        for key in sorted(seen):
            selected_by_question[key[0]].append(key)

        work_ids = {
            key: _work_node_id(*key)
            for key in seen
        }
        approval_set = set(experimental_approvals)
        warnings: list[str] = []
        work_nodes: list[WorkNode] = []
        covered_classes: dict[str, set[str]] = defaultdict(set)
        covered_questions: set[str] = set()
        for key in sorted(seen):
            node_id, capability_id, version = key
            descriptor = descriptors[key]
            approval_key = f"{capability_id}@{version}"
            requires_approval = descriptor.maturity is CapabilityMaturity.EXPERIMENTAL
            approved = not requires_approval or approval_key in approval_set
            if not approved:
                warnings.append(
                    f"Experimental capability requires explicit approval: {approval_key}"
                )
            dependencies = tuple(
                sorted(
                    work_ids[dependency_selection]
                    for dependency_node_id in graph_nodes[node_id].dependencies
                    for dependency_selection in selected_by_question.get(
                        dependency_node_id, ()
                    )
                )
            )
            work_nodes.append(
                WorkNode(
                    work_node_id=work_ids[key],
                    question_node_id=node_id,
                    question=graph_nodes[node_id].question,
                    capability_class=descriptor.capability_class,
                    capability_id=capability_id,
                    capability_version=version,
                    maturity=descriptor.maturity.value,
                    execution_mode=descriptor.execution_mode.value,
                    adapter=descriptor.adapter,
                    workflow=descriptor.workflow,
                    dependencies=dependencies,
                    input_types=descriptor.input_types,
                    output_types=descriptor.output_types,
                    prerequisites=descriptor.prerequisites,
                    validator_ids=descriptor.validator_ids,
                    guardrail_ids=descriptor.guardrail_ids,
                    network_required=descriptor.network_required,
                    approval_status=(
                        "APPROVED"
                        if approved
                        else "EXPERIMENTAL_APPROVAL_REQUIRED"
                    ),
                    status=(
                        WorkNodeStatus.READY if approved else WorkNodeStatus.BLOCKED
                    ),
                )
            )
            covered_classes[node_id].add(descriptor.capability_class)

        requested_class_count = 0
        covered_class_count = 0
        for node in graph.nodes:
            requested = set(node.candidate_capability_classes)
            covered = covered_classes[node.node_id] & requested
            requested_class_count += len(requested)
            covered_class_count += len(covered)
            if requested and requested.issubset(covered):
                covered_questions.add(node.node_id)
            else:
                missing = sorted(requested - covered)
                warnings.append(
                    f"Question node {node.node_id} lacks selected capabilities for: {missing}"
                )

        all_approved = all(
            node.status is WorkNodeStatus.READY for node in work_nodes
        )
        all_covered = len(covered_questions) == len(graph.nodes)
        can_execute = bool(work_nodes) and all_approved and all_covered
        if can_execute:
            status = PlanStatus.READY
            next_stage = "EXECUTION"
        elif not all_approved:
            status = PlanStatus.BLOCKED
            next_stage = "CAPABILITY_APPROVAL"
        else:
            status = PlanStatus.BLOCKED
            next_stage = "CAPABILITY_GAP_RESOLUTION"

        edges = tuple(
            PlanEdge(source=dependency, target=node.work_node_id)
            for node in work_nodes
            for dependency in node.dependencies
        )
        selection_payload = [
            {
                "node_id": item.node_id,
                "capability_id": item.capability_id,
                "version": item.version,
            }
            for item in sorted(
                selections,
                key=lambda item: (item.node_id, item.capability_id, item.version),
            )
        ]
        plan_id = _plan_id(
            task_id=task_id,
            graph_id=graph.graph_id,
            review_id=review.review_id,
            retrieval_id=retrieval.retrieval_id,
            selections=selection_payload,
        )
        return ResearchPlanGraph(
            schema_version="1.0.0",
            task_id=task_id,
            plan_id=plan_id,
            plan_version=1,
            graph_id=graph.graph_id,
            review_id=review.review_id,
            retrieval_id=retrieval.retrieval_id,
            registry_version=self._registry.registry_version,
            status=status,
            next_stage=next_stage,
            nodes=tuple(work_nodes),
            edges=edges,
            global_stop_conditions=(
                "Stop if an upstream WorkNode fails or its artifacts fail integrity checks.",
                "Stop if cohort, endpoint, analysis unit, or capability identity differs from the approved plan.",
                "Stop before reporting until the completed analysis passes scientific review.",
            ),
            coverage_budget=CoverageBudget(
                question_node_count=len(graph.nodes),
                covered_question_node_count=len(covered_questions),
                requested_capability_class_count=requested_class_count,
                covered_capability_class_count=covered_class_count,
            ),
            warnings=tuple(dict.fromkeys(warnings)),
            can_execute=can_execute,
        )


def _work_node_id(node_id: str, capability_id: str, version: str) -> str:
    digest = hashlib.sha256(
        f"{node_id}|{capability_id}|{version}".encode()
    ).hexdigest()[:16]
    return f"work_{digest}"


def _plan_id(
    *,
    task_id: str,
    graph_id: str,
    review_id: str,
    retrieval_id: str,
    selections: list[dict[str, str]],
) -> str:
    payload = json.dumps(
        {
            "task_id": task_id,
            "graph_id": graph_id,
            "review_id": review_id,
            "retrieval_id": retrieval_id,
            "selections": selections,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return f"plan_{hashlib.sha256(payload).hexdigest()[:16]}"
