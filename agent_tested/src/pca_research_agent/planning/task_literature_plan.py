"""Native v6 plans bound to a confirmed literature scope and reviewed graph.

Persistence is not execution: these plans cannot start an AnalysisAttempt. The
task executor must subsequently bind actual stage receipts and coverage outcomes.
No legacy researcher decision, analysis or certainty artifact is manufactured.
"""

from dataclasses import replace
from pathlib import Path

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.capabilities.retriever import _applicability_rejections
from pca_research_agent.coordinator.models import ControlAction, ControlEventKind
from pca_research_agent.coordinator.reviewed_task_source import verified_reviewed_bundle
from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.decomposition.execution_constraints import (
    blocking_execution_constraints,
    capability_execution_scope,
)
from pca_research_agent.planning.focus import research_question_graph_from_payload
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanEdge,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.task_literature_scope import draft_literature_scope


def derive_task_literature_plan_id(plan: ResearchPlanGraph) -> str:
    if plan.schema_version not in {"6.0.0", "6.1.0"}:
        raise ValueError("Task literature plan requires version 6.0.0 or 6.1.0")
    payload = plan.to_dict()
    payload["plan_id"] = payload["plan_series_id"] = ""
    return "plan_" + packet_sha256(payload)[:16]


def build_task_literature_plan(*, runs_root: Path, task_id: str,
                               decomposition_bundle_id: str, schema_version: str = "6.0.0") -> ResearchPlanGraph:
    """Reconstruct exact planning sources under the native control read lock."""
    control = TaskBudgetControlStore(runs_root)
    with control.read_state(task_id) as state:
        bindings = [e for e in state.events
                    if e.action_type is ControlAction.CONFIRM_TASK_BOUNDARY
                    and e.event_kind is ControlEventKind.ACTION_BINDING]
        if len(bindings) != 1:
            raise ValueError("Plan requires one confirmed task boundary")
        confirmation_ref = bindings[0].child_artifact
        confirmation = control._verify_child_artifact(
            confirmation_ref, task_id=task_id,
        )["confirmation"]
        budget = control._project(state.events, state.session)
        return task_literature_plan_from_prefix(
            runs_root=runs_root, task_id=task_id, confirmation=confirmation,
            confirmation_ref=confirmation_ref, budget=budget,
            decomposition_bundle_id=decomposition_bundle_id,
            schema_version=schema_version,
        )


def task_literature_plan_from_prefix(*, runs_root, task_id, confirmation,
                                     confirmation_ref, budget, decomposition_bundle_id, schema_version="6.0.0"):
    """Reconstruct from an already verified native journal prefix, without reentry."""
    if confirmation["packet"]["schema_version"] not in {"1.1.0", "1.2.0", "1.3.0", "1.4.0", "1.5.0", "1.6.0", "1.7.0"}:
        raise ValueError("Task plan requires a versioned boundary with explicit delivery scope")
    if budget is None:
        raise ValueError("Task plan requires verified task model accounting")
    bundle = verified_reviewed_bundle(
        root=runs_root, task_id=task_id, confirmation=confirmation,
        decomposition_bundle_id=decomposition_bundle_id, budget=budget,
        require_open_budget=False,
    )
    registry = CapabilityRegistry()
    scope = draft_literature_scope(bundle.question_graph, registry=registry,
                                  explicit_screening=confirmation["packet"]["schema_version"] in {"1.5.0", "1.6.0", "1.7.0"},
                                  qualitative=confirmation["packet"]["schema_version"] in {"1.6.0", "1.7.0"})
    if scope != confirmation["packet"]["delivery_scope"]:
        raise ValueError("Plan scope differs from the confirmed scope")
    if schema_version not in {"6.0.0", "6.1.0"}:
        raise ValueError("Unsupported native task plan version")
    plan = _compile(task_id, bundle, confirmation, confirmation_ref, scope, registry)
    if schema_version == "6.0.0":
        return plan
    # Version the execution contract; never reinterpret an old non-executable
    # plan or enable its use in legacy AnalysisAttempt execution.
    plan = replace(plan, schema_version="6.1.0", can_execute=True,
                   next_stage="TASK_LITERATURE_EXECUTION",
                   warnings=(*plan.warnings[:-1],
                             ("Native task execution only; source, budget and receipt gates apply at each call."
                              " Execution does not authorize a report or task completion.")))
    plan_id = derive_task_literature_plan_id(plan)
    return replace(plan, plan_id=plan_id,
                   plan_series_id=derive_root_plan_series_id(task_id=task_id, root_plan_id=plan_id))


def _compile(task_id, bundle, confirmation, confirmation_ref, scope, registry):
    graph = research_question_graph_from_payload(bundle.question_graph)
    descriptors = {(d.capability_id, d.version): d for d in registry.capabilities()}
    by_id = {node.node_id: node for node in graph.nodes}
    nodes, edges = [], []
    for node_id in scope["included_literature_nodes"]:
        question = by_id[node_id]
        execution_question = (next(row["question"] for row in scope["screening_questions"]
                                   if row["source_question_node_id"] == node_id)
                              if "screening_questions" in scope else question.question)
        parent = None
        for operation in scope["capability_scope"]:
            descriptor = descriptors[(operation["capability_id"], operation["capability_version"])]
            rejections = _applicability_rejections(
                descriptor=descriptor,
                policy=registry.selection_policy_for(descriptor.capability_id, descriptor.version),
                node=question, intent=graph.intent,
            )
            execution_scope = capability_execution_scope(
                capability_class=descriptor.capability_class,
                network_required=descriptor.network_required, resource_ids=descriptor.resource_ids,
            )
            constraints = blocking_execution_constraints(
                graph.intent.constraints, is_data_analysis=execution_scope.is_data_analysis,
                requires_download=execution_scope.requires_data_download,
                uses_registered_dataset=execution_scope.uses_registered_dataset,
            )
            if rejections or constraints:
                raise ValueError("Confirmed capability is not applicable to the reviewed question")
            binding = {
                "schema_version": "1.0.0", "task_id": task_id, "graph_id": graph.graph_id,
                "question_node_id": node_id, "stage": operation["stage"],
                "confirmation_sha256": confirmation["packet_sha256"],
                "capability_id": descriptor.capability_id, "capability_version": descriptor.version,
                "claim_iteration": "EACH_ACCEPTED_EXPLICIT_CLAIM" if operation["stage"] == "CLAIM_DIRECTION" else "QUESTION_SHARED",
            }
            digest = packet_sha256(binding)
            work_id = "work_" + digest[:16]
            nodes.append(WorkNode(
                work_node_id=work_id, question_node_id=node_id, question=execution_question,
                capability_class=descriptor.capability_class, capability_id=descriptor.capability_id,
                capability_version=descriptor.version, maturity=descriptor.maturity.value,
                execution_mode=descriptor.execution_mode.value, adapter=descriptor.adapter,
                workflow=descriptor.workflow, dependencies=() if parent is None else (parent,),
                input_types=descriptor.input_types, output_types=descriptor.output_types,
                prerequisites=descriptor.prerequisites, validator_ids=descriptor.validator_ids,
                guardrail_ids=descriptor.guardrail_ids, network_required=descriptor.network_required,
                approval_status="WITHIN_CONFIRMED_TASK_SCOPE", status=WorkNodeStatus.READY,
                on_success="RELEASE_DEPENDENTS_AFTER_VERIFIED_TASK_RECEIPTS",
                work_node_kind="TASK_LITERATURE_EXECUTION", contract_version="1.0.0",
                work_unit_binding_id="work_unit_binding_" + digest[:16],
                work_unit_identity_sha256=digest, work_node_identity_sha256=digest,
                runtime_status="NOT_STARTED", runtime_action="EXECUTE_WITHIN_TASK_BOUNDARY",
                analysis_attempt_allowed=False, completion_source_kind="TASK_LITERATURE_RECEIPTS",
                requires_experimental_approval=descriptor.maturity.value == "EXPERIMENTAL",
                source_work_unit_binding=binding, work_node_candidate_sha256=digest,
            ))
            if parent is not None:
                edges.append(PlanEdge(parent, work_id))
            parent = work_id
    authority = {
        "schema_version": "1.0.0", "kind": "CONFIRMED_TASK_LITERATURE_SCOPE",
        "confirmation_sha256": confirmation["packet_sha256"],
        "confirmation_artifact": confirmation_ref,
        "decomposition_bundle_id": bundle.decomposition_bundle_id,
        "decomposition_manifest_artifact": bundle.manifest_artifact,
        "delivery_scope_sha256": packet_sha256(scope), "delivery_scope": scope,
    }
    plan = ResearchPlanGraph(
        schema_version="6.0.0", task_id=task_id, plan_id="plan_" + "0" * 16,
        plan_version=1, graph_id=graph.graph_id, review_id=bundle.scientific_review["review_id"],
        retrieval_id="task_scope_" + packet_sha256(scope)[:16], registry_version=registry.registry_version,
        status=PlanStatus.READY, next_stage="TASK_STAGE_RECEIPT_BINDING_REQUIRED",
        nodes=tuple(nodes), edges=tuple(edges),
        global_stop_conditions=tuple(confirmation["packet"]["front_door"]["task_boundary"]["stop_conditions"]),
        coverage_budget=CoverageBudget(
            question_node_count=len(graph.nodes), covered_question_node_count=0,
            requested_capability_class_count=scope["requested_class_count"],
            covered_capability_class_count=scope["matched_requested_class_count"],
        ),
        warnings=(
            "Coverage counts describe selected classes, not completed scientific work.",
            "Original questions and dependencies remain unfulfilled; this is a confirmed abstract-only delivery.",
            "Relevance and direction are auxiliary stages, not extra coverage of requested classes.",
            "Direction iterates over each accepted explicit claim and requires all outcomes to be accounted for.",
            "Task execution and report admission require native receipt and coverage integration.",
        ),
        can_execute=False, evidence_plan_authorization=authority,
    )
    plan_id = derive_task_literature_plan_id(plan)
    return replace(plan, plan_id=plan_id,
                   plan_series_id=derive_root_plan_series_id(task_id=task_id, root_plan_id=plan_id))


def validate_current_task_literature_plan(runs_root: Path, plan: ResearchPlanGraph) -> None:
    authority = plan.evidence_plan_authorization
    if not isinstance(authority, dict):
        raise TypeError("Task plan lacks its source authority")
    expected = build_task_literature_plan(
        runs_root=runs_root, task_id=plan.task_id,
        decomposition_bundle_id=authority["decomposition_bundle_id"],
        schema_version=plan.schema_version,
    )
    if expected.to_dict() != plan.to_dict():
        raise ValueError("Task plan differs from exact confirmed and reviewed sources")
