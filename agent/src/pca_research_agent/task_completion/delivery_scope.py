"""Compile an initial ResearchTask delivery-scope contract proposal."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationBundle,
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.planning.models import (
    ResearchPlanGraph,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeEvent,
    WorkNodeEventType,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

_DELIVERY_TYPES = {
    "STRUCTURED_RESEARCH_REPORT",
    "HUMAN_READABLE_REPORT",
    "EVIDENCE_SYNTHESIS",
    "ANALYSIS_RESULT_SET",
    "FIGURE_AND_SOURCE_DATA_SET",
    "METHODS_AND_REPRODUCIBILITY_BUNDLE",
    "LIMITATIONS_AND_UNANSWERED_QUESTIONS",
}
_CLAIM_RECORD_TYPES = {
    "SOURCE_EVIDENCE",
    "UNANSWERED",
    "ANALYSIS_RESULT",
    "INFERENCE",
    "HYPOTHESIS",
}
_PRODUCER_TYPES = {
    "WORK_NODE_COMPLETION",
    "CERTAINTY_WORKFLOW",
    "INFERENCE_PAIR",
}
_CRITERION_TYPES = {
    "ARTIFACT_PRESENT",
    "VALIDATOR_PASS",
    "MINIMUM_COUNT",
    "RESEARCHER_CONFIRMATION",
}
_RESEARCHER_CONFIRMATION_TARGETS = {"DELIVERY_ITEM_ACCEPTED"}
FOCUSED_RECORD_PRODUCER_PAIRS = {
    ("ANALYSIS_RESULT", "WORK_NODE_COMPLETION"),
    ("SOURCE_EVIDENCE", "CERTAINTY_WORKFLOW"),
    ("UNANSWERED", "CERTAINTY_WORKFLOW"),
    ("INFERENCE", "INFERENCE_PAIR"),
    ("HYPOTHESIS", "INFERENCE_PAIR"),
}


class DeliveryScopeContractError(RuntimeError):
    """Raised when an E2n delivery-scope proposal is incomplete or untrusted."""


class DeliveryScopeContractCompiler:
    """Bind a structured proposal to immutable decomposition and plan sources."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        capability_registry = capability_registry or CapabilityRegistry()
        workflow_registry = workflow_registry or AnalysisWorkflowRegistry(capability_registry)
        self._bundles = TaskDecompositionBundleStore(self._runs_root)
        self._plans = ResearchPlanStore(self._runs_root)
        self._execution = PlanExecutionStore(
            self._runs_root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._focused = FocusedPlanCompilationStore(
            self._runs_root,
            capability_registry=capability_registry,
            workflow_registry=workflow_registry,
        )
        self._schema_root = resource_root() / "schemas"
        self._now = now or (lambda: datetime.now(UTC))

    def compile_initial(
        self,
        *,
        task_id: str,
        decomposition_bundle_id: str,
        proposal: Mapping[str, Any],
        focused_plan_compilation_id: str | None = None,
    ) -> dict[str, Any]:
        proposal_payload = _json_object(proposal)
        self._validate_schema(
            proposal_payload,
            "research_task_delivery_scope_proposal.schema.json",
        )
        try:
            bundle = self._bundles.load(
                task_id=task_id,
                decomposition_bundle_id=decomposition_bundle_id,
            )
        except TaskDecompositionBundleStoreError as error:
            raise DeliveryScopeContractError(str(error)) from error
        graph = bundle.question_graph
        review = bundle.scientific_review
        focused: FocusedPlanCompilationBundle | None = None
        if focused_plan_compilation_id is not None:
            try:
                loaded = self._focused.load(
                    task_id=task_id,
                    focused_plan_compilation_id=focused_plan_compilation_id,
                )
                focused = self._focused.verify_current(loaded)
            except FocusedPlanCompilationStoreError as error:
                raise DeliveryScopeContractError(str(error)) from error
            _verify_focused_compilation_sources(
                focused=focused,
                task_id=task_id,
                decomposition_bundle_id=bundle.decomposition_bundle_id,
                decomposition_bundle_artifact=bundle.artifact_index_artifact,
                source_graph_id=str(graph["graph_id"]),
            )
            _verify_focused_scope_proposal(
                proposal=proposal_payload,
                focused=focused,
            )
        scope_items, delivery_items = compile_delivery_scope_items(
            task_id=task_id,
            graph=graph,
            proposal=proposal_payload,
        )

        try:
            with self._plans.lineage_lock(task_id=task_id):
                plans = self._plans.plans(task_id=task_id)
                if focused is None:
                    root, non_selected = _select_root(
                        plans=plans,
                        graph_id=str(graph["graph_id"]),
                        review_id=str(review["review_id"]),
                        selected_root_id=str(proposal_payload["root_plan_id"]),
                        selection_reason=proposal_payload["root_plan_selection_reason"],
                    )
                else:
                    selected = [
                        plan for plan in plans if plan.plan_id == focused.result.manifest.plan_id
                    ]
                    if (
                        len(selected) != 1
                        or proposal_payload["root_plan_id"] != focused.result.manifest.plan_id
                        or selected[0] != focused.result.plan
                    ):
                        raise DeliveryScopeContractError(
                            "Focused delivery scope must use the exact compiled root plan"
                        )
                    root = selected[0]
                    non_selected = []
                timing = self._timing_evidence(
                    task_id=task_id,
                    plans=plans,
                    selected_root_plan_id=root.plan_id,
                )
                root_artifact = self._root_plan_artifact(root)
                created_at_utc = _runtime_timestamp(self._now())
                if timing["contract_timing"] == "RETROSPECTIVE_MIGRATION" and _parse_datetime(
                    created_at_utc
                ) <= _parse_datetime(str(timing["occurred_at_utc"])):
                    raise DeliveryScopeContractError(
                        "Retrospective contract creation must follow first execution"
                    )
        except (ResearchPlanStoreError, PlanExecutionError) as error:
            raise DeliveryScopeContractError(str(error)) from error

        contract = {
            "schema_version": "1.0.0",
            "delivery_scope_contract_id": "",
            "delivery_scope_version": 1,
            "status": "PROPOSED",
            "parent_delivery_scope_contract_id": None,
            "task_id": task_id,
            "contract_timing": timing["contract_timing"],
            "timing_evidence": timing,
            "decomposition_bundle_artifact": bundle.artifact_index_artifact,
            "decomposition_bundle_id": bundle.decomposition_bundle_id,
            "intent_id": bundle.intent["intent_id"],
            "graph_id": graph["graph_id"],
            "review_id": review["review_id"],
            "root_plan_artifact": root_artifact,
            "root_plan_id": root.plan_id,
            "plan_series_id": _root_series_id(root),
            "root_plan_selection_reason": proposal_payload["root_plan_selection_reason"],
            "non_selected_root_plan_ids": non_selected,
            "scope_items": scope_items,
            "delivery_items": delivery_items,
            "completion_policy": _completion_policy(),
            "change_policy": _change_policy(),
            "change_classification": "INITIAL_CONTRACT",
            "changed_by": proposal_payload["proposed_by"],
            "change_reason": proposal_payload["proposal_reason"],
            "post_execution_scope_change": False,
            "researcher_decision_artifact": None,
            "approved_by": None,
            "approved_at_utc": None,
            "created_at_utc": created_at_utc,
        }
        if focused is not None:
            contract.update(
                {
                    "focused_plan_compilation_id": (focused.focused_plan_compilation_id),
                    "focused_plan_compilation_artifact": (focused.artifact_index_artifact),
                    "execution_graph_id": focused.result.manifest.focused_graph_id,
                    "execution_review_id": focused.result.manifest.focused_review_id,
                }
            )
        contract["delivery_scope_contract_id"] = _contract_id(contract)
        self._validate_schema(
            contract,
            "research_task_delivery_scope_contract.schema.json",
        )
        return contract

    def _timing_evidence(
        self,
        *,
        task_id: str,
        plans: Sequence[ResearchPlanGraph],
        selected_root_plan_id: str,
    ) -> dict[str, Any]:
        plan_by_id = {plan.plan_id: plan for plan in plans}
        started: list[
            tuple[
                WorkNodeEvent,
                ResearchPlanGraph,
                dict[str, Any],
                str,
                bool,
            ]
        ] = []
        for plan in sorted(plans, key=lambda item: (item.plan_version, item.plan_id)):
            with self._execution.locked_history(
                task_id=task_id,
                plan_id=plan.plan_id,
            ) as (locked_plan, state, events):
                log_reference: dict[str, Any] | None = None
                for event in events:
                    if event.event_type is WorkNodeEventType.EXECUTION_STARTED:
                        occurred_at_utc = _normalized_utc_datetime(
                            event.occurred_at_utc,
                            "WorkNode event occurred_at_utc",
                        )
                        if log_reference is None:
                            log_reference = _event_log_reference(
                                self._runs_root,
                                state.event_log_relative_path,
                            )
                        started.append(
                            (
                                event,
                                locked_plan,
                                log_reference,
                                occurred_at_utc,
                                belongs_to_root_lineage(
                                    plan=locked_plan,
                                    plan_by_id=plan_by_id,
                                    root_plan_id=selected_root_plan_id,
                                ),
                            )
                        )
        if not started:
            return {
                "contract_timing": "PROSPECTIVE",
                "first_execution_event_id": None,
                "occurred_at_utc": None,
                "plan_id": None,
                "plan_version": None,
                "event_plan_in_selected_series": None,
                "event_log_artifact": None,
            }
        event, plan, log_reference, occurred_at_utc, in_selected_series = min(
            started,
            key=lambda item: (
                _parse_datetime(item[3]),
                item[1].plan_version,
                item[0].sequence,
                item[0].event_id,
            ),
        )
        return {
            "contract_timing": "RETROSPECTIVE_MIGRATION",
            "first_execution_event_id": event.event_id,
            "occurred_at_utc": occurred_at_utc,
            "plan_id": plan.plan_id,
            "plan_version": plan.plan_version,
            "event_plan_in_selected_series": in_selected_series,
            "event_log_artifact": log_reference,
        }

    def _root_plan_artifact(self, plan: ResearchPlanGraph) -> dict[str, Any]:
        path = self._runs_root / plan.task_id / "plans" / plan.plan_id / "research_plan_graph.json"
        return _file_reference(
            runs_root=self._runs_root,
            path=path,
            artifact_type="research_plan_graph",
            media_type="application/json",
        )

    def _validate_schema(
        self,
        payload: Mapping[str, Any],
        schema_name: str,
    ) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise DeliveryScopeContractError(
                f"Delivery-scope payload failed schema validation: {schema_name}"
            ) from error


def _verify_focused_compilation_sources(
    *,
    focused: FocusedPlanCompilationBundle,
    task_id: str,
    decomposition_bundle_id: str,
    decomposition_bundle_artifact: Mapping[str, Any],
    source_graph_id: str,
) -> None:
    result = focused.result
    manifest = result.manifest
    if (
        focused.task_id != task_id
        or manifest.task_id != task_id
        or manifest.source_decomposition_bundle_id != decomposition_bundle_id
        or result.candidate.source_decomposition_bundle_id != decomposition_bundle_id
        or result.candidate.source_decomposition_bundle_artifact
        != dict(decomposition_bundle_artifact)
        or manifest.source_graph_id != source_graph_id
        or result.candidate.source_graph_id != source_graph_id
        or manifest.plan_id != result.plan.plan_id
        or manifest.focused_graph_id != result.plan.graph_id
        or manifest.focused_review_id != result.plan.review_id
        or result.plan.parent_plan_id is not None
    ):
        raise DeliveryScopeContractError(
            "Focused compilation differs from its full-scope E2n sources"
        )


def _verify_focused_scope_proposal(
    *,
    proposal: Mapping[str, Any],
    focused: FocusedPlanCompilationBundle,
) -> None:
    manifest = focused.result.manifest
    if proposal["root_plan_id"] != manifest.plan_id:
        raise DeliveryScopeContractError(
            "Focused delivery-scope proposal changed the compiled root plan"
        )
    seed = {item.source_question_node_id: item for item in manifest.e2n_scope_seed}
    proposed = {str(item["question_node_id"]): item for item in proposal["scope_items"]}
    deliveries = {str(item["delivery_key"]): item for item in proposal["delivery_items"]}
    if len(proposed) != len(proposal["scope_items"]) or set(proposed) != set(seed):
        raise DeliveryScopeContractError(
            "Focused delivery scope must preserve every source question exactly once"
        )
    for node_id, locked in seed.items():
        item = proposed[node_id]
        if (
            item["priority"] != locked.priority
            or item["disposition"] != locked.delivery_scope_disposition.value
            or item["inclusion_or_exclusion_reason"] != locked.delivery_scope_reason
        ):
            raise DeliveryScopeContractError(
                "Focused delivery scope changed a locked REQUIRED/INCLUDED seed"
            )
        bindings = item["expected_record_bindings"]
        if any(
            (binding["claim_record_type"], binding["producer_type"])
            not in FOCUSED_RECORD_PRODUCER_PAIRS
            for binding in bindings
        ):
            raise DeliveryScopeContractError(
                "Focused delivery scope uses an incompatible record producer"
            )
        if locked.coverage_state.value == "UNCOVERED" and (
            not any(
                binding["claim_record_type"] == "UNANSWERED"
                and binding["producer_type"] == "CERTAINTY_WORKFLOW"
                for binding in bindings
            )
            or any(binding["claim_record_type"] == "ANALYSIS_RESULT" for binding in bindings)
            or not any(
                deliveries.get(key, {}).get("delivery_type")
                == "LIMITATIONS_AND_UNANSWERED_QUESTIONS"
                for key in item["required_delivery_keys"]
            )
        ):
            raise DeliveryScopeContractError(
                "UNCOVERED focused scope must remain explicitly unanswered"
            )


def compile_delivery_scope_items(
    *,
    task_id: str,
    graph: Mapping[str, Any],
    proposal: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    graph_id = str(graph["graph_id"])
    graph_nodes = {item["node_id"]: item for item in graph["nodes"]}
    proposed_scope = sorted(
        proposal["scope_items"],
        key=lambda item: item["question_node_id"],
    )
    proposed_node_ids = [item["question_node_id"] for item in proposed_scope]
    if len(proposed_node_ids) != len(set(proposed_node_ids)) or set(proposed_node_ids) != set(
        graph_nodes
    ):
        raise DeliveryScopeContractError(
            "Scope proposal must contain every approved question node exactly once"
        )

    delivery_by_key: dict[str, dict[str, Any]] = {}
    for item in proposal["delivery_items"]:
        key = item["delivery_key"]
        if key in delivery_by_key:
            raise DeliveryScopeContractError("Duplicate delivery_key")
        if item["delivery_type"] not in _DELIVERY_TYPES:
            raise DeliveryScopeContractError("Unsupported delivery_type")
        delivery_by_key[key] = _normalize_delivery_proposal(item)
    delivery_id_by_key = {
        key: _derived_id(
            "delivery",
            {
                "task_id": task_id,
                "graph_id": graph_id,
                "delivery": item,
            },
        )
        for key, item in sorted(delivery_by_key.items())
    }

    scope_items: list[dict[str, Any]] = []
    for item in proposed_scope:
        node = graph_nodes[item["question_node_id"]]
        if (item["priority"] != "REQUIRED" or item["disposition"] != "INCLUDED") and not item[
            "inclusion_or_exclusion_reason"
        ].strip():
            raise DeliveryScopeContractError(
                "OPTIONAL or EXCLUDED scope requires an explicit reason"
            )
        keys = sorted(item["required_delivery_keys"])
        is_required_included = item["priority"] == "REQUIRED" and item["disposition"] == "INCLUDED"
        if is_required_included and not keys:
            raise DeliveryScopeContractError(
                "Required included scope must bind at least one delivery item"
            )
        if any(key not in delivery_by_key for key in keys):
            raise DeliveryScopeContractError("Scope item references an unknown delivery_key")
        if any(
            node["node_id"] not in delivery_by_key[key]["source_question_node_ids"] for key in keys
        ):
            raise DeliveryScopeContractError(
                "Scope item and delivery item bindings must be bidirectional"
            )
        if is_required_included and any(
            not delivery_by_key[key]["required_for_task_completion"] for key in keys
        ):
            raise DeliveryScopeContractError(
                "Every delivery bound to required included scope must be required"
            )
        if item["researcher_confirmation_required"] and not any(
            delivery_by_key[key]["human_acceptance_required"] for key in keys
        ):
            raise DeliveryScopeContractError(
                "Scope researcher confirmation requires a human-accepted delivery"
            )
        bindings = sorted(
            (
                {
                    **binding,
                    "join_fields": sorted(binding["join_fields"]),
                }
                for binding in item["expected_record_bindings"]
            ),
            key=_canonical_bytes,
        )
        if is_required_included and not bindings:
            raise DeliveryScopeContractError(
                "Required included scope must declare expected record bindings"
            )
        for binding in bindings:
            if (
                binding["claim_record_type"] not in _CLAIM_RECORD_TYPES
                or binding["producer_type"] not in _PRODUCER_TYPES
                or binding["question_node_id"] != node["node_id"]
            ):
                raise DeliveryScopeContractError(
                    "Expected record binding is invalid or belongs to another node"
                )
        scope_items.append(
            {
                "scope_item_id": _derived_id(
                    "scope",
                    {
                        "task_id": task_id,
                        "graph_id": graph_id,
                        "node_id": node["node_id"],
                    },
                ),
                "question_node_id": node["node_id"],
                "question": node["question"],
                "priority": item["priority"],
                "disposition": item["disposition"],
                "inclusion_or_exclusion_reason": item["inclusion_or_exclusion_reason"],
                "required_capability_classes": sorted(set(node["candidate_capability_classes"])),
                "required_delivery_item_ids": sorted(delivery_id_by_key[key] for key in keys),
                "expected_record_bindings": bindings,
                "researcher_confirmation_required": item["researcher_confirmation_required"],
            }
        )

    scope_id_by_node = {item["question_node_id"]: item["scope_item_id"] for item in scope_items}
    delivery_items: list[dict[str, Any]] = []
    for key, item in sorted(delivery_by_key.items()):
        source_nodes = item["source_question_node_ids"]
        if not source_nodes or any(node_id not in graph_nodes for node_id in source_nodes):
            raise DeliveryScopeContractError("Delivery item source questions are absent or unknown")
        for node_id in source_nodes:
            scope_item = next(
                candidate
                for candidate in proposed_scope
                if candidate["question_node_id"] == node_id
            )
            if key not in scope_item["required_delivery_keys"]:
                raise DeliveryScopeContractError(
                    "Delivery item and scope item bindings must be bidirectional"
                )
        if item["required_for_task_completion"] and not any(
            key in scope_item["required_delivery_keys"]
            and scope_item["priority"] == "REQUIRED"
            and scope_item["disposition"] == "INCLUDED"
            for scope_item in proposed_scope
        ):
            raise DeliveryScopeContractError(
                "Required delivery item must serve required included scope"
            )
        source_scope_proposals = [
            scope_item
            for scope_item in proposed_scope
            if scope_item["question_node_id"] in source_nodes
        ]
        criteria = item["acceptance_criteria"]
        if not criteria:
            raise DeliveryScopeContractError(
                "Every delivery item requires observable acceptance criteria"
            )
        criterion_keys = [criterion["criterion_key"] for criterion in criteria]
        if len(criterion_keys) != len(set(criterion_keys)):
            raise DeliveryScopeContractError(
                "Acceptance criterion keys must be unique within a delivery item"
            )
        for criterion in criteria:
            if criterion["criterion_type"] not in _CRITERION_TYPES:
                raise DeliveryScopeContractError("Unsupported acceptance criterion")
            _validate_criterion(
                criterion,
                item,
                source_scope_proposals,
            )
        has_human_criterion = any(
            criterion["criterion_type"] == "RESEARCHER_CONFIRMATION" for criterion in criteria
        )
        if item["human_acceptance_required"] != has_human_criterion:
            raise DeliveryScopeContractError(
                "Human acceptance flag and researcher criterion disagree"
            )
        delivery_items.append(
            {
                "delivery_item_id": delivery_id_by_key[key],
                "delivery_key": key,
                "delivery_type": item["delivery_type"],
                "description": item["description"],
                "required_for_task_completion": item["required_for_task_completion"],
                "source_scope_item_ids": sorted(
                    scope_id_by_node[node_id] for node_id in source_nodes
                ),
                "required_artifact_types": item["required_artifact_types"],
                "required_validator_ids": item["required_validator_ids"],
                "required_review_outcome": "APPROVED",
                "acceptance_criteria": [
                    {
                        "criterion_id": _derived_id(
                            "criterion",
                            {
                                "task_id": task_id,
                                "graph_id": graph_id,
                                "delivery_key": key,
                                **criterion,
                            },
                        ),
                        **criterion,
                    }
                    for criterion in criteria
                ],
                "human_acceptance_required": item["human_acceptance_required"],
            }
        )
    return scope_items, sorted(
        delivery_items,
        key=lambda item: item["delivery_item_id"],
    )


def _normalize_delivery_proposal(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **item,
        "source_question_node_ids": sorted(item["source_question_node_ids"]),
        "required_artifact_types": sorted(item["required_artifact_types"]),
        "required_validator_ids": sorted(item["required_validator_ids"]),
        "acceptance_criteria": sorted(
            (dict(criterion) for criterion in item["acceptance_criteria"]),
            key=lambda criterion: criterion["criterion_key"],
        ),
    }


def belongs_to_root_lineage(
    *,
    plan: ResearchPlanGraph,
    plan_by_id: Mapping[str, ResearchPlanGraph],
    root_plan_id: str,
) -> bool:
    current = plan
    visited: set[str] = set()
    while True:
        if current.plan_id in visited:
            raise DeliveryScopeContractError("ResearchPlanGraph lineage contains a cycle")
        visited.add(current.plan_id)
        if current.plan_id == root_plan_id:
            return True
        if current.parent_plan_id is None:
            return False
        parent = plan_by_id.get(current.parent_plan_id)
        if parent is None:
            raise DeliveryScopeContractError("ResearchPlanGraph lineage parent is absent")
        current = parent


def _select_root(
    *,
    plans: Sequence[ResearchPlanGraph],
    graph_id: str,
    review_id: str,
    selected_root_id: str,
    selection_reason: Any,
) -> tuple[ResearchPlanGraph, list[str]]:
    roots = [
        plan
        for plan in plans
        if plan.parent_plan_id is None and plan.graph_id == graph_id and plan.review_id == review_id
    ]
    selected = [plan for plan in roots if plan.plan_id == selected_root_id]
    if len(selected) != 1:
        raise DeliveryScopeContractError(
            "Selected root plan is absent or does not match bundle graph/review"
        )
    non_selected = sorted(plan.plan_id for plan in roots if plan.plan_id != selected_root_id)
    if non_selected and not (isinstance(selection_reason, str) and selection_reason.strip()):
        raise DeliveryScopeContractError(
            "Multiple matching roots require an explicit selection reason"
        )
    return selected[0], non_selected


def _completion_policy() -> dict[str, Any]:
    return {
        "all_required_included_scope_items_must_pass": True,
        "all_required_delivery_items_must_pass": True,
        "integrity_or_identity_failure_blocks_completion": True,
        "partial_report_allowed": True,
        "accepted_partial_terminal_status": "PARTIAL",
        "untested_hypothesis_not_auto_validated": True,
        "causal_claim_requires_independent_gate": True,
        "clinical_utility_requires_independent_gate": True,
        "clinical_recommendation_requires_independent_gate": True,
    }


def _change_policy() -> dict[str, Any]:
    return {
        "contracts_are_immutable": True,
        "scope_reduction_requires_new_version": True,
        "post_execution_scope_reduction_must_be_disclosed": True,
        "parent_child_fieldwise_comparison_required": True,
        "historical_terminal_status_must_not_be_rewritten": True,
    }


def _root_series_id(plan: ResearchPlanGraph) -> str:
    if plan.parent_plan_id is not None:
        raise DeliveryScopeContractError("Root plan must not have a parent")
    derived = derive_root_plan_series_id(
        task_id=plan.task_id,
        root_plan_id=plan.plan_id,
    )
    if plan.plan_series_id not in {None, derived}:
        raise DeliveryScopeContractError("Root plan_series_id is inconsistent")
    return derived


def _event_log_reference(runs_root: Path, relative_path: str) -> dict[str, Any]:
    path = runs_root / relative_path
    return _file_reference(
        runs_root=runs_root,
        path=path,
        artifact_type="work_node_event_log_prefix",
        media_type="application/x-ndjson",
    )


def _file_reference(
    *,
    runs_root: Path,
    path: Path,
    artifact_type: str,
    media_type: str,
) -> dict[str, Any]:
    try:
        candidate = path.absolute()
        relative = candidate.relative_to(runs_root)
        if ".." in relative.parts:
            raise DeliveryScopeContractError(f"Invalid {artifact_type} Artifact")
        current = runs_root
        for part in relative.parts:
            current /= part
            if current.is_symlink():
                raise DeliveryScopeContractError(f"Invalid {artifact_type} Artifact")
        if not candidate.is_file():
            raise DeliveryScopeContractError(f"Invalid {artifact_type} Artifact")
        content = candidate.read_bytes()
    except (OSError, ValueError) as error:
        raise DeliveryScopeContractError(f"Cannot bind {artifact_type} Artifact") from error
    if not content:
        raise DeliveryScopeContractError(f"Invalid {artifact_type} Artifact")
    return {
        "artifact_type": artifact_type,
        "relative_path": relative.as_posix(),
        "sha256": hashlib.sha256(content).hexdigest(),
        "byte_size": len(content),
        "media_type": media_type,
    }


def _contract_id(contract: Mapping[str, Any]) -> str:
    payload = _json_object(contract)
    payload["delivery_scope_contract_id"] = ""
    return f"delivery_scope_contract_{hashlib.sha256(_canonical_bytes(payload)).hexdigest()[:16]}"


def _derived_id(prefix: str, payload: Mapping[str, Any]) -> str:
    return f"{prefix}_{hashlib.sha256(_canonical_bytes(payload)).hexdigest()[:16]}"


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (RecursionError, TypeError, ValueError) as error:
        raise DeliveryScopeContractError("Delivery-scope payload is not strict JSON") from error


def _json_object(payload: Mapping[str, Any]) -> dict[str, Any]:
    try:
        normalized = json.loads(_canonical_bytes(payload))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise DeliveryScopeContractError("Delivery-scope payload is invalid JSON") from error
    if not isinstance(normalized, dict):
        raise DeliveryScopeContractError("Delivery-scope payload must be an object")
    return normalized


def _runtime_timestamp(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise DeliveryScopeContractError("Runtime clock must return an aware date-time")
    return _normalized_utc_datetime(
        value.astimezone(UTC).isoformat(),
        "created_at_utc",
    )


def _normalized_utc_datetime(value: str, field: str) -> str:
    _validate_utc_datetime(value, field)
    return _parse_datetime(value).astimezone(UTC).isoformat()


def _validate_utc_datetime(value: str, field: str) -> None:
    parsed = _parse_datetime(value)
    if "T" not in value or parsed.utcoffset() is None or parsed.utcoffset().total_seconds() != 0:
        raise DeliveryScopeContractError(f"{field} must be an ISO-8601 UTC date-time")


def _parse_datetime(value: str) -> datetime:
    try:
        return datetime.fromisoformat(value)
    except ValueError as error:
        raise DeliveryScopeContractError("Invalid ISO-8601 date-time") from error


def _validate_criterion(
    criterion: Mapping[str, Any],
    delivery_item: Mapping[str, Any],
    source_scope_proposals: Sequence[Mapping[str, Any]],
) -> None:
    criterion_type = criterion["criterion_type"]
    operator = criterion["operator"]
    expected = criterion["expected_value"]
    valid = {
        "ARTIFACT_PRESENT": operator == "EXISTS" and expected is True,
        "VALIDATOR_PASS": operator == "PASS" and expected is True,
        "MINIMUM_COUNT": (
            operator == "GTE"
            and isinstance(expected, int)
            and not isinstance(expected, bool)
            and expected >= 1
        ),
        "RESEARCHER_CONFIRMATION": operator == "EQ" and expected is True,
    }
    if not valid[criterion_type]:
        raise DeliveryScopeContractError(
            "Acceptance criterion type, operator, and expected value disagree"
        )
    if (
        criterion_type == "ARTIFACT_PRESENT"
        and criterion["target"] not in delivery_item["required_artifact_types"]
    ):
        raise DeliveryScopeContractError(
            "Artifact criterion target is not a required Artifact type"
        )
    if (
        criterion_type == "VALIDATOR_PASS"
        and criterion["target"] not in delivery_item["required_validator_ids"]
    ):
        raise DeliveryScopeContractError("Validator criterion target is not a required validator")
    if criterion_type == "MINIMUM_COUNT":
        per_scope_minimums = []
        for scope_item in source_scope_proposals:
            matching_bindings = [
                binding
                for binding in scope_item["expected_record_bindings"]
                if binding["claim_record_type"] == criterion["target"]
            ]
            if matching_bindings:
                per_scope_minimums.append(
                    max(binding["required_min_count"] for binding in matching_bindings)
                )
        if not per_scope_minimums:
            raise DeliveryScopeContractError(
                "Minimum-count target is not declared by a source scope item"
            )
        required_minimum = sum(per_scope_minimums)
        if expected < required_minimum:
            raise DeliveryScopeContractError(
                "Minimum-count criterion weakens its source scope binding"
            )
    if (
        criterion_type == "RESEARCHER_CONFIRMATION"
        and criterion["target"] not in _RESEARCHER_CONFIRMATION_TARGETS
    ):
        raise DeliveryScopeContractError("Researcher-confirmation target is not supported")
