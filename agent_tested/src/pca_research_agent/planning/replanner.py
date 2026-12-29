"""Create immutable ResearchPlanGraph revisions with auditable lineage."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pca_research_agent.planning.models import (
    ReplanTrigger,
    ResearchPlanGraph,
    derive_plan_change_summary,
    derive_revision_plan_id,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.replan_authorization import (
    ReplanAuthorizationError,
    validate_replan_authorization_record,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionError,
    PlanExecutionState,
    PlanExecutionStore,
    WorkNodeEvent,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.scope_binding import (
    ApprovedDeliveryScope,
    PlanScopeBindingError,
    load_approved_delivery_scope,
    plan_delivery_scope_identity,
    validate_delivery_scope_transition,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)


class ResearchPlanReplanError(RuntimeError):
    """Raised when a plan revision cannot be created safely."""


@dataclass(frozen=True, slots=True)
class ReplanRequest:
    task_id: str
    source_plan_id: str
    trigger: ReplanTrigger
    reason: str
    requested_by: str
    source_work_node_id: str | None = None
    delivery_scope_contract_id: str | None = None


class ResearchPlanReplanner:
    """Persist one child version without changing its source plan."""

    def __init__(self, runs_root: Path) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._plans = ResearchPlanStore(self._runs_root)
        self._execution = PlanExecutionStore(self._runs_root)

    def revise(
        self,
        *,
        request: ReplanRequest,
        candidate_plan: ResearchPlanGraph,
        replan_authorization: Mapping[str, Any] | None = None,
    ) -> ResearchPlanGraph:
        reason = _required_text(request.reason, "reason")
        requested_by = _required_text(request.requested_by, "requested_by")
        if candidate_plan.task_id != request.task_id:
            raise ResearchPlanReplanError("Candidate plan does not belong to the requested task")
        if (
            candidate_plan.schema_version != "1.0.0"
            or candidate_plan.plan_version != 1
            or candidate_plan.parent_plan_id is not None
            or any(
                value is not None
                for value in (
                    candidate_plan.plan_series_id,
                    candidate_plan.parent_plan_version,
                    candidate_plan.replan_trigger,
                    candidate_plan.replan_reason,
                    candidate_plan.replanned_by,
                    candidate_plan.source_work_node_id,
                    candidate_plan.source_last_event_id,
                    candidate_plan.change_summary,
                    candidate_plan.delivery_scope_contract_id,
                    candidate_plan.delivery_scope_version,
                    candidate_plan.delivery_scope_contract_artifact,
                    candidate_plan.delivery_scope_approval_id,
                    candidate_plan.delivery_scope_approval_artifact,
                    candidate_plan.replan_authorization,
                )
            )
            or candidate_plan.inherited_completion_records
        ):
            raise ResearchPlanReplanError("Candidate must be a fresh ResearchPlanBuilder output")

        authorization: dict[str, Any] | None = None
        if replan_authorization is not None:
            try:
                authorization = validate_replan_authorization_record(
                    replan_authorization
                )
            except ReplanAuthorizationError as error:
                raise ResearchPlanReplanError(str(error)) from error
            if request.delivery_scope_contract_id is not None:
                raise ResearchPlanReplanError(
                    "v0 successor authorization cannot change delivery scope"
                )

        target_scope: ApprovedDeliveryScope | None = None
        try:
            if request.delivery_scope_contract_id is not None:
                target_scope = load_approved_delivery_scope(
                    self._runs_root,
                    task_id=request.task_id,
                    delivery_scope_contract_id=request.delivery_scope_contract_id,
                )
            with self._plans.lineage_lock(task_id=request.task_id):
                source = self._plans.load(
                    task_id=request.task_id,
                    plan_id=request.source_plan_id,
                )
                if (
                    source.delivery_scope_contract_id is not None
                    and target_scope is None
                ):
                    raise ResearchPlanReplanError(
                        "A contract-bound ResearchPlanGraph cannot be revised "
                        "without a delivery-scope contract"
                    )
                if target_scope is not None:
                    validate_delivery_scope_transition(
                        self._runs_root,
                        source_plan=source,
                        target=target_scope,
                    )
                series_id = source.plan_series_id or derive_root_plan_series_id(
                    task_id=source.task_id,
                    root_plan_id=source.plan_id,
                )
                with self._execution.locked_history(
                    task_id=request.task_id,
                    plan_id=source.plan_id,
                ) as (_, state, events):
                    if any(node.status is WorkNodeRuntimeStatus.RUNNING for node in state.nodes):
                        raise ResearchPlanReplanError(
                            "Cannot revise a plan while a WorkNode is RUNNING"
                        )
                    self.validate_trigger(request, source, state)
                    if authorization is not None:
                        _validate_authorized_revision(
                            source=source,
                            candidate=candidate_plan,
                            request=request,
                            state=state,
                            authorization=authorization,
                            reason=reason,
                            requested_by=requested_by,
                        )
                    revision = self._build_revision(
                        source=source,
                        candidate=candidate_plan,
                        request=request,
                        reason=reason,
                        requested_by=requested_by,
                        series_id=series_id,
                        target_scope=target_scope,
                        source_state=state,
                        source_events=events,
                        authorization=authorization,
                    )
                    revision = replace(
                        revision,
                        source_last_event_id=state.last_event_id,
                    )
                    revision = replace(
                        revision,
                        plan_id=derive_revision_plan_id(revision),
                    )
                    existing_children = self._plans.children(
                        task_id=request.task_id,
                        plan_id=source.plan_id,
                    )
                    if existing_children:
                        if len(existing_children) == 1 and existing_children[0] == revision:
                            return existing_children[0]
                        raise ResearchPlanReplanError(
                            "Source plan is stale because it already has a child version"
                        )
                    self._plans.persist(revision)
                    return revision
        except (
            ResearchPlanStoreError,
            PlanExecutionError,
            PlanScopeBindingError,
        ) as error:
            raise ResearchPlanReplanError(str(error)) from error

    def _build_revision(
        self,
        *,
        source: ResearchPlanGraph,
        candidate: ResearchPlanGraph,
        request: ReplanRequest,
        reason: str,
        requested_by: str,
        series_id: str,
        target_scope: ApprovedDeliveryScope | None,
        source_state: PlanExecutionState,
        source_events: tuple[WorkNodeEvent, ...],
        authorization: dict[str, Any] | None,
    ) -> ResearchPlanGraph:
        change_summary = derive_plan_change_summary(
            source.nodes,
            candidate.nodes,
        )
        if not _substantively_changed(source, candidate):
            raise ResearchPlanReplanError("Candidate plan does not contain a substantive change")
        revision = replace(
            candidate,
            schema_version="2.0.0",
            plan_id="plan_0000000000000000",
            plan_version=source.plan_version + 1,
            plan_series_id=series_id,
            parent_plan_id=source.plan_id,
            parent_plan_version=source.plan_version,
            replan_trigger=request.trigger,
            replan_reason=reason,
            replanned_by=requested_by,
            source_work_node_id=request.source_work_node_id,
            source_last_event_id=None,
            change_summary=change_summary,
        )
        if target_scope is not None:
            revision = replace(
                revision,
                schema_version="3.0.0",
                **plan_delivery_scope_identity(target_scope),
            )
            revision = replace(
                revision,
                inherited_completion_records=(
                    self._execution.build_inherited_completion_records(
                        source_plan=source,
                        candidate_plan=revision,
                        source_state=source_state,
                        source_events=source_events,
                        target_scope=target_scope,
                    )
                ),
            )
        elif authorization is not None:
            revision = replace(
                revision,
                schema_version="4.0.0",
                replan_authorization=dict(authorization),
            )
        return revision

    @staticmethod
    def validate_trigger(
        request: ReplanRequest,
        source: ResearchPlanGraph,
        state: PlanExecutionState,
    ) -> None:
        """Validate one trigger against an integrity-checked source snapshot."""
        node_id = request.source_work_node_id
        if (
            request.trigger
            in {
                ReplanTrigger.WORK_NODE_FAILURE,
                ReplanTrigger.SCIENTIFIC_REVIEW_REVISION,
                ReplanTrigger.CAPABILITY_SUBSTITUTION,
            }
            and node_id is None
        ):
            raise ResearchPlanReplanError(f"{request.trigger.value} requires source_work_node_id")
        if node_id is None:
            return
        if node_id not in {node.work_node_id for node in source.nodes}:
            raise ResearchPlanReplanError("source_work_node_id is absent from source plan")
        runtime_node = state.node(node_id)
        if request.trigger is ReplanTrigger.WORK_NODE_FAILURE and runtime_node.status not in {
            WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            WorkNodeRuntimeStatus.BLOCKED,
        }:
            raise ResearchPlanReplanError(
                "WORK_NODE_FAILURE requires a failed or blocked source WorkNode"
            )
        if (
            request.trigger is ReplanTrigger.SCIENTIFIC_REVIEW_REVISION
            and runtime_node.status is not WorkNodeRuntimeStatus.REVISION_REQUIRED
        ):
            raise ResearchPlanReplanError(
                "SCIENTIFIC_REVIEW_REVISION requires REVISION_REQUIRED state"
            )


def _substantively_changed(
    source: ResearchPlanGraph,
    candidate: ResearchPlanGraph,
) -> bool:
    ignored = {
        "schema_version",
        "plan_id",
        "plan_version",
        "plan_series_id",
        "parent_plan_id",
        "parent_plan_version",
        "replan_trigger",
        "replan_reason",
        "replanned_by",
        "source_work_node_id",
        "source_last_event_id",
        "change_summary",
        "delivery_scope_contract_id",
        "delivery_scope_version",
        "delivery_scope_contract_artifact",
        "delivery_scope_approval_id",
        "delivery_scope_approval_artifact",
        "inherited_completion_records",
        "replan_authorization",
    }
    source_payload = source.to_dict()
    candidate_payload = candidate.to_dict()
    non_substantive = {
        "status",
        "next_stage",
        "warnings",
        "can_execute",
    }
    return any(
        source_payload.get(key) != candidate_payload.get(key)
        for key in set(source_payload) | set(candidate_payload)
        if key not in ignored | non_substantive
    )


def _required_text(value: str, field: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ResearchPlanReplanError(f"{field} must not be empty")
    if len(normalized) > 2000:
        raise ResearchPlanReplanError(f"{field} is too long")
    return normalized


def _validate_authorized_revision(
    *,
    source: ResearchPlanGraph,
    candidate: ResearchPlanGraph,
    request: ReplanRequest,
    state: PlanExecutionState,
    authorization: Mapping[str, Any],
    reason: str,
    requested_by: str,
) -> None:
    if source.delivery_scope_contract_id is not None:
        raise ResearchPlanReplanError(
            "v0 successor authorization does not support contract-bound plans"
        )
    if (
        candidate.status.value != "READY"
        or candidate.next_stage != "EXECUTION"
        or not candidate.can_execute
        or candidate.warnings
        or any(node.status.value != "READY" for node in candidate.nodes)
        or any(node.approval_status != "APPROVED" for node in candidate.nodes)
    ):
        raise ResearchPlanReplanError(
            "Authorized successor candidate must be fully READY"
        )
    if (
        authorization["task_id"] != request.task_id
        or authorization["source_plan_id"] != source.plan_id
        or authorization["source_plan_version"] != source.plan_version
        or authorization["source_last_event_id"] != state.last_event_id
        or authorization["source_work_node_id"] != request.source_work_node_id
        or authorization["replan_trigger"] != request.trigger.value
        or authorization["replan_reason"] != reason
        or authorization["researcher_id"] != requested_by
        or authorization["source_plan_sha256"] != _plan_sha256(source)
        or authorization["authorized_candidate_plan_id"] != candidate.plan_id
        or authorization["authorized_candidate_plan_sha256"]
        != _plan_sha256(candidate)
    ):
        raise ResearchPlanReplanError(
            "Replan authorization differs from the exact revision inputs"
        )
    _validate_bounded_reselection(source=source, candidate=candidate)
    source_by_key = {
        (node.question_node_id, node.capability_class): node
        for node in source.nodes
    }
    required_approvals: set[str] = set()
    for node in candidate.nodes:
        if node.maturity != "EXPERIMENTAL":
            continue
        source_node = source_by_key[(node.question_node_id, node.capability_class)]
        retained = (
            source_node.capability_id == node.capability_id
            and source_node.capability_version == node.capability_version
            and source_node.approval_status == "APPROVED"
        )
        if not retained:
            required_approvals.add(
                f"{node.capability_id}@{node.capability_version}"
            )
    if authorization["approved_experimental_capabilities"] != sorted(
        required_approvals
    ):
        raise ResearchPlanReplanError(
            "Researcher approval list differs from the exact experimental boundary"
        )


def _validate_bounded_reselection(
    *, source: ResearchPlanGraph, candidate: ResearchPlanGraph
) -> None:
    source_by_key = {
        (node.question_node_id, node.capability_class): node
        for node in source.nodes
    }
    candidate_by_key = {
        (node.question_node_id, node.capability_class): node
        for node in candidate.nodes
    }
    if (
        len(source_by_key) != len(source.nodes)
        or len(candidate_by_key) != len(candidate.nodes)
        or set(source_by_key) != set(candidate_by_key)
        or candidate.graph_id != source.graph_id
        or candidate.review_id != source.review_id
        or candidate.retrieval_id != source.retrieval_id
        or candidate.registry_version != source.registry_version
        or candidate.coverage_budget != source.coverage_budget
        or candidate.global_stop_conditions != source.global_stop_conditions
    ):
        raise ResearchPlanReplanError(
            "Authorized successor changed a forbidden source-plan field"
        )
    source_work_to_key = {
        node.work_node_id: key for key, node in source_by_key.items()
    }
    candidate_work_to_key = {
        node.work_node_id: key for key, node in candidate_by_key.items()
    }
    try:
        source_dependencies = {
            key: tuple(sorted(source_work_to_key[item] for item in node.dependencies))
            for key, node in source_by_key.items()
        }
        candidate_dependencies = {
            key: tuple(
                sorted(candidate_work_to_key[item] for item in node.dependencies)
            )
            for key, node in candidate_by_key.items()
        }
    except KeyError as error:
        raise ResearchPlanReplanError(
            "Authorized successor has an out-of-scope dependency"
        ) from error
    if source_dependencies != candidate_dependencies or any(
        source_by_key[key].question != candidate_by_key[key].question
        for key in source_by_key
    ):
        raise ResearchPlanReplanError(
            "Authorized successor changed question text or dependency topology"
        )


def _plan_sha256(plan: ResearchPlanGraph) -> str:
    content = (
        json.dumps(
            plan.to_dict(),
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n"
    )
    return hashlib.sha256(content).hexdigest()
