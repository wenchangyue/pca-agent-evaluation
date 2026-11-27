"""Authorize exactly one Replanner successor from the complete replan gate."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.planning.builder import (
    CapabilitySelection,
    ResearchPlanBuilder,
    ResearchPlanError,
)
from pca_research_agent.planning.focus_store import (
    FocusedPlanCompilationStore,
    FocusedPlanCompilationStoreError,
)
from pca_research_agent.planning.models import (
    PlanStatus,
    ReplanTrigger,
    ResearchPlanGraph,
    WorkNodeStatus,
)
from pca_research_agent.planning.replan_authorization import (
    ReplanAuthorizationError,
    build_replan_authorization_record,
)
from pca_research_agent.planning.replan_candidate import (
    ReplanCandidate,
    ReplanCandidateBundle,
    ReplanCandidateError,
    ReplanCandidateStore,
)
from pca_research_agent.planning.replan_decision import (
    ReplanResearcherDecisionBundle,
    ReplanResearcherDecisionError,
    ReplanResearcherDecisionStore,
)
from pca_research_agent.planning.replan_review import (
    ReplanReviewBundle,
    ReplanReviewError,
    ReplanReviewStore,
)
from pca_research_agent.planning.replanner import (
    ReplanRequest,
    ResearchPlanReplanError,
    ResearchPlanReplanner,
)
from pca_research_agent.planning.store import (
    ResearchPlanStore,
    ResearchPlanStoreError,
)


class ReplanSuccessorAuthorizationError(RuntimeError):
    """Raised when the final unique-successor gate fails closed."""


@dataclass(frozen=True, slots=True)
class ReplanSuccessorAuthorizationResult:
    plan: ResearchPlanGraph
    replan_authorization: dict[str, Any]
    plan_artifact: dict[str, object]
    recovered_existing_successor: bool


class ReplanSuccessorAuthorizer:
    """Rebuild, revalidate, and persist one authorized successor atomically."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        workflow_registry: AnalysisWorkflowRegistry | None = None,
    ) -> None:
        self._runs_root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._workflow_registry = workflow_registry or AnalysisWorkflowRegistry(
            self._capability_registry
        )
        self._plans = ResearchPlanStore(self._runs_root)

    def authorize(
        self,
        *,
        task_id: str,
        replan_candidate_id: str,
        replan_researcher_decision_id: str,
    ) -> ReplanSuccessorAuthorizationResult:
        """Consume one exact approval without accepting caller-authored plan data."""

        try:
            with self._plans.lineage_lock(task_id=task_id):
                decision_bundle = self._decision_bundle(
                    task_id=task_id,
                    replan_candidate_id=replan_candidate_id,
                    replan_researcher_decision_id=(
                        replan_researcher_decision_id
                    ),
                    verify_current=False,
                )
                review_bundle = self._review_bundle(
                    decision_bundle,
                    verify_current=False,
                )
                candidate_bundle = self._candidate_bundle(
                    decision_bundle=decision_bundle,
                    review_bundle=review_bundle,
                    verify_current=False,
                )
                recovered = self._recover_existing_successor(
                    candidate_bundle=candidate_bundle,
                    review_bundle=review_bundle,
                    decision_bundle=decision_bundle,
                )
                if recovered is not None:
                    return recovered
                decision_bundle = self._decision_bundle(
                    task_id=task_id,
                    replan_candidate_id=replan_candidate_id,
                    replan_researcher_decision_id=(
                        replan_researcher_decision_id
                    ),
                    verify_current=True,
                )
                review_bundle = self._review_bundle(
                    decision_bundle,
                    verify_current=True,
                )
                candidate_bundle = self._candidate_bundle(
                    decision_bundle=decision_bundle,
                    review_bundle=review_bundle,
                    verify_current=True,
                )
                source_plan, final_candidate = self._rebuild_final_candidate(
                    candidate_bundle=candidate_bundle,
                    decision_bundle=decision_bundle,
                )
                authorization = build_replan_authorization_record(
                    task_id=task_id,
                    source_plan_id=source_plan.plan_id,
                    source_plan_version=source_plan.plan_version,
                    source_plan_sha256=candidate_bundle.candidate.source_plan_sha256,
                    source_plan_artifact=(
                        candidate_bundle.candidate.source_plan_artifact
                    ),
                    source_last_event_id=(
                        candidate_bundle.candidate.source_last_event_id
                    ),
                    source_work_node_id=(
                        candidate_bundle.candidate.source_work_node_id
                    ),
                    replan_trigger=candidate_bundle.candidate.trigger,
                    replan_reason=candidate_bundle.candidate.reason,
                    replan_candidate_id=replan_candidate_id,
                    replan_review_id=review_bundle.replan_review_id,
                    replan_researcher_decision_id=(
                        decision_bundle.replan_researcher_decision_id
                    ),
                    candidate_artifact=candidate_bundle.candidate_artifact,
                    candidate_artifact_index_artifact=(
                        candidate_bundle.artifact_index_artifact
                    ),
                    review_packet_artifact=review_bundle.packet_artifact,
                    review_artifact=review_bundle.review_artifact,
                    review_artifact_index_artifact=(
                        review_bundle.artifact_index_artifact
                    ),
                    decision_artifact=decision_bundle.decision_artifact,
                    decision_artifact_index_artifact=(
                        decision_bundle.artifact_index_artifact
                    ),
                    authorized_candidate_plan_id=final_candidate.plan_id,
                    authorized_candidate_plan_sha256=(
                        _plan_sha256(final_candidate)
                    ),
                    approved_experimental_capabilities=(
                        decision_bundle.decision.approved_experimental_capabilities
                    ),
                    researcher_id=decision_bundle.decision.researcher_id,
                )
                request = ReplanRequest(
                    task_id=task_id,
                    source_plan_id=source_plan.plan_id,
                    trigger=ReplanTrigger(candidate_bundle.candidate.trigger),
                    reason=candidate_bundle.candidate.reason,
                    requested_by=decision_bundle.decision.researcher_id,
                    source_work_node_id=(
                        candidate_bundle.candidate.source_work_node_id
                    ),
                )
                successor = ResearchPlanReplanner(self._runs_root).revise(
                    request=request,
                    candidate_plan=final_candidate,
                    replan_authorization=authorization,
                )
                if (
                    successor.schema_version != "4.0.0"
                    or successor.parent_plan_id != source_plan.plan_id
                    or successor.replan_authorization != authorization
                    or successor.status is not PlanStatus.READY
                    or successor.next_stage != "EXECUTION"
                    or not successor.can_execute
                ):
                    raise ReplanSuccessorAuthorizationError(
                        "Persisted successor differs from the exact authorization"
                    )
                return ReplanSuccessorAuthorizationResult(
                    plan=successor,
                    replan_authorization=authorization,
                    plan_artifact=self._plans.artifact_reference(
                        task_id=task_id,
                        plan_id=successor.plan_id,
                    ),
                    recovered_existing_successor=False,
                )
        except ReplanSuccessorAuthorizationError:
            raise
        except (
            AnalysisWorkflowRegistryError,
            FocusedPlanCompilationStoreError,
            KeyError,
            OSError,
            ReplanAuthorizationError,
            ReplanCandidateError,
            ReplanResearcherDecisionError,
            ReplanReviewError,
            ResearchPlanError,
            ResearchPlanReplanError,
            ResearchPlanStoreError,
            TypeError,
            ValueError,
        ) as error:
            raise ReplanSuccessorAuthorizationError(
                "Replan successor authorization failed closed"
            ) from error

    def _decision_bundle(
        self,
        *,
        task_id: str,
        replan_candidate_id: str,
        replan_researcher_decision_id: str,
        verify_current: bool,
    ) -> ReplanResearcherDecisionBundle:
        store = ReplanResearcherDecisionStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        bundle = store.load(
            task_id=task_id,
            replan_candidate_id=replan_candidate_id,
        )
        if verify_current:
            bundle = store.verify_current(bundle)
        decision = bundle.decision
        if (
            bundle.replan_researcher_decision_id
            != replan_researcher_decision_id
            or decision.action != "APPROVE_FOR_REPLANNER_VALIDATION"
            or decision.status != "REPLAN_SUCCESSOR_VALIDATION_REQUIRED"
            or (decision.schema_version, decision.next_stage)
            not in {
                (
                    "1.0.0",
                    "REPLAN_SUCCESSOR_AUTHORIZATION_NOT_IMPLEMENTED",
                ),
                ("1.1.0", "REPLAN_SUCCESSOR_AUTHORIZATION"),
            }
        ):
            raise ReplanSuccessorAuthorizationError(
                "Exact approved researcher decision is required"
            )
        return bundle

    def _review_bundle(
        self,
        decision_bundle: ReplanResearcherDecisionBundle,
        *,
        verify_current: bool,
    ) -> ReplanReviewBundle:
        store = ReplanReviewStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        bundle = store.load(
            task_id=decision_bundle.task_id,
            replan_review_id=decision_bundle.replan_review_id,
        )
        if verify_current:
            bundle = store.verify_current(bundle)
        if (
            bundle.review.replan_candidate_id
            != decision_bundle.decision.replan_candidate_id
            or bundle.review.overall_verdict != "APPROVE"
        ):
            raise ReplanSuccessorAuthorizationError(
                "Researcher decision does not bind an approved exact review"
            )
        return bundle

    def _candidate_bundle(
        self,
        *,
        decision_bundle: ReplanResearcherDecisionBundle,
        review_bundle: ReplanReviewBundle,
        verify_current: bool,
    ) -> ReplanCandidateBundle:
        store = ReplanCandidateStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        bundle = store.load(
            task_id=decision_bundle.task_id,
            replan_candidate_id=(
                decision_bundle.decision.replan_candidate_id
            ),
        )
        if verify_current:
            bundle = store.verify_current(bundle)
        if (
            bundle.replan_candidate_id
            != review_bundle.review.replan_candidate_id
            or review_bundle.packet["candidate_artifact"]
            != bundle.candidate_artifact
        ):
            raise ReplanSuccessorAuthorizationError(
                "Review does not bind the exact current candidate Artifact"
            )
        return bundle

    def _recover_existing_successor(
        self,
        *,
        candidate_bundle: ReplanCandidateBundle,
        review_bundle: ReplanReviewBundle,
        decision_bundle: ReplanResearcherDecisionBundle,
    ) -> ReplanSuccessorAuthorizationResult | None:
        candidate = candidate_bundle.candidate
        children = self._plans.children(
            task_id=candidate.task_id,
            plan_id=candidate.source_plan_id,
        )
        if not children:
            return None
        if len(children) != 1:
            raise ReplanSuccessorAuthorizationError(
                "Source plan has more than one persisted child"
            )
        child = children[0]
        authorization = child.replan_authorization
        decision = decision_bundle.decision
        if (
            child.schema_version != "4.0.0"
            or authorization is None
            or child.parent_plan_id != candidate.source_plan_id
            or child.parent_plan_version != candidate.source_plan_version
            or child.source_last_event_id != candidate.source_last_event_id
            or child.source_work_node_id != candidate.source_work_node_id
            or child.replan_trigger is None
            or child.replan_trigger.value != candidate.trigger
            or child.replan_reason != candidate.reason
            or child.replanned_by != decision.researcher_id
            or authorization["task_id"] != candidate.task_id
            or authorization["source_plan_sha256"] != candidate.source_plan_sha256
            or authorization["source_plan_artifact"]
            != candidate.source_plan_artifact
            or authorization["replan_candidate_id"]
            != candidate.replan_candidate_id
            or authorization["replan_review_id"]
            != review_bundle.replan_review_id
            or authorization["replan_researcher_decision_id"]
            != decision_bundle.replan_researcher_decision_id
            or authorization["candidate_artifact"]
            != candidate_bundle.candidate_artifact
            or authorization["candidate_artifact_index_artifact"]
            != candidate_bundle.artifact_index_artifact
            or authorization["review_packet_artifact"]
            != review_bundle.packet_artifact
            or authorization["review_artifact"]
            != review_bundle.review_artifact
            or authorization["review_artifact_index_artifact"]
            != review_bundle.artifact_index_artifact
            or authorization["decision_artifact"]
            != decision_bundle.decision_artifact
            or authorization["decision_artifact_index_artifact"]
            != decision_bundle.artifact_index_artifact
            or authorization["approved_experimental_capabilities"]
            != list(decision.approved_experimental_capabilities)
            or authorization["authorized_candidate_plan_id"]
            != candidate.fresh_candidate_plan.plan_id
            or authorization["researcher_id"] != decision.researcher_id
        ):
            raise ReplanSuccessorAuthorizationError(
                "Existing child differs from this exact replan authorization"
            )
        _, rebuilt_candidate = self._rebuild_final_candidate(
            candidate_bundle=candidate_bundle,
            decision_bundle=decision_bundle,
        )
        if (
            authorization["authorized_candidate_plan_id"]
            != rebuilt_candidate.plan_id
            or authorization["authorized_candidate_plan_sha256"]
            != _plan_sha256(rebuilt_candidate)
        ):
            raise ReplanSuccessorAuthorizationError(
                "Recovered successor differs from current Runtime validation"
            )
        return ReplanSuccessorAuthorizationResult(
            plan=child,
            replan_authorization=authorization,
            plan_artifact=self._plans.artifact_reference(
                task_id=candidate.task_id,
                plan_id=child.plan_id,
            ),
            recovered_existing_successor=True,
        )

    def _rebuild_final_candidate(
        self,
        *,
        candidate_bundle: ReplanCandidateBundle,
        decision_bundle: ReplanResearcherDecisionBundle,
    ) -> tuple[ResearchPlanGraph, ResearchPlanGraph]:
        candidate = candidate_bundle.candidate
        focused_store = FocusedPlanCompilationStore(
            self._runs_root,
            capability_registry=self._capability_registry,
            workflow_registry=self._workflow_registry,
        )
        focused = focused_store.verify_current(
            focused_store.load(
                task_id=candidate.task_id,
                focused_plan_compilation_id=(
                    candidate.source_focused_plan_compilation_id
                ),
            )
        )
        source = self._plans.load(
            task_id=candidate.task_id,
            plan_id=candidate.source_plan_id,
        )
        if (
            focused.result.plan != source
            or source.plan_version != candidate.source_plan_version
            or focused.artifact_index_artifact
            != candidate.source_focused_plan_compilation_artifact
            or self._plans.artifact_reference(
                task_id=source.task_id,
                plan_id=source.plan_id,
            )
            != candidate.source_plan_artifact
            or _plan_sha256(source) != candidate.source_plan_sha256
        ):
            raise ReplanSuccessorAuthorizationError(
                "Candidate source differs from the exact current focused plan"
            )
        selections = tuple(
            CapabilitySelection(
                node_id=item.node_id,
                capability_id=item.selected_capability_id,
                version=item.selected_version,
            )
            for item in candidate.selection_decisions
        )
        approvals = set(
            decision_bundle.decision.approved_experimental_capabilities
        )
        source_by_key = {
            (node.question_node_id, node.capability_class): node
            for node in source.nodes
        }
        for item in candidate.selection_decisions:
            source_node = source_by_key[(item.node_id, item.capability_class)]
            if (
                item.selected_requires_approval
                and not item.changed
                and source_node.approval_status == "APPROVED"
            ):
                approvals.add(
                    f"{item.selected_capability_id}@{item.selected_version}"
                )
        final_candidate = ResearchPlanBuilder(
            self._capability_registry
        ).build(
            task_id=candidate.task_id,
            graph=focused.result.candidate.focused_graph,
            review=focused.result.review_receipt.scientific_review,
            selections=selections,
            experimental_approvals=tuple(sorted(approvals)),
        )
        self._validate_final_candidate(candidate, final_candidate)
        for node in final_candidate.nodes:
            registration = self._workflow_registry.by_capability(
                node.capability_id,
                node.capability_version,
            )
            if (
                registration.workflow_id != node.capability_id
                or registration.workflow_version != node.capability_version
                or node.adapter != registration.adapter
            ):
                raise ReplanSuccessorAuthorizationError(
                    "Final candidate differs from its exact workflow registration"
                )
        return source, final_candidate

    @staticmethod
    def _validate_final_candidate(
        candidate: ReplanCandidate,
        final_candidate: ResearchPlanGraph,
    ) -> None:
        frozen = candidate.fresh_candidate_plan
        frozen_by_id = {node.work_node_id: node for node in frozen.nodes}
        final_by_id = {node.work_node_id: node for node in final_candidate.nodes}
        if (
            final_candidate.plan_id != frozen.plan_id
            or set(final_by_id) != set(frozen_by_id)
            or final_candidate.edges != frozen.edges
            or final_candidate.graph_id != frozen.graph_id
            or final_candidate.review_id != frozen.review_id
            or final_candidate.retrieval_id != frozen.retrieval_id
            or final_candidate.registry_version != frozen.registry_version
            or final_candidate.global_stop_conditions
            != frozen.global_stop_conditions
            or final_candidate.coverage_budget != frozen.coverage_budget
        ):
            raise ReplanSuccessorAuthorizationError(
                "Final candidate changed fields outside experimental approval"
            )
        for node_id, node in final_by_id.items():
            frozen_node = frozen_by_id[node_id]
            if replace(
                node,
                approval_status=frozen_node.approval_status,
                status=frozen_node.status,
            ) != frozen_node:
                raise ReplanSuccessorAuthorizationError(
                    "Final candidate WorkNode differs outside approval status"
                )
        if (
            final_candidate.status is not PlanStatus.READY
            or final_candidate.next_stage != "EXECUTION"
            or not final_candidate.can_execute
            or final_candidate.warnings
            or any(
                node.status is not WorkNodeStatus.READY
                or node.approval_status != "APPROVED"
                for node in final_candidate.nodes
            )
        ):
            raise ReplanSuccessorAuthorizationError(
                "Final candidate is not fully READY for Replanner validation"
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
