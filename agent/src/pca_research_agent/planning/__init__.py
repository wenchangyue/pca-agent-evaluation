"""Research-plan construction, persistence, and execution contracts.

Exports are resolved lazily to keep model-only imports independent from replanning
and task-completion runtime initialization.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORT_MODULES = {
    "CapabilitySelection": "pca_research_agent.planning.builder",
    "EvidenceAwareNodeCandidateStatus": (
        "pca_research_agent.planning.evidence_plan_candidate"
    ),
    "EvidenceAwarePlanCandidateCompiler": (
        "pca_research_agent.planning.evidence_plan_candidate"
    ),
    "EvidenceAwarePlanCandidateError": (
        "pca_research_agent.planning.evidence_plan_candidate"
    ),
    "EvidenceAwarePlanCandidateRequest": (
        "pca_research_agent.planning.evidence_plan_candidate"
    ),
    "evidence_aware_plan_candidate_request_from_payload": (
        "pca_research_agent.planning.evidence_plan_candidate"
    ),
    "EvidenceCompletionDecisionReference": (
        "pca_research_agent.planning.evidence_plan_candidate"
    ),
    "EvidencePlanScientificReviewError": (
        "pca_research_agent.planning.evidence_plan_review"
    ),
    "EvidencePlanScientificReviewWorkflow": (
        "pca_research_agent.planning.evidence_plan_review"
    ),
    "EvidencePlanResearcherApprovalError": (
        "pca_research_agent.planning.evidence_plan_researcher_approval"
    ),
    "EvidencePlanResearcherApprovalGate": (
        "pca_research_agent.planning.evidence_plan_researcher_approval"
    ),
    "ResearchPlanBuilder": "pca_research_agent.planning.builder",
    "ResearchPlanError": "pca_research_agent.planning.builder",
    "InheritedCompletionRecord": "pca_research_agent.planning.models",
    "PlanChangeSummary": "pca_research_agent.planning.models",
    "PlanStatus": "pca_research_agent.planning.models",
    "ReplanTrigger": "pca_research_agent.planning.models",
    "ResearchPlanGraph": "pca_research_agent.planning.models",
    "WorkNode": "pca_research_agent.planning.models",
    "WorkNodeStatus": "pca_research_agent.planning.models",
    "derive_plan_change_summary": "pca_research_agent.planning.models",
    "derive_revision_plan_id": "pca_research_agent.planning.models",
    "ReplanRequest": "pca_research_agent.planning.replanner",
    "ResearchPlanReplanError": "pca_research_agent.planning.replanner",
    "ResearchPlanReplanner": "pca_research_agent.planning.replanner",
    "ReplanAuthoringReadinessBundle": (
        "pca_research_agent.planning.replan_authoring"
    ),
    "ReplanAuthoringReadinessError": (
        "pca_research_agent.planning.replan_authoring"
    ),
    "ReplanAuthoringReadinessPacketBuilder": (
        "pca_research_agent.planning.replan_authoring"
    ),
    "ReplanAuthoringReadinessStore": (
        "pca_research_agent.planning.replan_authoring"
    ),
    "ReplanCandidate": "pca_research_agent.planning.replan_candidate",
    "ReplanCandidateBundle": "pca_research_agent.planning.replan_candidate",
    "ReplanCandidateCompiler": "pca_research_agent.planning.replan_candidate",
    "ReplanCandidateError": "pca_research_agent.planning.replan_candidate",
    "ReplanCandidateStore": "pca_research_agent.planning.replan_candidate",
    "ReplanCapabilitySelection": (
        "pca_research_agent.planning.replan_candidate"
    ),
    "ReplanDimensionReview": "pca_research_agent.planning.replan_review",
    "ReplanReview": "pca_research_agent.planning.replan_review",
    "ReplanReviewBundle": "pca_research_agent.planning.replan_review",
    "ReplanReviewError": "pca_research_agent.planning.replan_review",
    "ReplanReviewPacketBuilder": "pca_research_agent.planning.replan_review",
    "ReplanReviewer": "pca_research_agent.planning.replan_review",
    "ReplanReviewStore": "pca_research_agent.planning.replan_review",
    "OpenAIReplanRecommendationError": (
        "pca_research_agent.planning.replan_recommendation"
    ),
    "OpenAIReplanRecommendationOrchestrator": (
        "pca_research_agent.planning.replan_recommendation"
    ),
    "ReplanRecommendationNotReadyError": (
        "pca_research_agent.planning.replan_recommendation"
    ),
    "LockedPlanHistory": "pca_research_agent.planning.runtime",
    "PlanExecutionState": "pca_research_agent.planning.runtime",
    "PlanExecutionStore": "pca_research_agent.planning.runtime",
    "PlanRuntimeStatus": "pca_research_agent.planning.runtime",
    "WorkNodeEvent": "pca_research_agent.planning.runtime",
    "WorkNodeEventType": "pca_research_agent.planning.runtime",
    "WorkNodeRuntimeState": "pca_research_agent.planning.runtime",
    "WorkNodeRuntimeStatus": "pca_research_agent.planning.runtime",
    "ResearchPlanStore": "pca_research_agent.planning.store",
}

__all__ = [
    "CapabilitySelection",
    "EvidenceAwareNodeCandidateStatus",
    "EvidenceAwarePlanCandidateCompiler",
    "EvidenceAwarePlanCandidateError",
    "EvidenceAwarePlanCandidateRequest",
    "EvidenceCompletionDecisionReference",
    "EvidencePlanResearcherApprovalError",
    "EvidencePlanResearcherApprovalGate",
    "EvidencePlanScientificReviewError",
    "EvidencePlanScientificReviewWorkflow",
    "InheritedCompletionRecord",
    "LockedPlanHistory",
    "OpenAIReplanRecommendationError",
    "OpenAIReplanRecommendationOrchestrator",
    "PlanChangeSummary",
    "PlanExecutionState",
    "PlanExecutionStore",
    "PlanRuntimeStatus",
    "PlanStatus",
    "ReplanAuthoringReadinessBundle",
    "ReplanAuthoringReadinessError",
    "ReplanAuthoringReadinessPacketBuilder",
    "ReplanAuthoringReadinessStore",
    "ReplanCandidate",
    "ReplanCandidateBundle",
    "ReplanCandidateCompiler",
    "ReplanCandidateError",
    "ReplanCandidateStore",
    "ReplanCapabilitySelection",
    "ReplanDimensionReview",
    "ReplanRecommendationNotReadyError",
    "ReplanRequest",
    "ReplanReview",
    "ReplanReviewBundle",
    "ReplanReviewError",
    "ReplanReviewPacketBuilder",
    "ReplanReviewStore",
    "ReplanReviewer",
    "ReplanTrigger",
    "ResearchPlanBuilder",
    "ResearchPlanError",
    "ResearchPlanGraph",
    "ResearchPlanReplanError",
    "ResearchPlanReplanner",
    "ResearchPlanStore",
    "WorkNode",
    "WorkNodeEvent",
    "WorkNodeEventType",
    "WorkNodeRuntimeState",
    "WorkNodeRuntimeStatus",
    "WorkNodeStatus",
    "derive_plan_change_summary",
    "derive_revision_plan_id",
    "evidence_aware_plan_candidate_request_from_payload",
]


def __getattr__(name: str) -> Any:
    try:
        module_name = _EXPORT_MODULES[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
