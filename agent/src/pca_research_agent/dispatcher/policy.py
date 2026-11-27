"""Map a semantic assessment to a runtime route."""

from __future__ import annotations

from dataclasses import dataclass

from pca_research_agent.dispatcher.models import (
    DecisionSource,
    DispatchDecision,
    DispatchRequest,
    DispatchRoute,
    DispatchStatus,
    RequestKind,
    ScopeStatus,
    SemanticAssessment,
)


@dataclass(frozen=True, slots=True)
class _RoutePolicy:
    route: DispatchRoute
    requires_llm: bool
    requires_tools: bool
    requires_scientific_decomposition: bool
    next_stage: str


_POLICIES = {
    RequestKind.PROJECT_CONTROL: _RoutePolicy(
        route=DispatchRoute.PROJECT_CONTROL,
        requires_llm=False,
        requires_tools=False,
        requires_scientific_decomposition=False,
        next_stage="PROJECT_COMMAND_HANDLER",
    ),
    RequestKind.BRIEF_EXPLANATION: _RoutePolicy(
        route=DispatchRoute.BRIEF_EXPLANATION,
        requires_llm=True,
        requires_tools=False,
        requires_scientific_decomposition=False,
        next_stage="BRIEF_RESEARCHER_RESPONSE",
    ),
    RequestKind.EXPERT_KNOWLEDGE: _RoutePolicy(
        route=DispatchRoute.EXPERT_EVIDENCE_QA,
        requires_llm=True,
        requires_tools=True,
        requires_scientific_decomposition=False,
        next_stage="EVIDENCE_ENGINE",
    ),
    RequestKind.BROAD_RESEARCH: _RoutePolicy(
        route=DispatchRoute.SCIENTIFIC_DECOMPOSITION,
        requires_llm=True,
        requires_tools=False,
        requires_scientific_decomposition=True,
        next_stage="SCIENTIFIC_DECOMPOSER",
    ),
    RequestKind.ANALYSIS_TASK: _RoutePolicy(
        route=DispatchRoute.ANALYSIS_PLANNING,
        requires_llm=True,
        requires_tools=True,
        requires_scientific_decomposition=True,
        next_stage="ANALYSIS_INTENT_RESOLVER",
    ),
    RequestKind.END_TO_END_RESEARCH: _RoutePolicy(
        route=DispatchRoute.END_TO_END_RESEARCH,
        requires_llm=True,
        requires_tools=True,
        requires_scientific_decomposition=True,
        next_stage="SCIENTIFIC_DECOMPOSER",
    ),
}


def route_assessment(
    request: DispatchRequest,
    normalized_text: str,
    assessment: SemanticAssessment,
) -> DispatchDecision:
    if assessment.request_kind is RequestKind.AMBIGUOUS:
        return DispatchDecision(
            schema_version="1.1.0",
            status=DispatchStatus.NEEDS_MODEL_CLASSIFICATION,
            route=DispatchRoute.MODEL_CLASSIFICATION_REQUIRED,
            scope_status=ScopeStatus.UNRESOLVED,
            request_kind=RequestKind.AMBIGUOUS,
            decision_source=assessment.source,
            raw_text=request.raw_text,
            normalized_text=normalized_text,
            confidence=assessment.confidence,
            reasons=assessment.rationale,
            subject_types=assessment.subject_types,
            suggested_playbooks=assessment.suggested_playbooks,
            requires_llm=True,
            clarification_question=None,
            next_stage="SEMANTIC_CLASSIFIER",
            metadata={"semantic_classifier_status": "DEVELOPMENT_FALLBACK"},
        )

    policy = _POLICIES[assessment.request_kind]
    return DispatchDecision(
        schema_version="1.1.0",
        status=DispatchStatus.ROUTED,
        route=policy.route,
        scope_status=ScopeStatus.IN_SCOPE,
        request_kind=assessment.request_kind,
        decision_source=assessment.source,
        raw_text=request.raw_text,
        normalized_text=normalized_text,
        confidence=assessment.confidence,
        reasons=assessment.rationale,
        subject_types=assessment.subject_types,
        suggested_playbooks=assessment.suggested_playbooks,
        requires_llm=policy.requires_llm,
        requires_tools=policy.requires_tools,
        requires_scientific_decomposition=policy.requires_scientific_decomposition,
        next_stage=policy.next_stage,
        metadata={
            "semantic_classifier_status": (
                "DEVELOPMENT_FALLBACK"
                if assessment.source is DecisionSource.HEURISTIC_FALLBACK
                else (
                    "OPERATOR_ATTESTED_STRUCTURED_MODEL"
                    if assessment.source is DecisionSource.OPERATOR_ATTESTED_STRUCTURED_MODEL
                    else "STRUCTURED_MODEL"
                )
            ),
        },
    )
