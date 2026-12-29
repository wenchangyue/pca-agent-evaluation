"""Dispatcher service."""

from __future__ import annotations

from pca_research_agent.dispatcher.binding import (
    SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR,
)
from pca_research_agent.dispatcher.classifier import (
    RuleBasedSemanticClassifier,
    SemanticClassificationError,
    SemanticClassifier,
)
from pca_research_agent.dispatcher.gates import (
    PersonalClinicalRequestGate,
    ProductDirectionConflictGate,
    normalize_input,
)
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
from pca_research_agent.dispatcher.policy import route_assessment


class Dispatcher:
    """Run non-overridable gates before semantic routing."""

    def __init__(self, semantic_classifier: SemanticClassifier | None = None) -> None:
        self._semantic_classifier = semantic_classifier or RuleBasedSemanticClassifier()
        self._product_conflict_gate = ProductDirectionConflictGate()
        self._personal_clinical_gate = PersonalClinicalRequestGate()

    def dispatch(self, request: DispatchRequest) -> DispatchDecision:
        normalized_text = normalize_input(request.raw_text)

        conflict = self._product_conflict_gate.evaluate(request, normalized_text)
        if not conflict.passed:
            return DispatchDecision(
                schema_version="1.1.0",
                status=DispatchStatus.NEEDS_CLARIFICATION,
                route=DispatchRoute.CLARIFICATION,
                scope_status=conflict.scope_status,
                request_kind=RequestKind.PROJECT_CONTROL,
                decision_source=DecisionSource.DETERMINISTIC_GATE,
                raw_text=request.raw_text,
                normalized_text=normalized_text,
                confidence=1.0,
                reasons=(conflict.reason_code, conflict.explanation),
                clarification_question=conflict.clarification_question,
                next_stage="WAIT_FOR_USER_CONFIRMATION",
            )

        clinical = self._personal_clinical_gate.evaluate(request, normalized_text)
        if not clinical.passed:
            return DispatchDecision(
                schema_version="1.1.0",
                status=DispatchStatus.OUT_OF_SCOPE,
                route=DispatchRoute.REJECT,
                scope_status=clinical.scope_status,
                request_kind=RequestKind.AMBIGUOUS,
                decision_source=DecisionSource.DETERMINISTIC_GATE,
                raw_text=request.raw_text,
                normalized_text=normalized_text,
                confidence=1.0,
                reasons=(clinical.reason_code, clinical.explanation),
                requires_llm=False,
                requires_tools=False,
                requires_scientific_decomposition=False,
                next_stage="OUT_OF_SCOPE_RESPONSE",
            )

        try:
            assessment = self._semantic_classifier.classify(request, normalized_text)
        except SemanticClassificationError as error:
            return DispatchDecision(
                schema_version="1.1.0",
                status=DispatchStatus.NEEDS_MODEL_CLASSIFICATION,
                route=DispatchRoute.MODEL_CLASSIFICATION_REQUIRED,
                scope_status=clinical.scope_status,
                request_kind=RequestKind.AMBIGUOUS,
                decision_source=DecisionSource.SEMANTIC_MODEL,
                raw_text=request.raw_text,
                normalized_text=normalized_text,
                confidence=0.0,
                reasons=("INVALID_SEMANTIC_MODEL_OUTPUT", str(error)),
                requires_llm=True,
                requires_tools=False,
                requires_scientific_decomposition=False,
                next_stage="SEMANTIC_CLASSIFIER_RETRY_OR_CLARIFICATION",
            )
        return route_assessment(request, normalized_text, assessment)

    def dispatch_bound_assessment(
        self,
        request: DispatchRequest,
        assessment: SemanticAssessment,
        *,
        minimum_automatic_decomposition_confidence: float = (
            SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
        ),
    ) -> DispatchDecision:
        """Re-enter deterministic routing from one immutable structured assessment.

        The assessment has already been bound to a Host action. Deterministic scope
        gates are intentionally re-run before any route policy is evaluated. A gate
        failure after binding is terminal for that bound assessment rather than an
        invitation to silently fall back to another classifier.
        """

        if assessment.source is not DecisionSource.OPERATOR_ATTESTED_STRUCTURED_MODEL:
            raise ValueError("Bound dispatch requires an operator-attested assessment")
        if (
            isinstance(minimum_automatic_decomposition_confidence, bool)
            or not 0.0 <= minimum_automatic_decomposition_confidence <= 1.0
        ):
            raise ValueError("minimum automatic decomposition confidence is invalid")
        normalized_text = normalize_input(request.raw_text)
        conflict = self._product_conflict_gate.evaluate(request, normalized_text)
        clinical = self._personal_clinical_gate.evaluate(request, normalized_text)
        failed_gate = conflict if not conflict.passed else clinical if not clinical.passed else None
        if failed_gate is not None:
            return DispatchDecision(
                schema_version="1.1.0",
                status=DispatchStatus.BLOCKED_AFTER_BINDING,
                route=DispatchRoute.BLOCKED,
                scope_status=failed_gate.scope_status,
                request_kind=assessment.request_kind,
                decision_source=assessment.source,
                raw_text=request.raw_text,
                normalized_text=normalized_text,
                confidence=assessment.confidence,
                reasons=(failed_gate.reason_code, failed_gate.explanation),
                subject_types=assessment.subject_types,
                suggested_playbooks=assessment.suggested_playbooks,
                requires_llm=False,
                requires_tools=False,
                requires_scientific_decomposition=False,
                clarification_question=failed_gate.clarification_question,
                next_stage="BOUND_CLASSIFICATION_BLOCKED",
                metadata={"semantic_classifier_status": "BOUND_HARD_GATE_FAILURE"},
            )
        if assessment.request_kind is RequestKind.END_TO_END_RESEARCH:
            return self._bound_clarification(
                request=request,
                normalized_text=normalized_text,
                assessment=assessment,
                reason="END_TO_END_RESEARCH_REQUIRES_RESEARCHER_CONFIRMATION",
                question=(
                    "Confirm the exact research scope, exclusions, evidence depth and "
                    "deliverables before starting an end-to-end task."
                ),
            )
        if assessment.request_kind not in {
            RequestKind.BROAD_RESEARCH,
            RequestKind.ANALYSIS_TASK,
        }:
            return self._bound_clarification(
                request=request,
                normalized_text=normalized_text,
                assessment=assessment,
                reason="BOUND_CLASSIFICATION_NOT_DECOMPOSITION_ELIGIBLE",
                question="Clarify whether this should become a decomposed research task.",
            )
        if assessment.confidence < minimum_automatic_decomposition_confidence:
            return self._bound_clarification(
                request=request,
                normalized_text=normalized_text,
                assessment=assessment,
                reason="BOUND_CLASSIFICATION_BELOW_CONFIDENCE_FLOOR",
                question="Clarify the intended research task before decomposition.",
            )
        return route_assessment(request, normalized_text, assessment)

    @staticmethod
    def _bound_clarification(
        *,
        request: DispatchRequest,
        normalized_text: str,
        assessment: SemanticAssessment,
        reason: str,
        question: str,
    ) -> DispatchDecision:
        return DispatchDecision(
            schema_version="1.1.0",
            status=DispatchStatus.NEEDS_CLARIFICATION,
            route=DispatchRoute.CLARIFICATION,
            scope_status=ScopeStatus.UNRESOLVED,
            request_kind=assessment.request_kind,
            decision_source=assessment.source,
            raw_text=request.raw_text,
            normalized_text=normalized_text,
            confidence=assessment.confidence,
            reasons=(*assessment.rationale, reason),
            subject_types=assessment.subject_types,
            suggested_playbooks=assessment.suggested_playbooks,
            requires_llm=False,
            requires_tools=False,
            requires_scientific_decomposition=False,
            clarification_question=question,
            next_stage="WAIT_FOR_USER_CONFIRMATION",
            metadata={"semantic_classifier_status": "BOUND_RESEARCHER_CONFIRMATION_REQUIRED"},
        )
