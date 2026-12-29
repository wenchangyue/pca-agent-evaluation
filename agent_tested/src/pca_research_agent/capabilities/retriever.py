"""Deterministically map approved question nodes to registered capabilities."""

from __future__ import annotations

import hashlib
import re
import unicodedata

from pca_research_agent.capabilities.models import (
    CapabilityCandidate,
    CapabilityCandidateRejection,
    CapabilityCandidateRejectionCode,
    CapabilityCandidateRejectionReason,
    CapabilityDescriptor,
    CapabilityMaturity,
    CapabilityRetrievalResult,
    CapabilityRetrievalStatus,
    CapabilitySelectionPolicy,
    CapabilitySelectionSubjectScope,
    NodeCapabilityMatch,
    NodeCapabilityMatchStatus,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.models import (
    InformationStatus,
    ResearchIntent,
    ResearchQuestionGraph,
    ResearchQuestionNode,
)
from pca_research_agent.review.models import ScientificReview, ScientificReviewStatus


class CapabilityRetrievalError(ValueError):
    """Raised when graph and review provenance do not match."""


class CapabilityRetriever:
    def __init__(self, registry: CapabilityRegistry | None = None) -> None:
        self._registry = registry or CapabilityRegistry()

    def retrieve(
        self,
        graph: ResearchQuestionGraph,
        review: ScientificReview,
    ) -> CapabilityRetrievalResult:
        if review.graph_id != graph.graph_id:
            raise CapabilityRetrievalError(
                "Scientific review graph_id does not match the question graph"
            )
        if (
            review.status is not ScientificReviewStatus.APPROVED
            or not review.can_proceed_to_capability_retrieval
        ):
            return self._blocked_result(graph, review)

        node_matches = tuple(
            self._match_node(node, graph.intent) for node in graph.nodes
        )
        if node_matches and all(
            match.status is NodeCapabilityMatchStatus.READY for match in node_matches
        ):
            status = CapabilityRetrievalStatus.READY
            next_stage = "PLAN_CONSTRUCTION"
            can_build_plan = True
        elif any(match.candidates for match in node_matches):
            status = CapabilityRetrievalStatus.PARTIAL
            next_stage = "CAPABILITY_GAP_RESOLUTION"
            can_build_plan = False
        else:
            status = CapabilityRetrievalStatus.NO_EXECUTABLE_CAPABILITIES
            next_stage = "CAPABILITY_GAP_RESOLUTION"
            can_build_plan = False

        missing_classes = sorted(
            {class_id for match in node_matches for class_id in match.unmatched_classes}
        )
        rejection_warnings = tuple(
            "Capability "
            f"{rejection.capability_id}@{rejection.version} rejected for node "
            f"{match.node_id}: "
            + ", ".join(reason.code.value for reason in rejection.reasons)
            for match in node_matches
            for rejection in match.rejected_candidates
        )
        if status is CapabilityRetrievalStatus.NO_EXECUTABLE_CAPABILITIES:
            coverage_warnings = (
                (
                    "No applicable registered executable capability covers the "
                    "approved question graph."
                ),
            )
        else:
            coverage_warnings = tuple(
                f"No applicable registered executable capability for class: {class_id}"
                for class_id in missing_classes
            )
        warnings = tuple(dict.fromkeys((*coverage_warnings, *rejection_warnings)))
        return CapabilityRetrievalResult(
            schema_version="1.1.0",
            retrieval_id=_retrieval_id(
                graph.graph_id,
                review.review_id,
                self._registry.registry_version,
                self._registry.selection_policy_registry_sha256,
            ),
            registry_version=self._registry.registry_version,
            selection_policy_registry_sha256=(
                self._registry.selection_policy_registry_sha256
            ),
            graph_id=graph.graph_id,
            review_id=review.review_id,
            status=status,
            next_stage=next_stage,
            node_matches=node_matches,
            warnings=warnings,
            can_build_plan=can_build_plan,
        )

    def _match_node(
        self,
        node: ResearchQuestionNode,
        intent: ResearchIntent,
    ) -> NodeCapabilityMatch:
        node_id = node.node_id
        requested_classes = node.candidate_capability_classes
        candidates: list[CapabilityCandidate] = []
        rejected: list[CapabilityCandidateRejection] = []
        unmatched: list[str] = []
        for class_id in requested_classes:
            descriptors = tuple(
                item
                for item in self._registry.find_by_class(class_id)
                if item.maturity in {CapabilityMaturity.AVAILABLE, CapabilityMaturity.EXPERIMENTAL}
            )
            if not descriptors:
                unmatched.append(class_id)
                continue
            for descriptor in descriptors:
                reasons = _applicability_rejections(
                    descriptor=descriptor,
                    policy=self._registry.selection_policy_for(
                        descriptor.capability_id,
                        descriptor.version,
                    ),
                    node=node,
                    intent=intent,
                )
                if reasons:
                    rejected.append(
                        CapabilityCandidateRejection(
                            capability_class=class_id,
                            capability_id=descriptor.capability_id,
                            version=descriptor.version,
                            reasons=reasons,
                        )
                    )
                    continue
                candidates.append(
                    CapabilityCandidate(
                        capability_class=class_id,
                        capability_id=descriptor.capability_id,
                        version=descriptor.version,
                        maturity=descriptor.maturity,
                        match_reason=(
                            "Exact capability_class and task-applicability match for "
                            f"node {node_id}: {class_id}"
                        ),
                        requires_approval=(descriptor.maturity is CapabilityMaturity.EXPERIMENTAL),
                    )
                )
        covered_classes = {candidate.capability_class for candidate in candidates}
        if not unmatched and all(
            any(
                item.capability_class == class_id and item.maturity is CapabilityMaturity.AVAILABLE
                for item in candidates
            )
            for class_id in requested_classes
        ):
            status = NodeCapabilityMatchStatus.READY
        elif (
            not unmatched
            and candidates
            and all(class_id in covered_classes for class_id in requested_classes)
        ):
            status = NodeCapabilityMatchStatus.EXPERIMENTAL_ONLY
        elif candidates:
            status = NodeCapabilityMatchStatus.PARTIAL
        else:
            status = NodeCapabilityMatchStatus.NO_MATCH
        return NodeCapabilityMatch(
            node_id=node_id,
            requested_classes=requested_classes,
            candidates=tuple(candidates),
            rejected_candidates=tuple(rejected),
            unmatched_classes=tuple(unmatched),
            status=status,
        )

    def _blocked_result(
        self,
        graph: ResearchQuestionGraph,
        review: ScientificReview,
    ) -> CapabilityRetrievalResult:
        return CapabilityRetrievalResult(
            schema_version="1.1.0",
            retrieval_id=_retrieval_id(
                graph.graph_id,
                review.review_id,
                self._registry.registry_version,
                self._registry.selection_policy_registry_sha256,
            ),
            registry_version=self._registry.registry_version,
            selection_policy_registry_sha256=(
                self._registry.selection_policy_registry_sha256
            ),
            graph_id=graph.graph_id,
            review_id=review.review_id,
            status=CapabilityRetrievalStatus.BLOCKED,
            next_stage="SCIENTIFIC_REVIEW",
            node_matches=(),
            warnings=(
                f"Scientific review status {review.status.value} does not allow capability retrieval.",
            ),
            can_build_plan=False,
        )


_SUBJECT_TYPE_ALIASES = {
    "gene_or_protein": frozenset({"gene", "gene_or_protein"}),
    "disease_entity": frozenset({"disease_entity", "disease_subtype"}),
    "open_concept": frozenset({"open_concept", "research_question"}),
}


def _applicability_rejections(
    *,
    descriptor: CapabilityDescriptor,
    policy: CapabilitySelectionPolicy | None,
    node: ResearchQuestionNode,
    intent: ResearchIntent,
) -> tuple[CapabilityCandidateRejectionReason, ...]:
    reasons: list[CapabilityCandidateRejectionReason] = []
    supported_subjects = {value.casefold() for value in descriptor.supported_subject_types}
    intent_subject_types = {
        alias.casefold()
        for subject in intent.subjects
        for alias in _SUBJECT_TYPE_ALIASES.get(
            subject.subject_type,
            frozenset({subject.subject_type}),
        )
    }
    if "*" not in supported_subjects and not (
        supported_subjects & intent_subject_types
    ):
        reasons.append(
            CapabilityCandidateRejectionReason(
                code=CapabilityCandidateRejectionCode.SUBJECT_TYPE_UNSUPPORTED,
                message=(
                    f"Supported subject types {sorted(descriptor.supported_subject_types)} "
                    f"do not match Intent subject types {sorted(intent_subject_types)}."
                ),
            )
        )

    supported_questions = {
        value.casefold() for value in descriptor.supported_question_types
    }
    intent_question_types = {value.casefold() for value in intent.question_types}
    if "*" not in supported_questions and not (
        supported_questions & intent_question_types
    ):
        reasons.append(
            CapabilityCandidateRejectionReason(
                code=CapabilityCandidateRejectionCode.QUESTION_TYPE_UNSUPPORTED,
                message=(
                    "Supported question types "
                    f"{sorted(descriptor.supported_question_types)} do not match "
                    f"Intent question types {sorted(intent.question_types)}."
                ),
            )
        )

    if policy is None:
        return tuple(reasons)

    intent_subject_names = {
        _normalize_text(value)
        for subject in intent.subjects
        for value in (subject.input_name, subject.normalized_name)
        if value.strip()
    }
    for required in policy.required_all_subjects:
        normalized_required = _normalize_text(required)
        if normalized_required not in intent_subject_names:
            reasons.append(
                CapabilityCandidateRejectionReason(
                    code=(
                        CapabilityCandidateRejectionCode.
                        REQUIRED_SUBJECT_MISSING_FROM_INTENT
                    ),
                    message=f"Required subject {required} is absent from the Intent.",
                )
            )
            continue
        if (
            policy.subject_match_scope
            is CapabilitySelectionSubjectScope.INTENT_AND_NODE_QUESTION
            and not _contains_subject(node.question, required)
        ):
            reasons.append(
                CapabilityCandidateRejectionReason(
                    code=(
                        CapabilityCandidateRejectionCode.
                        REQUIRED_SUBJECT_MISSING_FROM_NODE
                    ),
                    message=(
                        f"Required subject {required} is absent from question node "
                        f"{node.node_id}."
                    ),
                )
            )

    for constraint in policy.required_context:
        context_value = getattr(intent.context, constraint.field)
        if context_value.status is InformationStatus.UNRESOLVED:
            reasons.append(
                CapabilityCandidateRejectionReason(
                    code=CapabilityCandidateRejectionCode.REQUIRED_CONTEXT_UNRESOLVED,
                    message=f"Required context {constraint.field} is unresolved.",
                )
            )
            continue
        if context_value.status.value != constraint.required_status.value:
            reasons.append(
                CapabilityCandidateRejectionReason(
                    code=(
                        CapabilityCandidateRejectionCode.
                        REQUIRED_CONTEXT_STATUS_MISMATCH
                    ),
                    message=(
                        f"Required context {constraint.field} must be "
                        f"{constraint.required_status.value}, observed "
                        f"{context_value.status.value}."
                    ),
                )
            )
            continue
        allowed = {_normalize_text(value) for value in constraint.allowed_values}
        observed = {_normalize_text(value) for value in context_value.values}
        if not observed or not observed.issubset(allowed):
            reasons.append(
                CapabilityCandidateRejectionReason(
                    code=CapabilityCandidateRejectionCode.REQUIRED_CONTEXT_MISMATCH,
                    message=(
                        f"Context {constraint.field} values {sorted(context_value.values)} "
                        "contain a value outside the allowed set "
                        f"{sorted(constraint.allowed_values)}."
                    ),
                )
            )
    return tuple(reasons)


def _contains_subject(question: str, subject: str) -> bool:
    normalized_question = _normalize_text(question)
    normalized_subject = _normalize_text(subject)
    if not normalized_subject:
        return False
    if re.fullmatch(r"[a-z0-9]+", normalized_subject):
        return bool(
            re.search(
                rf"(?<![a-z0-9]){re.escape(normalized_subject)}(?![a-z0-9])",
                normalized_question,
            )
        )
    return normalized_subject in normalized_question


def _normalize_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def _retrieval_id(
    graph_id: str,
    review_id: str,
    registry_version: str,
    selection_policy_registry_sha256: str,
) -> str:
    key = (
        f"{graph_id}|{review_id}|{registry_version}|"
        f"{selection_policy_registry_sha256}"
    ).encode()
    return f"capret_{hashlib.sha256(key).hexdigest()[:16]}"
