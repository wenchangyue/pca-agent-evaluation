"""Independent scientific review gate for candidate question graphs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from pca_research_agent.decomposition.models import (
    GraphStatus,
    ResearchQuestionGraph,
    ValidationSeverity,
)
from pca_research_agent.review.models import (
    MissingQuestion,
    MissingQuestionPriority,
    NodeReview,
    NodeReviewVerdict,
    ReviewDimensionResult,
    ReviewVerdict,
    ScientificReview,
    ScientificReviewSource,
    ScientificReviewStatus,
)
from pca_research_agent.review.prompts import (
    SCIENTIFIC_REVIEW_DIMENSIONS,
    scientific_review_request_payload,
)


class ScientificReviewError(ValueError):
    """Raised when structured scientific-review output violates the contract."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message + "; required review keys: [dimension_results, node_reviews, "
            "overall_recommendation, summary]; dimension_results item required keys: "
            "[dimension, rationale, verdict]; node_reviews item required keys: "
            "[node_id, rationale, verdict] (revised_question also required for REVISE); "
            "missing_questions item required keys: [axis, priority, question, rationale]"
        )


class StructuredScientificReviewClient(Protocol):
    def review_question_graph(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return a structured review without modifying the graph."""


class ScientificReviewer:
    """Run deterministic gates before an optional structured model review."""

    def __init__(self, client: StructuredScientificReviewClient | None = None) -> None:
        self._client = client

    def build_model_request(self, graph: ResearchQuestionGraph) -> dict[str, Any]:
        gate_result = self._deterministic_gate_review(graph)
        if gate_result is not None:
            raise ScientificReviewError(
                f"Graph cannot enter model review: {gate_result.status.value}"
            )
        return scientific_review_request_payload(graph.to_dict())

    def review(self, graph: ResearchQuestionGraph) -> ScientificReview:
        gate_result = self._deterministic_gate_review(graph)
        if gate_result is not None:
            return gate_result
        if self._client is None:
            return self._pending_review(graph)
        payload = self._client.review_question_graph(self.build_model_request(graph))
        return self._parse_model_review(graph, payload)

    def _deterministic_gate_review(
        self,
        graph: ResearchQuestionGraph,
    ) -> ScientificReview | None:
        error_results = tuple(
            result
            for result in graph.validation_results
            if result.severity is ValidationSeverity.ERROR
        )
        if graph.status is GraphStatus.INVALID or error_results:
            messages = tuple(result.message for result in error_results) or (
                "Question graph is marked INVALID.",
            )
            return self._gate_review(
                graph,
                status=ScientificReviewStatus.BLOCKED,
                next_stage="DECOMPOSITION_REPAIR",
                critical_issues=messages,
                clarification_questions=(),
                summary="Deterministic validation blocked scientific review.",
            )
        if graph.status is GraphStatus.NEEDS_CLARIFICATION:
            questions = graph.clarification_questions or (
                "Clarify the unresolved research context before scientific review.",
            )
            return self._gate_review(
                graph,
                status=ScientificReviewStatus.NEEDS_CLARIFICATION,
                next_stage="USER_CLARIFICATION",
                critical_issues=(),
                clarification_questions=questions,
                summary="Researcher clarification is required before scientific review.",
            )
        if graph.status is not GraphStatus.CANDIDATE:
            return self._gate_review(
                graph,
                status=ScientificReviewStatus.BLOCKED,
                next_stage="DECOMPOSITION_REPAIR",
                critical_issues=(f"Unsupported question graph status: {graph.status.value}",),
                clarification_questions=(),
                summary="Question graph status is not reviewable.",
            )
        return None

    @staticmethod
    def _gate_review(
        graph: ResearchQuestionGraph,
        *,
        status: ScientificReviewStatus,
        next_stage: str,
        critical_issues: tuple[str, ...],
        clarification_questions: tuple[str, ...],
        summary: str,
    ) -> ScientificReview:
        return ScientificReview(
            schema_version="1.0.0",
            review_id=_review_id(graph.graph_id, status.value),
            graph_id=graph.graph_id,
            status=status,
            next_stage=next_stage,
            source=ScientificReviewSource.DETERMINISTIC_GATE,
            dimension_results=(),
            node_reviews=(),
            missing_questions=(),
            clarification_questions=clarification_questions,
            critical_issues=critical_issues,
            warnings=(),
            revision_instructions=(),
            summary=summary,
            deterministic_validation_results=graph.validation_results,
            can_proceed_to_capability_retrieval=False,
        )

    @staticmethod
    def _pending_review(graph: ResearchQuestionGraph) -> ScientificReview:
        return ScientificReview(
            schema_version="1.0.0",
            review_id=_review_id(graph.graph_id, "pending"),
            graph_id=graph.graph_id,
            status=ScientificReviewStatus.PENDING_MODEL_REVIEW,
            next_stage="SCIENTIFIC_REVIEW_REQUIRED",
            source=ScientificReviewSource.NO_MODEL,
            dimension_results=(),
            node_reviews=(),
            missing_questions=(),
            clarification_questions=(),
            critical_issues=(),
            warnings=("No structured scientific reviewer has evaluated this graph.",),
            revision_instructions=(),
            summary="Structured scientific review has not run.",
            deterministic_validation_results=graph.validation_results,
            can_proceed_to_capability_retrieval=False,
        )

    def _parse_model_review(
        self,
        graph: ResearchQuestionGraph,
        payload: Mapping[str, Any],
    ) -> ScientificReview:
        if not isinstance(payload, Mapping):
            raise ScientificReviewError("Scientific review output must be an object")
        recommendation = _required_string(payload, "overall_recommendation")
        if recommendation not in {"APPROVE", "REVISE", "NEEDS_CLARIFICATION"}:
            raise ScientificReviewError(
                "overall_recommendation must be APPROVE, REVISE, or NEEDS_CLARIFICATION"
            )

        node_ids = {node.node_id for node in graph.nodes}
        dimensions = _parse_dimensions(payload.get("dimension_results"), node_ids)
        node_reviews = _parse_node_reviews(payload.get("node_reviews"), node_ids)
        missing = _parse_missing_questions(payload.get("missing_questions", ()))
        clarification_questions = _string_tuple(
            payload.get("clarification_questions", ()),
            "clarification_questions",
        )
        critical_issues = _string_tuple(
            payload.get("critical_issues", ()),
            "critical_issues",
        )
        warnings = _string_tuple(payload.get("warnings", ()), "warnings")
        revision_instructions = _string_tuple(
            payload.get("revision_instructions", ()),
            "revision_instructions",
        )
        summary = _required_string(payload, "summary")

        status, next_stage, can_proceed = _resolve_recommendation(
            recommendation,
            dimensions,
            node_reviews,
            missing,
            clarification_questions,
            critical_issues,
            revision_instructions,
        )
        return ScientificReview(
            schema_version="1.0.0",
            review_id=structured_review_id(graph.graph_id, payload),
            graph_id=graph.graph_id,
            status=status,
            next_stage=next_stage,
            source=ScientificReviewSource.STRUCTURED_MODEL,
            dimension_results=dimensions,
            node_reviews=node_reviews,
            missing_questions=missing,
            clarification_questions=clarification_questions,
            critical_issues=critical_issues,
            warnings=warnings,
            revision_instructions=revision_instructions,
            summary=summary,
            deterministic_validation_results=graph.validation_results,
            can_proceed_to_capability_retrieval=can_proceed,
        )


def _parse_dimensions(
    value: Any,
    node_ids: set[str],
) -> tuple[ReviewDimensionResult, ...]:
    items = _object_list(value, "dimension_results")
    results: list[ReviewDimensionResult] = []
    seen: set[str] = set()
    for item in items:
        dimension = _required_string(item, "dimension")
        if dimension not in SCIENTIFIC_REVIEW_DIMENSIONS:
            raise ScientificReviewError(f"Unknown review dimension; allowed values: {list(SCIENTIFIC_REVIEW_DIMENSIONS)}")
        if dimension in seen:
            raise ScientificReviewError(f"Duplicate review dimension: {dimension}")
        seen.add(dimension)
        try:
            verdict = ReviewVerdict(_required_string(item, "verdict"))
        except ValueError as error:
            raise ScientificReviewError(
                f"Invalid verdict for review dimension {dimension}; "
                f"allowed values: {[verdict.value for verdict in ReviewVerdict]}"
            ) from error
        affected = _string_tuple(
            item.get("affected_node_ids", ()),
            f"dimension_results.{dimension}.affected_node_ids",
        )
        unknown = set(affected) - node_ids
        if unknown:
            raise ScientificReviewError(
                f"Review dimension {dimension} affected_node_ids must reference graph nodes; "
                f"allowed IDs: {sorted(node_ids)}"
            )
        results.append(
            ReviewDimensionResult(
                dimension=dimension,
                verdict=verdict,
                rationale=_required_string(item, "rationale"),
                affected_node_ids=affected,
            )
        )
    missing = set(SCIENTIFIC_REVIEW_DIMENSIONS) - seen
    if missing:
        raise ScientificReviewError(f"Missing review dimensions: {sorted(missing)}")
    return tuple(results)


def _parse_node_reviews(
    value: Any,
    node_ids: set[str],
) -> tuple[NodeReview, ...]:
    items = _object_list(value, "node_reviews")
    results: list[NodeReview] = []
    seen: set[str] = set()
    for item in items:
        node_id = _required_string(item, "node_id")
        if node_id not in node_ids:
            raise ScientificReviewError(f"Node review references unknown node; node_id must be one of the allowed IDs: {sorted(node_ids)}")
        if node_id in seen:
            raise ScientificReviewError(f"Duplicate node review: {node_id}")
        seen.add(node_id)
        try:
            verdict = NodeReviewVerdict(_required_string(item, "verdict"))
        except ValueError as error:
            raise ScientificReviewError(f"Invalid node verdict; allowed values: {[verdict.value for verdict in NodeReviewVerdict]}") from error
        revised_raw = item.get("revised_question")
        revised = None if revised_raw is None else str(revised_raw).strip()
        if verdict is NodeReviewVerdict.REVISE and not revised:
            raise ScientificReviewError(f"REVISE node review requires revised_question: {node_id}")
        if verdict is not NodeReviewVerdict.REVISE and revised:
            raise ScientificReviewError(
                f"Only REVISE node reviews may contain revised_question: {node_id}"
            )
        results.append(
            NodeReview(
                node_id=node_id,
                verdict=verdict,
                rationale=_required_string(item, "rationale"),
                revised_question=revised,
            )
        )
    missing = node_ids - seen
    if missing:
        raise ScientificReviewError(f"Missing node reviews: {sorted(missing)}")
    return tuple(results)


def _parse_missing_questions(value: Any) -> tuple[MissingQuestion, ...]:
    items = _object_list(value, "missing_questions", allow_empty=True)
    results: list[MissingQuestion] = []
    for item in items:
        try:
            priority = MissingQuestionPriority(_required_string(item, "priority"))
        except ValueError as error:
            raise ScientificReviewError("Invalid missing-question priority; allowed values: "
                f"{[priority.value for priority in MissingQuestionPriority]}") from error
        results.append(
            MissingQuestion(
                axis=_required_string(item, "axis"),
                question=_required_string(item, "question"),
                rationale=_required_string(item, "rationale"),
                priority=priority,
            )
        )
    return tuple(results)


def _resolve_recommendation(
    recommendation: str,
    dimensions: tuple[ReviewDimensionResult, ...],
    node_reviews: tuple[NodeReview, ...],
    missing: tuple[MissingQuestion, ...],
    clarification_questions: tuple[str, ...],
    critical_issues: tuple[str, ...],
    revision_instructions: tuple[str, ...],
) -> tuple[ScientificReviewStatus, str, bool]:
    has_failed_dimension = any(item.verdict is ReviewVerdict.FAIL for item in dimensions)
    has_node_change = any(item.verdict is not NodeReviewVerdict.KEEP for item in node_reviews)
    if recommendation == "APPROVE":
        if has_failed_dimension or has_node_change or missing or critical_issues:
            raise ScientificReviewError(
                "APPROVE conflicts with failed dimensions, node changes, missing questions, "
                "or critical issues"
            )
        return (
            ScientificReviewStatus.APPROVED,
            "CAPABILITY_RETRIEVAL",
            True,
        )
    if recommendation == "NEEDS_CLARIFICATION":
        if not clarification_questions:
            raise ScientificReviewError("NEEDS_CLARIFICATION requires clarification_questions")
        return (
            ScientificReviewStatus.NEEDS_CLARIFICATION,
            "USER_CLARIFICATION",
            False,
        )
    if not (
        has_failed_dimension
        or has_node_change
        or missing
        or critical_issues
        or revision_instructions
    ):
        raise ScientificReviewError("REVISE requires at least one concrete repair signal")
    if not revision_instructions:
        raise ScientificReviewError("REVISE requires revision_instructions")
    return (
        ScientificReviewStatus.REVISE,
        "DECOMPOSITION_REPAIR",
        False,
    )


def _object_list(
    value: Any,
    field_name: str,
    *,
    allow_empty: bool = False,
) -> list[Mapping[str, Any]]:
    if not _is_sequence(value):
        raise ScientificReviewError(f"{field_name} must be a list")
    result: list[Mapping[str, Any]] = []
    for item in value:
        if not isinstance(item, Mapping):
            raise ScientificReviewError(f"Each {field_name} item must be an object")
        result.append(item)
    if not allow_empty and not result:
        raise ScientificReviewError(f"{field_name} must not be empty")
    return result


def _string_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if not _is_sequence(value):
        raise ScientificReviewError(f"{field_name} must be a list")
    result = tuple(str(item).strip() for item in value)
    if any(not item for item in result):
        raise ScientificReviewError(f"{field_name} must contain non-empty strings")
    return result


def _required_string(value: Mapping[str, Any], field_name: str) -> str:
    try:
        result = str(value[field_name]).strip()
    except KeyError as error:
        raise ScientificReviewError(f"Missing review field: {field_name}") from error
    if not result:
        raise ScientificReviewError(f"Review field must not be empty: {field_name}")
    return result


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _review_id(graph_id: str, content: str) -> str:
    key = f"{graph_id}|{content}".encode()
    return f"review_{hashlib.sha256(key).hexdigest()[:16]}"


def structured_review_id(graph_id: str, payload: Mapping[str, Any]) -> str:
    """Derive the final review identity from one exact structured candidate."""

    review_key = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return _review_id(graph_id, review_key)


def normalized_scientific_review_candidate(
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Mirror the review parser's boundary-whitespace normalization."""

    def normalize(value: Any) -> Any:
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, Mapping):
            return {str(key): normalize(item) for key, item in value.items()}
        if isinstance(value, Sequence) and not isinstance(
            value,
            (str, bytes, bytearray),
        ):
            return [normalize(item) for item in value]
        return value

    return {str(key): normalize(value) for key, value in payload.items()}
