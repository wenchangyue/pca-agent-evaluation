"""Typed results for the scientific question-graph review gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from pca_research_agent.decomposition.models import ValidationResult


class ScientificReviewStatus(StrEnum):
    PENDING_MODEL_REVIEW = "PENDING_MODEL_REVIEW"
    APPROVED = "APPROVED"
    REVISE = "REVISE"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    BLOCKED = "BLOCKED"


class ScientificReviewSource(StrEnum):
    STRUCTURED_MODEL = "STRUCTURED_MODEL"
    DETERMINISTIC_GATE = "DETERMINISTIC_GATE"
    NO_MODEL = "NO_MODEL"


class ReviewVerdict(StrEnum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"


class NodeReviewVerdict(StrEnum):
    KEEP = "KEEP"
    REVISE = "REVISE"
    REMOVE = "REMOVE"


class MissingQuestionPriority(StrEnum):
    CRITICAL = "CRITICAL"
    IMPORTANT = "IMPORTANT"
    OPTIONAL = "OPTIONAL"


@dataclass(frozen=True, slots=True)
class ReviewDimensionResult:
    dimension: str
    verdict: ReviewVerdict
    rationale: str
    affected_node_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NodeReview:
    node_id: str
    verdict: NodeReviewVerdict
    rationale: str
    revised_question: str | None = None


@dataclass(frozen=True, slots=True)
class MissingQuestion:
    axis: str
    question: str
    rationale: str
    priority: MissingQuestionPriority


@dataclass(frozen=True, slots=True)
class ScientificReview:
    schema_version: str
    review_id: str
    graph_id: str
    status: ScientificReviewStatus
    next_stage: str
    source: ScientificReviewSource
    dimension_results: tuple[ReviewDimensionResult, ...]
    node_reviews: tuple[NodeReview, ...]
    missing_questions: tuple[MissingQuestion, ...]
    clarification_questions: tuple[str, ...]
    critical_issues: tuple[str, ...]
    warnings: tuple[str, ...]
    revision_instructions: tuple[str, ...]
    summary: str
    deterministic_validation_results: tuple[ValidationResult, ...]
    can_proceed_to_capability_retrieval: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
