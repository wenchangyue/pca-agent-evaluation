"""Typed objects used by the dispatcher."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class InputMode(StrEnum):
    TEXT = "TEXT"
    VOICE = "VOICE"


class ConversationContext(StrEnum):
    RESEARCH_SESSION = "RESEARCH_SESSION"
    PRODUCT_DEVELOPMENT = "PRODUCT_DEVELOPMENT"


class DispatchStatus(StrEnum):
    ROUTED = "ROUTED"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"
    NEEDS_MODEL_CLASSIFICATION = "NEEDS_MODEL_CLASSIFICATION"
    BLOCKED_AFTER_BINDING = "BLOCKED_AFTER_BINDING"


class ScopeStatus(StrEnum):
    IN_SCOPE = "IN_SCOPE"
    PRODUCT_DIRECTION_CONFLICT = "PRODUCT_DIRECTION_CONFLICT"
    PERSONAL_CLINICAL_REQUEST = "PERSONAL_CLINICAL_REQUEST"
    UNRESOLVED = "UNRESOLVED"


class RequestKind(StrEnum):
    PROJECT_CONTROL = "PROJECT_CONTROL"
    BRIEF_EXPLANATION = "BRIEF_EXPLANATION"
    EXPERT_KNOWLEDGE = "EXPERT_KNOWLEDGE"
    BROAD_RESEARCH = "BROAD_RESEARCH"
    ANALYSIS_TASK = "ANALYSIS_TASK"
    END_TO_END_RESEARCH = "END_TO_END_RESEARCH"
    AMBIGUOUS = "AMBIGUOUS"


class DispatchRoute(StrEnum):
    PROJECT_CONTROL = "PROJECT_CONTROL"
    BRIEF_EXPLANATION = "BRIEF_EXPLANATION"
    EXPERT_EVIDENCE_QA = "EXPERT_EVIDENCE_QA"
    SCIENTIFIC_DECOMPOSITION = "SCIENTIFIC_DECOMPOSITION"
    ANALYSIS_PLANNING = "ANALYSIS_PLANNING"
    END_TO_END_RESEARCH = "END_TO_END_RESEARCH"
    CLARIFICATION = "CLARIFICATION"
    REJECT = "REJECT"
    MODEL_CLASSIFICATION_REQUIRED = "MODEL_CLASSIFICATION_REQUIRED"
    BLOCKED = "BLOCKED"


class DecisionSource(StrEnum):
    DETERMINISTIC_GATE = "DETERMINISTIC_GATE"
    SEMANTIC_MODEL = "SEMANTIC_MODEL"
    HEURISTIC_FALLBACK = "HEURISTIC_FALLBACK"
    OPERATOR_ATTESTED_STRUCTURED_MODEL = "OPERATOR_ATTESTED_STRUCTURED_MODEL"


@dataclass(frozen=True, slots=True)
class DispatchRequest:
    raw_text: str
    input_mode: InputMode = InputMode.TEXT
    context: ConversationContext = ConversationContext.RESEARCH_SESSION

    def __post_init__(self) -> None:
        if not self.raw_text or not self.raw_text.strip():
            raise ValueError("raw_text must not be empty")


@dataclass(frozen=True, slots=True)
class SemanticAssessment:
    request_kind: RequestKind
    confidence: float
    rationale: tuple[str, ...] = ()
    subject_types: tuple[str, ...] = ()
    suggested_playbooks: tuple[str, ...] = ()
    source: DecisionSource = DecisionSource.HEURISTIC_FALLBACK

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class GateResult:
    passed: bool
    scope_status: ScopeStatus
    reason_code: str
    explanation: str
    clarification_question: str | None = None


@dataclass(frozen=True, slots=True)
class DispatchDecision:
    schema_version: str
    status: DispatchStatus
    route: DispatchRoute
    scope_status: ScopeStatus
    request_kind: RequestKind
    decision_source: DecisionSource
    raw_text: str
    normalized_text: str
    confidence: float
    reasons: tuple[str, ...] = ()
    subject_types: tuple[str, ...] = ()
    suggested_playbooks: tuple[str, ...] = ()
    requires_llm: bool = False
    requires_tools: bool = False
    requires_scientific_decomposition: bool = False
    clarification_question: str | None = None
    next_stage: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in tuple(payload.items()):
            if isinstance(value, StrEnum):
                payload[key] = value.value
            elif isinstance(value, tuple):
                payload[key] = list(value)
        return payload
