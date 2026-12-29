"""Typed objects for scientific intent extraction and question decomposition."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class InformationStatus(StrEnum):
    EXPLICIT = "EXPLICIT"
    INFERRED = "INFERRED"
    UNRESOLVED = "UNRESOLVED"


class DecompositionSource(StrEnum):
    STRUCTURED_MODEL = "STRUCTURED_MODEL"
    PLAYBOOK_FALLBACK = "PLAYBOOK_FALLBACK"


class GraphStatus(StrEnum):
    CANDIDATE = "CANDIDATE"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    INVALID = "INVALID"


class ValidationSeverity(StrEnum):
    PASS = "PASS"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class ContextValue:
    values: tuple[str, ...] = ()
    status: InformationStatus = InformationStatus.UNRESOLVED
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status is InformationStatus.UNRESOLVED and self.values:
            raise ValueError("UNRESOLVED context values must be empty")
        if self.status is not InformationStatus.UNRESOLVED and not self.values:
            raise ValueError("Resolved context values must not be empty")


@dataclass(frozen=True, slots=True)
class ProstateCancerContext:
    disease: ContextValue
    disease_stage: ContextValue = field(default_factory=ContextValue)
    subtype: ContextValue = field(default_factory=ContextValue)
    specimen_site: ContextValue = field(default_factory=ContextValue)
    treatment_context: ContextValue = field(default_factory=ContextValue)
    species_model: ContextValue = field(default_factory=ContextValue)
    comparator: ContextValue = field(default_factory=ContextValue)
    clinical_endpoint: ContextValue = field(default_factory=ContextValue)
    time_origin: ContextValue = field(default_factory=ContextValue)
    analysis_unit: ContextValue = field(default_factory=ContextValue)
    data_modality: ContextValue = field(default_factory=ContextValue)
    biological_compartment: ContextValue = field(default_factory=ContextValue)


@dataclass(frozen=True, slots=True)
class ResearchSubject:
    input_name: str
    subject_type: str
    normalized_name: str
    identity_status: str = "UNVERIFIED"


@dataclass(frozen=True, slots=True)
class CriticalAmbiguity:
    field: str
    reason: str
    question: str


@dataclass(frozen=True, slots=True)
class ResearchIntent:
    schema_version: str
    intent_id: str
    raw_text: str
    normalized_text: str
    language: str
    source: DecompositionSource
    confidence: float
    task_mode: str
    subjects: tuple[ResearchSubject, ...]
    question_types: tuple[str, ...]
    context: ProstateCancerContext
    desired_outputs: tuple[str, ...] = ()
    constraints: tuple[str, ...] = ()
    critical_ambiguities: tuple[CriticalAmbiguity, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("ResearchIntent confidence must be between 0 and 1")
        if not self.raw_text.strip() or not self.normalized_text.strip():
            raise ValueError("ResearchIntent text must not be empty")
        if not self.question_types:
            raise ValueError("ResearchIntent must contain at least one question type")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PlaybookReference:
    playbook_id: str
    version: str
    status: str


@dataclass(frozen=True, slots=True)
class ResearchQuestionNode:
    node_id: str
    axis: str
    question: str
    why_included: str
    selection_reason: str
    priority: int
    source_playbook: PlaybookReference
    evidence_needs: tuple[str, ...]
    candidate_capability_classes: tuple[str, ...]
    pca_context_requirements: tuple[str, ...]
    dependencies: tuple[str, ...]
    ambiguity_gates: tuple[str, ...]
    skip_conditions: tuple[str, ...]
    stop_conditions: tuple[str, ...]
    allowed_claim_level: str
    status: str = "PROPOSED"


@dataclass(frozen=True, slots=True)
class QuestionGraphEdge:
    source: str
    target: str
    relation: str = "DEPENDS_ON"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    code: str
    severity: ValidationSeverity
    message: str
    node_id: str | None = None


@dataclass(frozen=True, slots=True)
class ResearchQuestionGraph:
    schema_version: str
    graph_id: str
    status: GraphStatus
    next_stage: str
    intent: ResearchIntent
    selected_playbooks: tuple[PlaybookReference, ...]
    nodes: tuple[ResearchQuestionNode, ...]
    edges: tuple[QuestionGraphEdge, ...]
    clarification_questions: tuple[str, ...]
    validation_results: tuple[ValidationResult, ...]
    warnings: tuple[str, ...]
    source: DecompositionSource
    requires_scientific_review: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
