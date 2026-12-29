"""Typed capability descriptors and retrieval results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class CapabilityMaturity(StrEnum):
    AVAILABLE = "AVAILABLE"
    EXPERIMENTAL = "EXPERIMENTAL"
    UNAVAILABLE = "UNAVAILABLE"
    DEPRECATED = "DEPRECATED"


class CapabilityClassImplementationStatus(StrEnum):
    REGISTERED_IMPLEMENTATION = "REGISTERED_IMPLEMENTATION"
    NO_REGISTERED_IMPLEMENTATION = "NO_REGISTERED_IMPLEMENTATION"


class DistributionMode(StrEnum):
    CORE_BUNDLED = "CORE_BUNDLED"
    CORE_INSTALLED = "CORE_INSTALLED"
    ON_DEMAND = "ON_DEMAND"
    REMOTE_API = "REMOTE_API"
    USER_PROVIDED = "USER_PROVIDED"


class ExecutionMode(StrEnum):
    LOCAL_PYTHON = "LOCAL_PYTHON"
    LOCAL_R = "LOCAL_R"
    LOCAL_CLI = "LOCAL_CLI"
    REMOTE_API = "REMOTE_API"
    MCP = "MCP"
    COMPOSITE = "COMPOSITE"
    NONE = "NONE"


class NodeCapabilityMatchStatus(StrEnum):
    READY = "READY"
    EXPERIMENTAL_ONLY = "EXPERIMENTAL_ONLY"
    PARTIAL = "PARTIAL"
    NO_MATCH = "NO_MATCH"


class CapabilityRetrievalStatus(StrEnum):
    READY = "READY"
    PARTIAL = "PARTIAL"
    NO_EXECUTABLE_CAPABILITIES = "NO_EXECUTABLE_CAPABILITIES"
    BLOCKED = "BLOCKED"


class CapabilitySelectionSubjectScope(StrEnum):
    INTENT_ONLY = "INTENT_ONLY"
    INTENT_AND_NODE_QUESTION = "INTENT_AND_NODE_QUESTION"


class CapabilityCandidateRejectionCode(StrEnum):
    SUBJECT_TYPE_UNSUPPORTED = "SUBJECT_TYPE_UNSUPPORTED"
    QUESTION_TYPE_UNSUPPORTED = "QUESTION_TYPE_UNSUPPORTED"
    REQUIRED_SUBJECT_MISSING_FROM_INTENT = "REQUIRED_SUBJECT_MISSING_FROM_INTENT"
    REQUIRED_SUBJECT_MISSING_FROM_NODE = "REQUIRED_SUBJECT_MISSING_FROM_NODE"
    REQUIRED_CONTEXT_UNRESOLVED = "REQUIRED_CONTEXT_UNRESOLVED"
    REQUIRED_CONTEXT_STATUS_MISMATCH = "REQUIRED_CONTEXT_STATUS_MISMATCH"
    REQUIRED_CONTEXT_MISMATCH = "REQUIRED_CONTEXT_MISMATCH"


class CapabilityContextStatusRequirement(StrEnum):
    EXPLICIT = "EXPLICIT"
    INFERRED = "INFERRED"


@dataclass(frozen=True, slots=True)
class CapabilityClassDescriptor:
    class_id: str
    title: str
    domain: str
    description: str
    implementation_status: CapabilityClassImplementationStatus


@dataclass(frozen=True, slots=True)
class CapabilityDescriptor:
    schema_version: str
    capability_id: str
    version: str
    name: str
    description: str
    capability_class: str
    maturity: CapabilityMaturity
    supported_subject_types: tuple[str, ...]
    supported_question_types: tuple[str, ...]
    input_types: tuple[str, ...]
    output_types: tuple[str, ...]
    prerequisites: tuple[str, ...]
    adapter: str | None
    workflow: str | None
    tool_ids: tuple[str, ...]
    resource_ids: tuple[str, ...]
    validator_ids: tuple[str, ...]
    guardrail_ids: tuple[str, ...]
    distribution_mode: DistributionMode
    execution_mode: ExecutionMode
    network_required: bool | None
    known_failure_modes: tuple[str, ...]
    fallback_capability_ids: tuple[str, ...]
    test_evidence: tuple[str, ...]
    availability_reason: str


@dataclass(frozen=True, slots=True)
class CapabilityContextConstraint:
    field: str
    allowed_values: tuple[str, ...]
    required_status: CapabilityContextStatusRequirement


@dataclass(frozen=True, slots=True)
class CapabilitySelectionPolicy:
    capability_id: str
    version: str
    required_all_subjects: tuple[str, ...]
    subject_match_scope: CapabilitySelectionSubjectScope
    required_context: tuple[CapabilityContextConstraint, ...]


@dataclass(frozen=True, slots=True)
class CapabilityCandidate:
    capability_class: str
    capability_id: str
    version: str
    maturity: CapabilityMaturity
    match_reason: str
    requires_approval: bool


@dataclass(frozen=True, slots=True)
class CapabilityCandidateRejectionReason:
    code: CapabilityCandidateRejectionCode
    message: str


@dataclass(frozen=True, slots=True)
class CapabilityCandidateRejection:
    capability_class: str
    capability_id: str
    version: str
    reasons: tuple[CapabilityCandidateRejectionReason, ...]


@dataclass(frozen=True, slots=True)
class NodeCapabilityMatch:
    node_id: str
    requested_classes: tuple[str, ...]
    candidates: tuple[CapabilityCandidate, ...]
    rejected_candidates: tuple[CapabilityCandidateRejection, ...]
    unmatched_classes: tuple[str, ...]
    status: NodeCapabilityMatchStatus


@dataclass(frozen=True, slots=True)
class CapabilityRetrievalResult:
    schema_version: str
    retrieval_id: str
    registry_version: str
    selection_policy_registry_sha256: str
    graph_id: str
    review_id: str
    status: CapabilityRetrievalStatus
    next_stage: str
    node_matches: tuple[NodeCapabilityMatch, ...]
    warnings: tuple[str, ...]
    can_build_plan: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
