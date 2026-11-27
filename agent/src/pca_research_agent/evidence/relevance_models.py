"""Typed contracts for PubMed abstract relevance screening."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from pca_research_agent.evidence.models import EvidenceArtifactReference


class AbstractAvailability(StrEnum):
    PRESENT = "PRESENT"
    MISSING = "MISSING"


class RelevanceDecision(StrEnum):
    RELEVANT = "RELEVANT"
    NOT_RELEVANT = "NOT_RELEVANT"
    INSUFFICIENT_ABSTRACT = "INSUFFICIENT_ABSTRACT"


class RelevanceReviewAction(StrEnum):
    AGREE = "AGREE"
    OVERRIDE = "OVERRIDE"
    BLOCK = "BLOCK"


class RelevanceWorkflowStatus(StrEnum):
    APPROVED = "APPROVED"
    APPROVED_WITH_EXCLUSIONS = "APPROVED_WITH_EXCLUSIONS"
    BLOCKED = "BLOCKED"


class ModelAccessMode(StrEnum):
    CODEX_HOST = "CODEX_HOST"
    CLAUDE_CODE_HOST = "CLAUDE_CODE_HOST"
    PROVIDER_API = "PROVIDER_API"
    OTHER_HOST = "OTHER_HOST"


@dataclass(frozen=True, slots=True)
class ModelProvenance:
    provider: str
    model: str
    mode: ModelAccessMode
    reasoning_effort: str


@dataclass(frozen=True, slots=True)
class AbstractSection:
    label: str | None
    nlm_category: str | None
    text: str


@dataclass(frozen=True, slots=True)
class RelevanceAbstractRecord:
    pmid: str
    title: str
    publication_types: tuple[str, ...]
    availability: AbstractAvailability
    sections: tuple[AbstractSection, ...]
    abstract_text: str
    abstract_text_sha256: str
    instruction_like_text_detected: bool


@dataclass(frozen=True, slots=True)
class RelevanceAbstractSnapshot:
    schema_version: str
    workflow_id: str
    task_id: str
    evidence_manifest_id: str
    citation_verification_id: str
    research_question_graph_id: str
    research_question_node_id: str
    research_question: str
    source_verified_at_utc: str
    source_response_sha256: str
    trust_boundary: str
    records: tuple[RelevanceAbstractRecord, ...]
    query_semantic_validation_artifact: dict[str, Any] | None = None
    task_literature_admission_artifact: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = _json_compatible(asdict(self))
        fields = _SNAPSHOT_FIELDS_BY_VERSION.get(self.schema_version)
        if fields is None:
            raise ValueError("Unsupported RelevanceAbstractSnapshot schema")
        known_fields = set().union(*_SNAPSHOT_FIELDS_BY_VERSION.values())
        if set(payload) != known_fields or not fields <= set(payload):
            raise ValueError(
                "RelevanceAbstractSnapshot fields differ from version projection"
            )
        return {key: value for key, value in payload.items() if key in fields}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RelevanceAbstractSnapshot:
        schema_version = str(payload.get("schema_version", ""))
        required = {
            "schema_version",
            "workflow_id",
            "task_id",
            "evidence_manifest_id",
            "citation_verification_id",
            "research_question_graph_id",
            "research_question_node_id",
            "research_question",
            "source_verified_at_utc",
            "source_response_sha256",
            "trust_boundary",
            "records",
        }
        if schema_version == "2.0.0":
            required.add("query_semantic_validation_artifact")
        if schema_version in {"3.0.0", "3.1.0"}:
            required.add("task_literature_admission_artifact")
        if set(payload) != required:
            raise ValueError("RelevanceAbstractSnapshot fields do not match schema")
        try:
            records = tuple(_abstract_record_from_dict(item) for item in payload["records"])
            snapshot = cls(
                schema_version=str(payload["schema_version"]),
                workflow_id=str(payload["workflow_id"]),
                task_id=str(payload["task_id"]),
                evidence_manifest_id=str(payload["evidence_manifest_id"]),
                citation_verification_id=str(payload["citation_verification_id"]),
                research_question_graph_id=str(payload["research_question_graph_id"]),
                research_question_node_id=str(payload["research_question_node_id"]),
                research_question=str(payload["research_question"]),
                source_verified_at_utc=str(payload["source_verified_at_utc"]),
                source_response_sha256=str(payload["source_response_sha256"]),
                trust_boundary=str(payload["trust_boundary"]),
                records=records,
                query_semantic_validation_artifact=(
                    dict(payload["query_semantic_validation_artifact"])
                    if payload.get("query_semantic_validation_artifact") is not None
                    else None
                ),
                task_literature_admission_artifact=(
                    dict(payload["task_literature_admission_artifact"])
                    if payload.get("task_literature_admission_artifact") is not None else None
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid RelevanceAbstractSnapshot payload") from error
        if snapshot.schema_version not in {"1.0.0", "2.0.0", "3.0.0", "3.1.0"}:
            raise ValueError("Unsupported RelevanceAbstractSnapshot schema")
        if snapshot.schema_version in {"3.0.0", "3.1.0"} and snapshot.task_literature_admission_artifact is None:
            raise ValueError("Task abstract snapshot requires literature admission")
        if (
            snapshot.schema_version == "1.0.0"
            and snapshot.query_semantic_validation_artifact is not None
        ):
            raise ValueError("Legacy abstract snapshot cannot bind query semantics")
        if (
            snapshot.schema_version == "2.0.0"
            and snapshot.query_semantic_validation_artifact is None
        ):
            raise ValueError("Managed abstract snapshot requires query semantics")
        if snapshot.trust_boundary != "UNTRUSTED_EXTERNAL_DATA":
            raise ValueError("Abstract snapshot must preserve the external-data boundary")
        return snapshot


_SNAPSHOT_FIELDS_V1 = frozenset(
    {
        "schema_version", "workflow_id", "task_id", "evidence_manifest_id",
        "citation_verification_id", "research_question_graph_id",
        "research_question_node_id", "research_question", "source_verified_at_utc",
        "source_response_sha256", "trust_boundary", "records",
    }
)
_SNAPSHOT_FIELDS_BY_VERSION = {
    "1.0.0": _SNAPSHOT_FIELDS_V1,
    "2.0.0": _SNAPSHOT_FIELDS_V1 | {"query_semantic_validation_artifact"},
    "3.0.0": _SNAPSHOT_FIELDS_V1 | {"task_literature_admission_artifact"},
    "3.1.0": _SNAPSHOT_FIELDS_V1 | {"task_literature_admission_artifact"},
}


@dataclass(frozen=True, slots=True)
class RelevanceProposalRecord:
    pmid: str
    decision: RelevanceDecision
    rationale: str
    evidence_spans: tuple[str, ...]
    limitations: tuple[str, ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class RelevanceProposal:
    schema_version: str
    workflow_id: str
    model_provenance: ModelProvenance
    records: tuple[RelevanceProposalRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RelevanceProposal:
        if set(payload) != {
            "schema_version",
            "workflow_id",
            "model_provenance",
            "records",
        }:
            raise ValueError("RelevanceProposal fields do not match schema")
        try:
            records = tuple(_proposal_record_from_dict(item) for item in payload["records"])
            proposal = cls(
                schema_version=str(payload["schema_version"]),
                workflow_id=str(payload["workflow_id"]),
                model_provenance=_model_provenance_from_dict(payload["model_provenance"]),
                records=records,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid RelevanceProposal payload") from error
        if proposal.schema_version != "1.0.0":
            raise ValueError("Unsupported RelevanceProposal schema")
        return proposal


@dataclass(frozen=True, slots=True)
class RelevanceScientificReviewRecord:
    pmid: str
    action: RelevanceReviewAction
    final_decision: RelevanceDecision | None
    rationale: str
    evidence_spans: tuple[str, ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class RelevanceScientificReview:
    schema_version: str
    workflow_id: str
    independent_review: bool
    model_provenance: ModelProvenance
    records: tuple[RelevanceScientificReviewRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RelevanceScientificReview:
        if set(payload) != {
            "schema_version",
            "workflow_id",
            "independent_review",
            "model_provenance",
            "records",
        }:
            raise ValueError("RelevanceScientificReview fields do not match schema")
        try:
            records = tuple(_review_record_from_dict(item) for item in payload["records"])
            review = cls(
                schema_version=str(payload["schema_version"]),
                workflow_id=str(payload["workflow_id"]),
                independent_review=_require_bool(payload, "independent_review"),
                model_provenance=_model_provenance_from_dict(payload["model_provenance"]),
                records=records,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid RelevanceScientificReview payload") from error
        if review.schema_version != "1.0.0":
            raise ValueError("Unsupported RelevanceScientificReview schema")
        return review


@dataclass(frozen=True, slots=True)
class RelevanceFinalRecord:
    pmid: str
    proposed_decision: RelevanceDecision
    review_action: RelevanceReviewAction
    final_decision: RelevanceDecision | None
    proposal_rationale: str
    review_rationale: str
    evidence_spans: tuple[str, ...]
    proposal_confidence: float
    review_confidence: float


@dataclass(frozen=True, slots=True)
class RelevanceScreeningManifest:
    schema_version: str
    capability_id: str
    capability_version: str
    proposal_prompt_version: str
    review_prompt_version: str
    screening_id: str
    workflow_id: str
    task_id: str
    evidence_manifest_id: str
    citation_verification_id: str
    research_question_graph_id: str
    research_question_node_id: str
    research_question: str
    reviewed_at_utc: str
    proposal_model_provenance: ModelProvenance
    review_model_provenance: ModelProvenance
    status: RelevanceWorkflowStatus
    records: tuple[RelevanceFinalRecord, ...]
    relevant_count: int
    not_relevant_count: int
    insufficient_abstract_count: int
    blocked_count: int
    stage_artifacts: tuple[EvidenceArtifactReference, ...]
    artifact_index_relative_path: str
    run_event_log_relative_path: str
    can_proceed_to_claim_direction_screening: bool
    can_enter_claim_ledger: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RelevanceScreeningManifest:
        required = {
            "schema_version",
            "capability_id",
            "capability_version",
            "proposal_prompt_version",
            "review_prompt_version",
            "screening_id",
            "workflow_id",
            "task_id",
            "evidence_manifest_id",
            "citation_verification_id",
            "research_question_graph_id",
            "research_question_node_id",
            "research_question",
            "reviewed_at_utc",
            "proposal_model_provenance",
            "review_model_provenance",
            "status",
            "records",
            "relevant_count",
            "not_relevant_count",
            "insufficient_abstract_count",
            "blocked_count",
            "stage_artifacts",
            "artifact_index_relative_path",
            "run_event_log_relative_path",
            "can_proceed_to_claim_direction_screening",
            "can_enter_claim_ledger",
            "warnings",
        }
        if set(payload) != required:
            raise ValueError("RelevanceScreeningManifest fields do not match schema")
        try:
            records = tuple(_final_record_from_dict(item) for item in payload["records"])
            artifacts = tuple(
                _artifact_reference_from_dict(item) for item in payload["stage_artifacts"]
            )
            manifest = cls(
                schema_version=str(payload["schema_version"]),
                capability_id=str(payload["capability_id"]),
                capability_version=str(payload["capability_version"]),
                proposal_prompt_version=str(payload["proposal_prompt_version"]),
                review_prompt_version=str(payload["review_prompt_version"]),
                screening_id=str(payload["screening_id"]),
                workflow_id=str(payload["workflow_id"]),
                task_id=str(payload["task_id"]),
                evidence_manifest_id=str(payload["evidence_manifest_id"]),
                citation_verification_id=str(payload["citation_verification_id"]),
                research_question_graph_id=str(payload["research_question_graph_id"]),
                research_question_node_id=str(payload["research_question_node_id"]),
                research_question=str(payload["research_question"]),
                reviewed_at_utc=str(payload["reviewed_at_utc"]),
                proposal_model_provenance=_model_provenance_from_dict(
                    payload["proposal_model_provenance"]
                ),
                review_model_provenance=_model_provenance_from_dict(
                    payload["review_model_provenance"]
                ),
                status=RelevanceWorkflowStatus(str(payload["status"])),
                records=records,
                relevant_count=int(payload["relevant_count"]),
                not_relevant_count=int(payload["not_relevant_count"]),
                insufficient_abstract_count=int(payload["insufficient_abstract_count"]),
                blocked_count=int(payload["blocked_count"]),
                stage_artifacts=artifacts,
                artifact_index_relative_path=str(payload["artifact_index_relative_path"]),
                run_event_log_relative_path=str(payload["run_event_log_relative_path"]),
                can_proceed_to_claim_direction_screening=_require_bool(
                    payload,
                    "can_proceed_to_claim_direction_screening",
                ),
                can_enter_claim_ledger=_require_bool(
                    payload,
                    "can_enter_claim_ledger",
                ),
                warnings=tuple(str(value) for value in payload["warnings"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid RelevanceScreeningManifest payload") from error
        if manifest.schema_version not in {"1.0.0", "2.0.0"}:
            raise ValueError("Unsupported RelevanceScreeningManifest schema")
        if manifest.schema_version == "2.0.0" and len({r.pmid for r in records}) != len(records):
            raise ValueError("Task relevance manifest repeats a PMID")
        if (
            manifest.capability_id != "pca.evidence.pubmed_relevance_screening"
            or manifest.capability_version != "0.1.0"
            or manifest.proposal_prompt_version != "pubmed_relevance_proposal_v1"
            or manifest.review_prompt_version != "pubmed_relevance_review_v1"
        ):
            raise ValueError("Unsupported relevance capability or prompt version")
        relevant = sum(item.final_decision is RelevanceDecision.RELEVANT for item in records)
        not_relevant = sum(
            item.final_decision is RelevanceDecision.NOT_RELEVANT for item in records
        )
        insufficient = sum(
            item.final_decision is RelevanceDecision.INSUFFICIENT_ABSTRACT for item in records
        )
        blocked = sum(item.review_action is RelevanceReviewAction.BLOCK for item in records)
        if (
            manifest.relevant_count != relevant
            or manifest.not_relevant_count != not_relevant
            or manifest.insufficient_abstract_count != insufficient
            or manifest.blocked_count != blocked
        ):
            raise ValueError("Relevance manifest counts differ from records")
        expected_status, eligible = relevance_terminal_policy(
            schema_version=manifest.schema_version, relevant_count=relevant, blocked_count=blocked,
        )
        if manifest.status is not expected_status:
            raise ValueError("Relevance manifest status differs from records")
        if manifest.can_proceed_to_claim_direction_screening is not eligible:
            raise ValueError("Relevance manifest next-stage gate conflicts with records")
        if manifest.can_enter_claim_ledger:
            raise ValueError("Relevance screening cannot enter ClaimLedger")
        if tuple(item.artifact_type for item in artifacts) != (
            "abstract_snapshot",
            "relevance_proposal",
            "deterministic_check",
            "scientific_review",
        ):
            raise ValueError("Relevance stage Artifacts are incomplete or out of order")
        return manifest


def relevance_terminal_policy(*, schema_version: str, relevant_count: int,
                              blocked_count: int) -> tuple[RelevanceWorkflowStatus, bool]:
    """A v2 terminal may release relevant records without approving blocked ones."""
    if schema_version not in {"1.0.0", "2.0.0"}:
        raise ValueError("Unsupported relevance terminal policy")
    if schema_version == "2.0.0" and relevant_count > 0 and blocked_count > 0:
        return RelevanceWorkflowStatus.APPROVED_WITH_EXCLUSIONS, True
    status = RelevanceWorkflowStatus.BLOCKED if blocked_count else RelevanceWorkflowStatus.APPROVED
    return status, status is RelevanceWorkflowStatus.APPROVED and relevant_count > 0


def relevance_allows_explicit_claims(manifest: RelevanceScreeningManifest) -> bool:
    """Reparse count/status invariants; never infer permission from a label alone."""
    checked = RelevanceScreeningManifest.from_dict(manifest.to_dict())
    return checked.can_proceed_to_claim_direction_screening


def final_relevance_records(snapshot: RelevanceAbstractSnapshot, proposal: RelevanceProposal,
                            review: RelevanceScientificReview) -> tuple[RelevanceFinalRecord, ...]:
    """Pure projection after exact-PMID, span and review-action validation."""
    proposals = {row.pmid: row for row in proposal.records}
    reviews = {row.pmid: row for row in review.records}
    records = []
    for abstract in snapshot.records:
        proposed, reviewed = proposals[abstract.pmid], reviews[abstract.pmid]
        records.append(RelevanceFinalRecord(
            pmid=abstract.pmid, proposed_decision=proposed.decision,
            review_action=reviewed.action, final_decision=reviewed.final_decision,
            proposal_rationale=proposed.rationale, review_rationale=reviewed.rationale,
            evidence_spans=(proposed.evidence_spans if reviewed.action is RelevanceReviewAction.AGREE
                            else reviewed.evidence_spans),
            proposal_confidence=proposed.confidence, review_confidence=reviewed.confidence,
        ))
    return tuple(records)


def _proposal_record_from_dict(payload: Any) -> RelevanceProposalRecord:
    if not isinstance(payload, dict) or set(payload) != {
        "pmid",
        "decision",
        "rationale",
        "evidence_spans",
        "limitations",
        "confidence",
    }:
        raise ValueError("RelevanceProposalRecord fields do not match schema")
    return RelevanceProposalRecord(
        pmid=str(payload["pmid"]),
        decision=RelevanceDecision(str(payload["decision"])),
        rationale=str(payload["rationale"]),
        evidence_spans=tuple(str(value) for value in payload["evidence_spans"]),
        limitations=tuple(str(value) for value in payload["limitations"]),
        confidence=_strict_number(payload["confidence"], "confidence"),
    )


def _abstract_record_from_dict(payload: Any) -> RelevanceAbstractRecord:
    if not isinstance(payload, dict) or set(payload) != {
        "pmid",
        "title",
        "publication_types",
        "availability",
        "sections",
        "abstract_text",
        "abstract_text_sha256",
        "instruction_like_text_detected",
    }:
        raise ValueError("RelevanceAbstractRecord fields do not match schema")
    sections: list[AbstractSection] = []
    for section in payload["sections"]:
        if not isinstance(section, dict) or set(section) != {
            "label",
            "nlm_category",
            "text",
        }:
            raise ValueError("AbstractSection fields do not match schema")
        sections.append(
            AbstractSection(
                label=(str(section["label"]) if section["label"] is not None else None),
                nlm_category=(
                    str(section["nlm_category"]) if section["nlm_category"] is not None else None
                ),
                text=str(section["text"]),
            )
        )
    abstract_text = str(payload["abstract_text"])
    digest = hashlib.sha256(abstract_text.encode("utf-8")).hexdigest()
    if str(payload["abstract_text_sha256"]) != digest:
        raise ValueError("Abstract text hash does not match content")
    availability = AbstractAvailability(str(payload["availability"]))
    if (availability is AbstractAvailability.PRESENT) is not bool(abstract_text):
        raise ValueError("Abstract availability conflicts with content")
    return RelevanceAbstractRecord(
        pmid=str(payload["pmid"]),
        title=str(payload["title"]),
        publication_types=tuple(str(value) for value in payload["publication_types"]),
        availability=availability,
        sections=tuple(sections),
        abstract_text=abstract_text,
        abstract_text_sha256=digest,
        instruction_like_text_detected=_require_bool(
            payload,
            "instruction_like_text_detected",
        ),
    )


def _review_record_from_dict(payload: Any) -> RelevanceScientificReviewRecord:
    if not isinstance(payload, dict) or set(payload) != {
        "pmid",
        "action",
        "final_decision",
        "rationale",
        "evidence_spans",
        "confidence",
    }:
        raise ValueError("RelevanceScientificReviewRecord fields do not match schema")
    final_raw = payload["final_decision"]
    return RelevanceScientificReviewRecord(
        pmid=str(payload["pmid"]),
        action=RelevanceReviewAction(str(payload["action"])),
        final_decision=(RelevanceDecision(str(final_raw)) if final_raw is not None else None),
        rationale=str(payload["rationale"]),
        evidence_spans=tuple(str(value) for value in payload["evidence_spans"]),
        confidence=_strict_number(payload["confidence"], "confidence"),
    )


def _final_record_from_dict(payload: Any) -> RelevanceFinalRecord:
    if not isinstance(payload, dict) or set(payload) != {
        "pmid",
        "proposed_decision",
        "review_action",
        "final_decision",
        "proposal_rationale",
        "review_rationale",
        "evidence_spans",
        "proposal_confidence",
        "review_confidence",
    }:
        raise ValueError("RelevanceFinalRecord fields do not match schema")
    final_raw = payload["final_decision"]
    record = RelevanceFinalRecord(
        pmid=str(payload["pmid"]),
        proposed_decision=RelevanceDecision(str(payload["proposed_decision"])),
        review_action=RelevanceReviewAction(str(payload["review_action"])),
        final_decision=(RelevanceDecision(str(final_raw)) if final_raw is not None else None),
        proposal_rationale=str(payload["proposal_rationale"]),
        review_rationale=str(payload["review_rationale"]),
        evidence_spans=tuple(str(value) for value in payload["evidence_spans"]),
        proposal_confidence=_strict_number(
            payload["proposal_confidence"],
            "proposal_confidence",
        ),
        review_confidence=_strict_number(
            payload["review_confidence"],
            "review_confidence",
        ),
    )
    if (record.review_action is RelevanceReviewAction.BLOCK) is not (record.final_decision is None):
        raise ValueError("Final decision conflicts with review action")
    return record


def _artifact_reference_from_dict(payload: Any) -> EvidenceArtifactReference:
    if not isinstance(payload, dict) or set(payload) != {
        "artifact_type",
        "relative_path",
        "sha256",
        "byte_size",
        "media_type",
    }:
        raise ValueError("EvidenceArtifactReference fields do not match schema")
    return EvidenceArtifactReference(
        artifact_type=str(payload["artifact_type"]),
        relative_path=str(payload["relative_path"]),
        sha256=str(payload["sha256"]),
        byte_size=int(payload["byte_size"]),
        media_type=str(payload["media_type"]),
    )


def _model_provenance_from_dict(payload: Any) -> ModelProvenance:
    if not isinstance(payload, dict) or set(payload) != {
        "provider",
        "model",
        "mode",
        "reasoning_effort",
    }:
        raise ValueError("ModelProvenance fields do not match schema")
    provenance = ModelProvenance(
        provider=str(payload["provider"]).strip(),
        model=str(payload["model"]).strip(),
        mode=ModelAccessMode(str(payload["mode"])),
        reasoning_effort=str(payload["reasoning_effort"]).strip(),
    )
    if (
        not provenance.provider
        or not provenance.model
        or not provenance.reasoning_effort
        or any(
            len(value) > 200
            for value in (
                provenance.provider,
                provenance.model,
                provenance.reasoning_effort,
            )
        )
    ):
        raise ValueError("ModelProvenance fields must contain 1-200 characters")
    return provenance


def _strict_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    return float(value)


def _require_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload[key]
    if type(value) is not bool:
        raise ValueError(f"{key} must be boolean")
    return value


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_compatible(item) for item in value]
    return value
