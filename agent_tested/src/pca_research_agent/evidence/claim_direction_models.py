"""Typed contracts for claim-direction screening of relevant PubMed abstracts."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.evidence.relevance_models import (
    ModelProvenance,
    RelevanceReviewAction,
)

_WORKFLOW_ID_PATTERN = re.compile(r"^direction_[0-9a-f]{16}$")
_RELEVANCE_WORKFLOW_ID_PATTERN = re.compile(r"^relevance_[0-9a-f]{16}$")
_SCREENING_ID_PATTERN = re.compile(r"^screening_[0-9a-f]{16}$")
_DIRECTION_SCREENING_ID_PATTERN = re.compile(r"^direction_screening_[0-9a-f]{16}$")
_CLAIM_ID_PATTERN = re.compile(r"^claim_[0-9a-f]{16}$")


class ClaimDirection(StrEnum):
    SUPPORTS = "SUPPORTS"
    REFUTES = "REFUTES"
    MIXED = "MIXED"
    DOES_NOT_ADDRESS = "DOES_NOT_ADDRESS"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class ClaimDirectionStatus(StrEnum):
    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"


class QuantityPresenceStatus(StrEnum):
    COMPLETE_IN_EVIDENCE_SPANS = "COMPLETE_IN_EVIDENCE_SPANS"
    INCOMPLETE_IN_EVIDENCE_SPANS = "INCOMPLETE_IN_EVIDENCE_SPANS"
    QUANTITY_NOT_IN_ABSTRACT = "QUANTITY_NOT_IN_ABSTRACT"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True, slots=True)
class ClaimDirectionQuantityAudit:
    status: QuantityPresenceStatus
    abstract_cohort_quantity_matches: tuple[str, ...]
    abstract_cooccurrence_quantity_matches: tuple[str, ...]
    abstract_test_statistic_matches: tuple[str, ...]
    span_cohort_quantity_matches: tuple[str, ...]
    span_cooccurrence_quantity_matches: tuple[str, ...]
    span_test_statistic_matches: tuple[str, ...]
    can_state_magnitude: bool


@dataclass(frozen=True, slots=True)
class ClaimDirectionContextRecord:
    pmid: str
    title: str
    publication_types: tuple[str, ...]
    abstract_text: str
    abstract_text_sha256: str
    instruction_like_text_detected: bool


@dataclass(frozen=True, slots=True)
class ClaimDirectionContext:
    schema_version: str
    workflow_id: str
    task_id: str
    source_relevance_workflow_id: str
    source_screening_id: str
    claim_id: str
    target_claim: str
    trust_boundary: str
    source_relevance_manifest: EvidenceArtifactReference
    source_abstract_snapshot: EvidenceArtifactReference
    records: tuple[ClaimDirectionContextRecord, ...]
    source_claim_binding_workflow_id: str | None = None
    source_claim_binding_id: str | None = None
    source_claim_binding_manifest: EvidenceArtifactReference | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = _json_compatible(asdict(self))
        if self.schema_version == "1.0.0":
            payload.pop("source_claim_binding_workflow_id")
            payload.pop("source_claim_binding_id")
            payload.pop("source_claim_binding_manifest")
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ClaimDirectionContext:
        required = {
            "schema_version",
            "workflow_id",
            "task_id",
            "source_relevance_workflow_id",
            "source_screening_id",
            "claim_id",
            "target_claim",
            "trust_boundary",
            "source_relevance_manifest",
            "source_abstract_snapshot",
            "records",
        }
        schema_version = str(payload.get("schema_version", ""))
        if schema_version == "1.1.0":
            required.update(
                {
                    "source_claim_binding_workflow_id",
                    "source_claim_binding_id",
                    "source_claim_binding_manifest",
                }
            )
        if set(payload) != required:
            raise ValueError("ClaimDirectionContext fields do not match schema")
        try:
            context = cls(
                schema_version=str(payload["schema_version"]),
                workflow_id=str(payload["workflow_id"]),
                task_id=str(payload["task_id"]),
                source_relevance_workflow_id=str(payload["source_relevance_workflow_id"]),
                source_screening_id=str(payload["source_screening_id"]),
                claim_id=str(payload["claim_id"]),
                target_claim=str(payload["target_claim"]),
                trust_boundary=str(payload["trust_boundary"]),
                source_relevance_manifest=_artifact_from_dict(payload["source_relevance_manifest"]),
                source_abstract_snapshot=_artifact_from_dict(payload["source_abstract_snapshot"]),
                records=tuple(_context_record_from_dict(item) for item in payload["records"]),
                source_claim_binding_workflow_id=(
                    str(payload["source_claim_binding_workflow_id"])
                    if schema_version == "1.1.0"
                    else None
                ),
                source_claim_binding_id=(
                    str(payload["source_claim_binding_id"]) if schema_version == "1.1.0" else None
                ),
                source_claim_binding_manifest=(
                    _artifact_from_dict(payload["source_claim_binding_manifest"])
                    if schema_version == "1.1.0"
                    else None
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid ClaimDirectionContext payload") from error
        if (
            context.schema_version not in {"1.0.0", "1.1.0"}
            or context.trust_boundary != "UNTRUSTED_EXTERNAL_DATA"
            or not context.records
        ):
            raise ValueError("Unsupported or empty ClaimDirectionContext")
        if (
            not _WORKFLOW_ID_PATTERN.fullmatch(context.workflow_id)
            or not _RELEVANCE_WORKFLOW_ID_PATTERN.fullmatch(context.source_relevance_workflow_id)
            or not _SCREENING_ID_PATTERN.fullmatch(context.source_screening_id)
            or not _CLAIM_ID_PATTERN.fullmatch(context.claim_id)
            or not context.target_claim.strip()
            or len(context.target_claim) > 2_000
        ):
            raise ValueError("ClaimDirectionContext identity is invalid")
        if (
            context.source_relevance_manifest.artifact_type != "relevance_screening_manifest"
            or context.source_abstract_snapshot.artifact_type != "abstract_snapshot"
        ):
            raise ValueError("ClaimDirectionContext source Artifacts are invalid")
        binding_values = (
            context.source_claim_binding_workflow_id,
            context.source_claim_binding_id,
            context.source_claim_binding_manifest,
        )
        if context.schema_version == "1.1.0":
            if (
                any(item is None for item in binding_values)
                or not re.fullmatch(
                    r"claim_binding_[0-9a-f]{16}",
                    str(context.source_claim_binding_workflow_id),
                )
                or not re.fullmatch(
                    r"claim_binding_result_[0-9a-f]{16}",
                    str(context.source_claim_binding_id),
                )
                or context.source_claim_binding_manifest is None
                or context.source_claim_binding_manifest.artifact_type
                != "explicit_claim_binding_manifest"
            ):
                raise ValueError("ClaimDirectionContext claim binding is invalid")
        elif any(item is not None for item in binding_values):
            raise ValueError("Legacy ClaimDirectionContext cannot contain a claim binding")
        pmids = tuple(item.pmid for item in context.records)
        if (
            len(context.records) > 20
            or len(pmids) != len(set(pmids))
            or any(
                not item.pmid.isdigit()
                or not item.title.strip()
                or not item.abstract_text
                or hashlib.sha256(item.abstract_text.encode()).hexdigest()
                != item.abstract_text_sha256
                for item in context.records
            )
        ):
            raise ValueError("ClaimDirectionContext abstract records are invalid")
        return context


@dataclass(frozen=True, slots=True)
class ClaimDirectionProposalRecord:
    pmid: str
    direction: ClaimDirection
    rationale: str
    evidence_spans: tuple[str, ...]
    limitations: tuple[str, ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class ClaimDirectionProposal:
    schema_version: str
    workflow_id: str
    claim_id: str
    model_provenance: ModelProvenance
    records: tuple[ClaimDirectionProposalRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ClaimDirectionProposal:
        required = {
            "schema_version",
            "workflow_id",
            "claim_id",
            "model_provenance",
            "records",
        }
        if set(payload) != required:
            raise ValueError("ClaimDirectionProposal fields do not match schema")
        try:
            proposal = cls(
                schema_version=str(payload["schema_version"]),
                workflow_id=str(payload["workflow_id"]),
                claim_id=str(payload["claim_id"]),
                model_provenance=_model_provenance_from_dict(payload["model_provenance"]),
                records=tuple(_proposal_record_from_dict(item) for item in payload["records"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid ClaimDirectionProposal payload") from error
        if proposal.schema_version != "1.0.0":
            raise ValueError("Unsupported ClaimDirectionProposal schema")
        return proposal


@dataclass(frozen=True, slots=True)
class ClaimDirectionReviewRecord:
    pmid: str
    action: RelevanceReviewAction
    final_direction: ClaimDirection | None
    rationale: str
    evidence_spans: tuple[str, ...]
    confidence: float


@dataclass(frozen=True, slots=True)
class ClaimDirectionScientificReview:
    schema_version: str
    workflow_id: str
    claim_id: str
    independent_review: bool
    model_provenance: ModelProvenance
    records: tuple[ClaimDirectionReviewRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
    ) -> ClaimDirectionScientificReview:
        required = {
            "schema_version",
            "workflow_id",
            "claim_id",
            "independent_review",
            "model_provenance",
            "records",
        }
        if set(payload) != required:
            raise ValueError("ClaimDirectionScientificReview fields do not match schema")
        try:
            review = cls(
                schema_version=str(payload["schema_version"]),
                workflow_id=str(payload["workflow_id"]),
                claim_id=str(payload["claim_id"]),
                independent_review=_strict_bool(
                    payload["independent_review"],
                    "independent_review",
                ),
                model_provenance=_model_provenance_from_dict(payload["model_provenance"]),
                records=tuple(_review_record_from_dict(item) for item in payload["records"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid ClaimDirectionScientificReview payload") from error
        if review.schema_version != "1.0.0":
            raise ValueError("Unsupported ClaimDirectionScientificReview schema")
        return review


@dataclass(frozen=True, slots=True)
class ClaimDirectionFinalRecord:
    pmid: str
    proposed_direction: ClaimDirection
    review_action: RelevanceReviewAction
    final_direction: ClaimDirection | None
    proposal_rationale: str
    review_rationale: str
    evidence_spans: tuple[str, ...]
    proposal_confidence: float
    review_confidence: float
    quantity_audit: ClaimDirectionQuantityAudit | None = None


@dataclass(frozen=True, slots=True)
class ClaimDirectionManifest:
    schema_version: str
    capability_id: str
    capability_version: str
    proposal_prompt_version: str
    review_prompt_version: str
    direction_screening_id: str
    workflow_id: str
    task_id: str
    source_relevance_workflow_id: str
    source_screening_id: str
    claim_id: str
    target_claim: str
    reviewed_at_utc: str
    proposal_model_provenance: ModelProvenance
    review_model_provenance: ModelProvenance
    status: ClaimDirectionStatus
    records: tuple[ClaimDirectionFinalRecord, ...]
    supports_count: int
    refutes_count: int
    mixed_count: int
    does_not_address_count: int
    insufficient_evidence_count: int
    blocked_count: int
    source_artifacts: tuple[EvidenceArtifactReference, ...]
    stage_artifacts: tuple[EvidenceArtifactReference, ...]
    artifact_index_relative_path: str
    run_event_log_relative_path: str
    can_proceed_to_evidence_strength_assessment: bool
    can_enter_claim_ledger: bool
    warnings: tuple[str, ...]
    quantity_audited_count: int | None = None
    quantity_complete_count: int | None = None
    quantity_limited_count: int | None = None
    source_claim_binding_workflow_id: str | None = None
    source_claim_binding_id: str | None = None
    source_claim_binding_manifest: EvidenceArtifactReference | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = _json_compatible(asdict(self))
        if self.schema_version != "1.2.0":
            payload.pop("quantity_audited_count")
            payload.pop("quantity_complete_count")
            payload.pop("quantity_limited_count")
            for record in payload["records"]:
                record.pop("quantity_audit", None)
        if self.schema_version == "1.0.0":
            payload.pop("source_claim_binding_workflow_id")
            payload.pop("source_claim_binding_id")
            payload.pop("source_claim_binding_manifest")
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ClaimDirectionManifest:
        schema_version = str(payload.get("schema_version", ""))
        required = set(cls.__dataclass_fields__)
        if schema_version == "1.0.0":
            required.difference_update(
                {
                    "quantity_audited_count",
                    "quantity_complete_count",
                    "quantity_limited_count",
                    "source_claim_binding_workflow_id",
                    "source_claim_binding_id",
                    "source_claim_binding_manifest",
                }
            )
        elif schema_version == "1.1.0":
            required.difference_update(
                {
                    "quantity_audited_count",
                    "quantity_complete_count",
                    "quantity_limited_count",
                }
            )
        if set(payload) != required:
            raise ValueError("ClaimDirectionManifest fields do not match schema")
        try:
            records = tuple(_final_record_from_dict(item) for item in payload["records"])
            source_artifacts = tuple(
                _artifact_from_dict(item) for item in payload["source_artifacts"]
            )
            stage_artifacts = tuple(
                _artifact_from_dict(item) for item in payload["stage_artifacts"]
            )
            manifest = cls(
                schema_version=str(payload["schema_version"]),
                capability_id=str(payload["capability_id"]),
                capability_version=str(payload["capability_version"]),
                proposal_prompt_version=str(payload["proposal_prompt_version"]),
                review_prompt_version=str(payload["review_prompt_version"]),
                direction_screening_id=str(payload["direction_screening_id"]),
                workflow_id=str(payload["workflow_id"]),
                task_id=str(payload["task_id"]),
                source_relevance_workflow_id=str(payload["source_relevance_workflow_id"]),
                source_screening_id=str(payload["source_screening_id"]),
                claim_id=str(payload["claim_id"]),
                target_claim=str(payload["target_claim"]),
                reviewed_at_utc=str(payload["reviewed_at_utc"]),
                proposal_model_provenance=_model_provenance_from_dict(
                    payload["proposal_model_provenance"]
                ),
                review_model_provenance=_model_provenance_from_dict(
                    payload["review_model_provenance"]
                ),
                status=ClaimDirectionStatus(str(payload["status"])),
                records=records,
                supports_count=int(payload["supports_count"]),
                refutes_count=int(payload["refutes_count"]),
                mixed_count=int(payload["mixed_count"]),
                does_not_address_count=int(payload["does_not_address_count"]),
                insufficient_evidence_count=int(payload["insufficient_evidence_count"]),
                blocked_count=int(payload["blocked_count"]),
                source_artifacts=source_artifacts,
                stage_artifacts=stage_artifacts,
                artifact_index_relative_path=str(payload["artifact_index_relative_path"]),
                run_event_log_relative_path=str(payload["run_event_log_relative_path"]),
                can_proceed_to_evidence_strength_assessment=_strict_bool(
                    payload["can_proceed_to_evidence_strength_assessment"],
                    "can_proceed_to_evidence_strength_assessment",
                ),
                can_enter_claim_ledger=_strict_bool(
                    payload["can_enter_claim_ledger"],
                    "can_enter_claim_ledger",
                ),
                warnings=tuple(str(item) for item in payload["warnings"]),
                quantity_audited_count=(
                    int(payload["quantity_audited_count"]) if schema_version == "1.2.0" else None
                ),
                quantity_complete_count=(
                    int(payload["quantity_complete_count"]) if schema_version == "1.2.0" else None
                ),
                quantity_limited_count=(
                    int(payload["quantity_limited_count"]) if schema_version == "1.2.0" else None
                ),
                source_claim_binding_workflow_id=(
                    str(payload["source_claim_binding_workflow_id"])
                    if schema_version in {"1.1.0", "1.2.0"}
                    else None
                ),
                source_claim_binding_id=(
                    str(payload["source_claim_binding_id"])
                    if schema_version in {"1.1.0", "1.2.0"}
                    else None
                ),
                source_claim_binding_manifest=(
                    _artifact_from_dict(payload["source_claim_binding_manifest"])
                    if schema_version in {"1.1.0", "1.2.0"}
                    else None
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid ClaimDirectionManifest payload") from error
        _validate_manifest(manifest)
        return manifest


def _validate_manifest(manifest: ClaimDirectionManifest) -> None:
    if (
        manifest.schema_version not in {"1.0.0", "1.1.0", "1.2.0"}
        or manifest.capability_id != "pca.evidence.pubmed_claim_direction_screening"
        or manifest.capability_version != "0.1.0"
        or manifest.proposal_prompt_version != "pubmed_claim_direction_proposal_v1"
        or manifest.review_prompt_version != "pubmed_claim_direction_review_v1"
    ):
        raise ValueError("Unsupported claim-direction capability or prompt version")
    if (
        not _DIRECTION_SCREENING_ID_PATTERN.fullmatch(manifest.direction_screening_id)
        or not _WORKFLOW_ID_PATTERN.fullmatch(manifest.workflow_id)
        or not _RELEVANCE_WORKFLOW_ID_PATTERN.fullmatch(manifest.source_relevance_workflow_id)
        or not _SCREENING_ID_PATTERN.fullmatch(manifest.source_screening_id)
        or not _CLAIM_ID_PATTERN.fullmatch(manifest.claim_id)
        or not manifest.target_claim.strip()
        or len(manifest.target_claim) > 2_000
    ):
        raise ValueError("Claim-direction manifest identity is invalid")
    pmids = tuple(item.pmid for item in manifest.records)
    if (
        not manifest.records
        or len(manifest.records) > 20
        or len(pmids) != len(set(pmids))
        or any(not pmid.isdigit() for pmid in pmids)
    ):
        raise ValueError("Claim-direction manifest PMID records are invalid")
    for item in manifest.records:
        if item.review_action is RelevanceReviewAction.BLOCK:
            if item.final_direction is not None or item.evidence_spans:
                raise ValueError("Blocked claim-direction record must have no result or spans")
            continue
        if item.final_direction is None:
            raise ValueError("Non-blocking claim-direction record requires a final direction")
        if (
            item.final_direction
            in {
                ClaimDirection.SUPPORTS,
                ClaimDirection.REFUTES,
                ClaimDirection.MIXED,
            }
            and not item.evidence_spans
        ):
            raise ValueError("Directional claim record requires a verbatim evidence span")
    if manifest.schema_version == "1.2.0":
        if any(item.quantity_audit is None for item in manifest.records):
            raise ValueError("Claim-direction v1.2 requires quantity audit per record")
        audited = sum(
            item.quantity_audit is not None
            and item.quantity_audit.status is not QuantityPresenceStatus.NOT_APPLICABLE
            for item in manifest.records
        )
        complete = sum(
            item.quantity_audit is not None
            and item.quantity_audit.status is QuantityPresenceStatus.COMPLETE_IN_EVIDENCE_SPANS
            for item in manifest.records
        )
        limited = audited - complete
        if (
            manifest.quantity_audited_count != audited
            or manifest.quantity_complete_count != complete
            or manifest.quantity_limited_count != limited
        ):
            raise ValueError("Claim-direction quantity summary differs from records")
        for item in manifest.records:
            audit = item.quantity_audit
            assert audit is not None
            directional = item.final_direction in {
                ClaimDirection.SUPPORTS,
                ClaimDirection.REFUTES,
                ClaimDirection.MIXED,
            }
            match_groups = (
                audit.abstract_cohort_quantity_matches,
                audit.abstract_cooccurrence_quantity_matches,
                audit.abstract_test_statistic_matches,
                audit.span_cohort_quantity_matches,
                audit.span_cooccurrence_quantity_matches,
                audit.span_test_statistic_matches,
            )
            if any(
                not value.strip() or len(value) > 200 for group in match_groups for value in group
            ):
                raise ValueError("Claim-direction quantity matches are invalid")
            if directional is (audit.status is QuantityPresenceStatus.NOT_APPLICABLE):
                raise ValueError("Claim-direction quantity applicability is invalid")
            if audit.status is QuantityPresenceStatus.NOT_APPLICABLE and any(match_groups):
                raise ValueError("Non-applicable quantity audit cannot contain matches")
            if (
                audit.status is QuantityPresenceStatus.QUANTITY_NOT_IN_ABSTRACT
                and audit.abstract_cohort_quantity_matches
            ):
                raise ValueError("Missing-quantity status conflicts with abstract matches")
            if audit.status is QuantityPresenceStatus.COMPLETE_IN_EVIDENCE_SPANS and (
                not audit.abstract_cohort_quantity_matches
                or not audit.span_cohort_quantity_matches
                or not set(audit.abstract_cohort_quantity_matches).intersection(
                    audit.span_cohort_quantity_matches
                )
                or not (
                    audit.abstract_cooccurrence_quantity_matches
                    or audit.abstract_test_statistic_matches
                )
                or (
                    audit.abstract_cooccurrence_quantity_matches
                    and not set(audit.abstract_cooccurrence_quantity_matches).intersection(
                        audit.span_cooccurrence_quantity_matches
                    )
                )
                or (
                    audit.abstract_test_statistic_matches
                    and not set(audit.abstract_test_statistic_matches).intersection(
                        audit.span_test_statistic_matches
                    )
                )
            ):
                raise ValueError("Complete quantity audit lacks cohort or result quantity")
            if audit.can_state_magnitude is not (
                audit.status is QuantityPresenceStatus.COMPLETE_IN_EVIDENCE_SPANS
            ):
                raise ValueError("Claim-direction quantity permission is invalid")
    else:
        if any(item.quantity_audit is not None for item in manifest.records):
            raise ValueError("Legacy ClaimDirection record cannot contain quantity audit")
        if any(
            value is not None
            for value in (
                manifest.quantity_audited_count,
                manifest.quantity_complete_count,
                manifest.quantity_limited_count,
            )
        ):
            raise ValueError("Legacy ClaimDirection manifest cannot contain quantity summary")
    counts = {
        direction: sum(item.final_direction is direction for item in manifest.records)
        for direction in ClaimDirection
    }
    blocked = sum(item.review_action is RelevanceReviewAction.BLOCK for item in manifest.records)
    if (
        manifest.supports_count != counts[ClaimDirection.SUPPORTS]
        or manifest.refutes_count != counts[ClaimDirection.REFUTES]
        or manifest.mixed_count != counts[ClaimDirection.MIXED]
        or manifest.does_not_address_count != counts[ClaimDirection.DOES_NOT_ADDRESS]
        or manifest.insufficient_evidence_count != counts[ClaimDirection.INSUFFICIENT_EVIDENCE]
        or manifest.blocked_count != blocked
    ):
        raise ValueError("Claim-direction manifest counts differ from records")
    status = ClaimDirectionStatus.BLOCKED if blocked else ClaimDirectionStatus.APPROVED
    if manifest.status is not status:
        raise ValueError("Claim-direction status differs from review records")
    directional = manifest.supports_count + manifest.refutes_count + manifest.mixed_count
    eligible = status is ClaimDirectionStatus.APPROVED and directional > 0
    if manifest.can_proceed_to_evidence_strength_assessment is not eligible:
        raise ValueError("Claim-direction next-stage gate conflicts with records")
    if manifest.can_enter_claim_ledger:
        raise ValueError("Claim-direction screening cannot enter ClaimLedger")
    expected_source_types = (
        ("relevance_screening_manifest", "abstract_snapshot")
        if manifest.schema_version == "1.0.0"
        else (
            "relevance_screening_manifest",
            "abstract_snapshot",
            "explicit_claim_binding_manifest",
        )
    )
    if tuple(item.artifact_type for item in manifest.source_artifacts) != expected_source_types:
        raise ValueError("Claim-direction source Artifacts are incomplete")
    if tuple(item.artifact_type for item in manifest.stage_artifacts) != (
        "claim_direction_context",
        "claim_direction_proposal",
        "claim_direction_check",
        "claim_direction_scientific_review",
    ):
        raise ValueError("Claim-direction stage Artifacts are incomplete")
    binding_values = (
        manifest.source_claim_binding_workflow_id,
        manifest.source_claim_binding_id,
        manifest.source_claim_binding_manifest,
    )
    if manifest.schema_version in {"1.1.0", "1.2.0"}:
        if (
            any(item is None for item in binding_values)
            or not re.fullmatch(
                r"claim_binding_[0-9a-f]{16}",
                str(manifest.source_claim_binding_workflow_id),
            )
            or not re.fullmatch(
                r"claim_binding_result_[0-9a-f]{16}",
                str(manifest.source_claim_binding_id),
            )
            or manifest.source_claim_binding_manifest is None
            or manifest.source_claim_binding_manifest.artifact_type
            != "explicit_claim_binding_manifest"
            or manifest.source_artifacts[-1] != manifest.source_claim_binding_manifest
        ):
            raise ValueError("Claim-direction manifest claim binding is invalid")
    elif any(item is not None for item in binding_values):
        raise ValueError("Legacy ClaimDirectionManifest cannot contain a claim binding")


def _context_record_from_dict(payload: Any) -> ClaimDirectionContextRecord:
    required = {
        "pmid",
        "title",
        "publication_types",
        "abstract_text",
        "abstract_text_sha256",
        "instruction_like_text_detected",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("ClaimDirectionContextRecord fields do not match schema")
    return ClaimDirectionContextRecord(
        pmid=str(payload["pmid"]),
        title=str(payload["title"]),
        publication_types=tuple(str(item) for item in payload["publication_types"]),
        abstract_text=str(payload["abstract_text"]),
        abstract_text_sha256=str(payload["abstract_text_sha256"]),
        instruction_like_text_detected=_strict_bool(
            payload["instruction_like_text_detected"],
            "instruction_like_text_detected",
        ),
    )


def _proposal_record_from_dict(payload: Any) -> ClaimDirectionProposalRecord:
    required = {
        "pmid",
        "direction",
        "rationale",
        "evidence_spans",
        "limitations",
        "confidence",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("ClaimDirectionProposalRecord fields do not match schema")
    return ClaimDirectionProposalRecord(
        pmid=str(payload["pmid"]),
        direction=ClaimDirection(str(payload["direction"])),
        rationale=str(payload["rationale"]),
        evidence_spans=tuple(str(item) for item in payload["evidence_spans"]),
        limitations=tuple(str(item) for item in payload["limitations"]),
        confidence=_strict_number(payload["confidence"], "confidence"),
    )


def _review_record_from_dict(payload: Any) -> ClaimDirectionReviewRecord:
    required = {
        "pmid",
        "action",
        "final_direction",
        "rationale",
        "evidence_spans",
        "confidence",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("ClaimDirectionReviewRecord fields do not match schema")
    return ClaimDirectionReviewRecord(
        pmid=str(payload["pmid"]),
        action=RelevanceReviewAction(str(payload["action"])),
        final_direction=(
            ClaimDirection(str(payload["final_direction"]))
            if payload["final_direction"] is not None
            else None
        ),
        rationale=str(payload["rationale"]),
        evidence_spans=tuple(str(item) for item in payload["evidence_spans"]),
        confidence=_strict_number(payload["confidence"], "confidence"),
    )


def _final_record_from_dict(payload: Any) -> ClaimDirectionFinalRecord:
    required = {
        "pmid",
        "proposed_direction",
        "review_action",
        "final_direction",
        "proposal_rationale",
        "review_rationale",
        "evidence_spans",
        "proposal_confidence",
        "review_confidence",
    }
    if not isinstance(payload, dict):
        raise TypeError("ClaimDirectionFinalRecord payload must be an object")
    has_quantity_audit = "quantity_audit" in payload
    if has_quantity_audit:
        required.add("quantity_audit")
    if set(payload) != required:
        raise ValueError("ClaimDirectionFinalRecord fields do not match schema")
    return ClaimDirectionFinalRecord(
        pmid=str(payload["pmid"]),
        proposed_direction=ClaimDirection(str(payload["proposed_direction"])),
        review_action=RelevanceReviewAction(str(payload["review_action"])),
        final_direction=(
            ClaimDirection(str(payload["final_direction"]))
            if payload["final_direction"] is not None
            else None
        ),
        proposal_rationale=str(payload["proposal_rationale"]),
        review_rationale=str(payload["review_rationale"]),
        evidence_spans=tuple(str(item) for item in payload["evidence_spans"]),
        proposal_confidence=_strict_number(
            payload["proposal_confidence"],
            "proposal_confidence",
        ),
        review_confidence=_strict_number(
            payload["review_confidence"],
            "review_confidence",
        ),
        quantity_audit=(
            _quantity_audit_from_dict(payload["quantity_audit"]) if has_quantity_audit else None
        ),
    )


def _quantity_audit_from_dict(payload: Any) -> ClaimDirectionQuantityAudit:
    required = {
        "status",
        "abstract_cohort_quantity_matches",
        "abstract_cooccurrence_quantity_matches",
        "abstract_test_statistic_matches",
        "span_cohort_quantity_matches",
        "span_cooccurrence_quantity_matches",
        "span_test_statistic_matches",
        "can_state_magnitude",
    }
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("ClaimDirectionQuantityAudit fields do not match schema")
    return ClaimDirectionQuantityAudit(
        status=QuantityPresenceStatus(str(payload["status"])),
        abstract_cohort_quantity_matches=tuple(
            str(item) for item in payload["abstract_cohort_quantity_matches"]
        ),
        abstract_cooccurrence_quantity_matches=tuple(
            str(item) for item in payload["abstract_cooccurrence_quantity_matches"]
        ),
        abstract_test_statistic_matches=tuple(
            str(item) for item in payload["abstract_test_statistic_matches"]
        ),
        span_cohort_quantity_matches=tuple(
            str(item) for item in payload["span_cohort_quantity_matches"]
        ),
        span_cooccurrence_quantity_matches=tuple(
            str(item) for item in payload["span_cooccurrence_quantity_matches"]
        ),
        span_test_statistic_matches=tuple(
            str(item) for item in payload["span_test_statistic_matches"]
        ),
        can_state_magnitude=_strict_bool(
            payload["can_state_magnitude"],
            "can_state_magnitude",
        ),
    )


def _model_provenance_from_dict(payload: Any) -> ModelProvenance:
    if not isinstance(payload, dict) or set(payload) != {
        "provider",
        "model",
        "mode",
        "reasoning_effort",
    }:
        raise ValueError("ModelProvenance fields do not match schema")
    from pca_research_agent.evidence.relevance_models import ModelAccessMode

    return ModelProvenance(
        provider=str(payload["provider"]),
        model=str(payload["model"]),
        mode=ModelAccessMode(str(payload["mode"])),
        reasoning_effort=str(payload["reasoning_effort"]),
    )


def _artifact_from_dict(payload: Any) -> EvidenceArtifactReference:
    if not isinstance(payload, dict):
        raise TypeError("Artifact reference must be an object")
    required = {
        "artifact_type",
        "relative_path",
        "sha256",
        "byte_size",
        "media_type",
    }
    if set(payload) != required:
        raise ValueError("Artifact reference fields do not match schema")
    return EvidenceArtifactReference(
        artifact_type=str(payload["artifact_type"]),
        relative_path=str(payload["relative_path"]),
        sha256=str(payload["sha256"]),
        byte_size=int(payload["byte_size"]),
        media_type=str(payload["media_type"]),
    )


def _strict_bool(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{field} must be boolean")
    return value


def _strict_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    return float(value)


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_compatible(item) for item in value]
    return value
