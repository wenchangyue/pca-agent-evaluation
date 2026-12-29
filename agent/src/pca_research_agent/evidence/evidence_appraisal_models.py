"""Typed contracts for abstract-level evidence-appraisal readiness."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from pca_research_agent.evidence.claim_direction_models import ClaimDirection
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.evidence.relevance_models import (
    ModelAccessMode,
    ModelProvenance,
    RelevanceReviewAction,
)

_WORKFLOW_ID_PATTERN = re.compile(r"^appraisal_[0-9a-f]{16}$")
_DIRECTION_WORKFLOW_ID_PATTERN = re.compile(r"^direction_[0-9a-f]{16}$")
_DIRECTION_SCREENING_ID_PATTERN = re.compile(
    r"^direction_screening_[0-9a-f]{16}$"
)
_APPRAISAL_ID_PATTERN = re.compile(r"^appraisal_result_[0-9a-f]{16}$")
_CLAIM_ID_PATTERN = re.compile(r"^claim_[0-9a-f]{16}$")


class EvidenceClaimType(StrEnum):
    INTERVENTION_EFFECT = "INTERVENTION_EFFECT"
    DIAGNOSTIC_ACCURACY = "DIAGNOSTIC_ACCURACY"
    PROGNOSTIC_FACTOR = "PROGNOSTIC_FACTOR"
    PREDICTION_MODEL = "PREDICTION_MODEL"
    ETIOLOGIC_ASSOCIATION = "ETIOLOGIC_ASSOCIATION"
    MECHANISTIC = "MECHANISTIC"
    DESCRIPTIVE = "DESCRIPTIVE"
    OTHER = "OTHER"


class EvidenceStudyDesign(StrEnum):
    SYSTEMATIC_REVIEW_META_ANALYSIS = "SYSTEMATIC_REVIEW_META_ANALYSIS"
    RANDOMIZED_TRIAL = "RANDOMIZED_TRIAL"
    NONRANDOMIZED_INTERVENTION = "NONRANDOMIZED_INTERVENTION"
    PROSPECTIVE_COHORT = "PROSPECTIVE_COHORT"
    RETROSPECTIVE_COHORT = "RETROSPECTIVE_COHORT"
    CASE_CONTROL = "CASE_CONTROL"
    CROSS_SECTIONAL = "CROSS_SECTIONAL"
    DIAGNOSTIC_ACCURACY = "DIAGNOSTIC_ACCURACY"
    PREDICTION_MODEL_DEVELOPMENT = "PREDICTION_MODEL_DEVELOPMENT"
    PREDICTION_MODEL_VALIDATION = "PREDICTION_MODEL_VALIDATION"
    HUMAN_MECHANISTIC = "HUMAN_MECHANISTIC"
    PRECLINICAL_ANIMAL = "PRECLINICAL_ANIMAL"
    IN_VITRO = "IN_VITRO"
    CASE_SERIES_OR_REPORT = "CASE_SERIES_OR_REPORT"
    NARRATIVE_REVIEW = "NARRATIVE_REVIEW"
    OTHER = "OTHER"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class AppraisalRouteProfile(StrEnum):
    SYSTEMATIC_REVIEW_APPRAISAL = "SYSTEMATIC_REVIEW_APPRAISAL"
    RANDOMIZED_INTERVENTION_APPRAISAL = (
        "RANDOMIZED_INTERVENTION_APPRAISAL"
    )
    NONRANDOMIZED_INTERVENTION_APPRAISAL = (
        "NONRANDOMIZED_INTERVENTION_APPRAISAL"
    )
    DIAGNOSTIC_ACCURACY_APPRAISAL = "DIAGNOSTIC_ACCURACY_APPRAISAL"
    PREDICTION_MODEL_APPRAISAL = "PREDICTION_MODEL_APPRAISAL"
    OBSERVATIONAL_EXPOSURE_APPRAISAL = (
        "OBSERVATIONAL_EXPOSURE_APPRAISAL"
    )
    PROGNOSTIC_FACTOR_APPRAISAL = "PROGNOSTIC_FACTOR_APPRAISAL"
    MECHANISTIC_APPRAISAL = "MECHANISTIC_APPRAISAL"
    GENERAL_MANUAL_APPRAISAL = "GENERAL_MANUAL_APPRAISAL"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class AppraisalReadiness(StrEnum):
    READY_FOR_FULL_TEXT_APPRAISAL = "READY_FOR_FULL_TEXT_APPRAISAL"
    MANUAL_TRIAGE_REQUIRED = "MANUAL_TRIAGE_REQUIRED"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


class EvidenceAppraisalStatus(StrEnum):
    APPROVED = "APPROVED"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalContextRecord:
    pmid: str
    title: str
    publication_types: tuple[str, ...]
    abstract_text: str
    abstract_text_sha256: str
    instruction_like_text_detected: bool
    source_direction: ClaimDirection


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalContext:
    schema_version: str
    workflow_id: str
    task_id: str
    source_direction_workflow_id: str
    source_direction_screening_id: str
    claim_id: str
    target_claim: str
    trust_boundary: str
    source_direction_manifest: EvidenceArtifactReference
    source_direction_context: EvidenceArtifactReference
    records: tuple[EvidenceAppraisalContextRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceAppraisalContext:
        _require_exact_fields(payload, cls, "EvidenceAppraisalContext")
        try:
            context = cls(
                schema_version=_strict_string(
                    payload["schema_version"], "schema_version"
                ),
                workflow_id=_strict_string(payload["workflow_id"], "workflow_id"),
                task_id=_strict_string(payload["task_id"], "task_id"),
                source_direction_workflow_id=_strict_string(
                    payload["source_direction_workflow_id"],
                    "source_direction_workflow_id",
                ),
                source_direction_screening_id=_strict_string(
                    payload["source_direction_screening_id"],
                    "source_direction_screening_id",
                ),
                claim_id=_strict_string(payload["claim_id"], "claim_id"),
                target_claim=_strict_string(
                    payload["target_claim"], "target_claim"
                ),
                trust_boundary=_strict_string(
                    payload["trust_boundary"], "trust_boundary"
                ),
                source_direction_manifest=_artifact_from_dict(
                    payload["source_direction_manifest"]
                ),
                source_direction_context=_artifact_from_dict(
                    payload["source_direction_context"]
                ),
                records=tuple(
                    _context_record_from_dict(item) for item in payload["records"]
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid EvidenceAppraisalContext payload") from error
        if (
            context.schema_version != "1.0.0"
            or context.trust_boundary != "UNTRUSTED_EXTERNAL_DATA"
            or not context.records
        ):
            raise ValueError("Unsupported or empty EvidenceAppraisalContext")
        if (
            not _WORKFLOW_ID_PATTERN.fullmatch(context.workflow_id)
            or not _DIRECTION_WORKFLOW_ID_PATTERN.fullmatch(
                context.source_direction_workflow_id
            )
            or not _DIRECTION_SCREENING_ID_PATTERN.fullmatch(
                context.source_direction_screening_id
            )
            or not _CLAIM_ID_PATTERN.fullmatch(context.claim_id)
            or not context.target_claim.strip()
            or len(context.target_claim) > 2_000
        ):
            raise ValueError("EvidenceAppraisalContext identity is invalid")
        if (
            context.source_direction_manifest.artifact_type
            != "claim_direction_manifest"
            or context.source_direction_context.artifact_type
            != "claim_direction_context"
        ):
            raise ValueError("EvidenceAppraisalContext source Artifacts are invalid")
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
                or item.source_direction
                not in {
                    ClaimDirection.SUPPORTS,
                    ClaimDirection.REFUTES,
                    ClaimDirection.MIXED,
                }
                for item in context.records
            )
        ):
            raise ValueError("EvidenceAppraisalContext records are invalid")
        return context


@dataclass(frozen=True, slots=True)
class AbstractReportingSignals:
    sample_size_reported: bool
    effect_estimate_reported: bool
    uncertainty_interval_reported: bool
    sample_size_spans: tuple[str, ...]
    effect_estimate_spans: tuple[str, ...]
    uncertainty_interval_spans: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalProposalRecord:
    pmid: str
    study_design: EvidenceStudyDesign
    design_evidence_spans: tuple[str, ...]
    reporting_signals: AbstractReportingSignals
    rationale: str
    limitations: tuple[str, ...]
    classification_confidence: float


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalProposal:
    schema_version: str
    workflow_id: str
    claim_id: str
    claim_type: EvidenceClaimType
    claim_type_evidence_spans: tuple[str, ...]
    claim_type_rationale: str
    claim_type_classification_confidence: float
    model_provenance: ModelProvenance
    records: tuple[EvidenceAppraisalProposalRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceAppraisalProposal:
        _require_exact_fields(payload, cls, "EvidenceAppraisalProposal")
        try:
            proposal = cls(
                schema_version=_strict_string(
                    payload["schema_version"], "schema_version"
                ),
                workflow_id=_strict_string(payload["workflow_id"], "workflow_id"),
                claim_id=_strict_string(payload["claim_id"], "claim_id"),
                claim_type=EvidenceClaimType(
                    _strict_string(payload["claim_type"], "claim_type")
                ),
                claim_type_evidence_spans=_string_tuple(
                    payload["claim_type_evidence_spans"],
                    "claim_type_evidence_spans",
                ),
                claim_type_rationale=_strict_string(
                    payload["claim_type_rationale"], "claim_type_rationale"
                ),
                claim_type_classification_confidence=_strict_confidence(
                    payload["claim_type_classification_confidence"],
                    "claim_type_classification_confidence",
                ),
                model_provenance=_model_provenance_from_dict(
                    payload["model_provenance"]
                ),
                records=tuple(
                    _proposal_record_from_dict(item) for item in payload["records"]
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid EvidenceAppraisalProposal payload") from error
        if proposal.schema_version != "1.0.0":
            raise ValueError("Unsupported EvidenceAppraisalProposal schema")
        return proposal


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalReviewRecord:
    pmid: str
    action: RelevanceReviewAction
    final_study_design: EvidenceStudyDesign | None
    design_evidence_spans: tuple[str, ...]
    sample_size_reported: bool | None
    effect_estimate_reported: bool | None
    uncertainty_interval_reported: bool | None
    sample_size_spans: tuple[str, ...]
    effect_estimate_spans: tuple[str, ...]
    uncertainty_interval_spans: tuple[str, ...]
    rationale: str
    classification_confidence: float


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalScientificReview:
    schema_version: str
    workflow_id: str
    claim_id: str
    independent_review: bool
    claim_type_action: RelevanceReviewAction
    final_claim_type: EvidenceClaimType | None
    claim_type_evidence_spans: tuple[str, ...]
    claim_type_rationale: str
    claim_type_classification_confidence: float
    model_provenance: ModelProvenance
    records: tuple[EvidenceAppraisalReviewRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
    ) -> EvidenceAppraisalScientificReview:
        _require_exact_fields(payload, cls, "EvidenceAppraisalScientificReview")
        try:
            review = cls(
                schema_version=_strict_string(
                    payload["schema_version"], "schema_version"
                ),
                workflow_id=_strict_string(payload["workflow_id"], "workflow_id"),
                claim_id=_strict_string(payload["claim_id"], "claim_id"),
                independent_review=_strict_bool(
                    payload["independent_review"], "independent_review"
                ),
                claim_type_action=RelevanceReviewAction(
                    _strict_string(
                        payload["claim_type_action"], "claim_type_action"
                    )
                ),
                final_claim_type=(
                    EvidenceClaimType(
                        _strict_string(
                            payload["final_claim_type"], "final_claim_type"
                        )
                    )
                    if payload["final_claim_type"] is not None
                    else None
                ),
                claim_type_evidence_spans=_string_tuple(
                    payload["claim_type_evidence_spans"],
                    "claim_type_evidence_spans",
                ),
                claim_type_rationale=_strict_string(
                    payload["claim_type_rationale"], "claim_type_rationale"
                ),
                claim_type_classification_confidence=_strict_confidence(
                    payload["claim_type_classification_confidence"],
                    "claim_type_classification_confidence",
                ),
                model_provenance=_model_provenance_from_dict(
                    payload["model_provenance"]
                ),
                records=tuple(
                    _review_record_from_dict(item) for item in payload["records"]
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                "Invalid EvidenceAppraisalScientificReview payload"
            ) from error
        if (
            review.schema_version != "1.0.0"
            or not review.independent_review
        ):
            raise ValueError(
                "Unsupported or non-independent EvidenceAppraisalScientificReview"
            )
        return review


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalFinalRecord:
    pmid: str
    source_direction: ClaimDirection
    proposed_study_design: EvidenceStudyDesign
    review_action: RelevanceReviewAction
    final_study_design: EvidenceStudyDesign | None
    design_evidence_spans: tuple[str, ...]
    sample_size_reported: bool | None
    effect_estimate_reported: bool | None
    uncertainty_interval_reported: bool | None
    sample_size_spans: tuple[str, ...]
    effect_estimate_spans: tuple[str, ...]
    uncertainty_interval_spans: tuple[str, ...]
    appraisal_route_profile: AppraisalRouteProfile | None
    appraisal_readiness: AppraisalReadiness | None
    proposal_rationale: str
    review_rationale: str
    proposal_classification_confidence: float
    review_classification_confidence: float


@dataclass(frozen=True, slots=True)
class EvidenceAppraisalManifest:
    schema_version: str
    capability_id: str
    capability_version: str
    proposal_prompt_version: str
    review_prompt_version: str
    appraisal_id: str
    workflow_id: str
    task_id: str
    source_direction_workflow_id: str
    source_direction_screening_id: str
    claim_id: str
    target_claim: str
    reviewed_at_utc: str
    proposal_model_provenance: ModelProvenance
    review_model_provenance: ModelProvenance
    status: EvidenceAppraisalStatus
    proposed_claim_type: EvidenceClaimType
    claim_type_review_action: RelevanceReviewAction
    final_claim_type: EvidenceClaimType | None
    claim_type_evidence_spans: tuple[str, ...]
    claim_type_proposal_rationale: str
    claim_type_review_rationale: str
    claim_type_proposal_classification_confidence: float
    claim_type_review_classification_confidence: float
    records: tuple[EvidenceAppraisalFinalRecord, ...]
    ready_for_full_text_count: int
    manual_triage_count: int
    not_assessable_count: int
    blocked_count: int
    source_artifacts: tuple[EvidenceArtifactReference, ...]
    stage_artifacts: tuple[EvidenceArtifactReference, ...]
    artifact_index_relative_path: str
    run_event_log_relative_path: str
    risk_of_bias_assessed: bool
    grade_certainty_assessed: bool
    body_of_evidence_synthesized: bool
    abstract_reporting_is_quality_proxy: bool
    can_proceed_to_full_text_appraisal: bool
    can_proceed_to_body_of_evidence_synthesis: bool
    can_enter_claim_ledger: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return _json_compatible(asdict(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceAppraisalManifest:
        _require_exact_fields(payload, cls, "EvidenceAppraisalManifest")
        try:
            manifest = cls(
                schema_version=_strict_string(
                    payload["schema_version"], "schema_version"
                ),
                capability_id=_strict_string(
                    payload["capability_id"], "capability_id"
                ),
                capability_version=_strict_string(
                    payload["capability_version"], "capability_version"
                ),
                proposal_prompt_version=_strict_string(
                    payload["proposal_prompt_version"], "proposal_prompt_version"
                ),
                review_prompt_version=_strict_string(
                    payload["review_prompt_version"], "review_prompt_version"
                ),
                appraisal_id=_strict_string(
                    payload["appraisal_id"], "appraisal_id"
                ),
                workflow_id=_strict_string(payload["workflow_id"], "workflow_id"),
                task_id=_strict_string(payload["task_id"], "task_id"),
                source_direction_workflow_id=_strict_string(
                    payload["source_direction_workflow_id"],
                    "source_direction_workflow_id",
                ),
                source_direction_screening_id=_strict_string(
                    payload["source_direction_screening_id"],
                    "source_direction_screening_id",
                ),
                claim_id=_strict_string(payload["claim_id"], "claim_id"),
                target_claim=_strict_string(
                    payload["target_claim"], "target_claim"
                ),
                reviewed_at_utc=_strict_string(
                    payload["reviewed_at_utc"], "reviewed_at_utc"
                ),
                proposal_model_provenance=_model_provenance_from_dict(
                    payload["proposal_model_provenance"]
                ),
                review_model_provenance=_model_provenance_from_dict(
                    payload["review_model_provenance"]
                ),
                status=EvidenceAppraisalStatus(
                    _strict_string(payload["status"], "status")
                ),
                proposed_claim_type=EvidenceClaimType(
                    _strict_string(
                        payload["proposed_claim_type"], "proposed_claim_type"
                    )
                ),
                claim_type_review_action=RelevanceReviewAction(
                    _strict_string(
                        payload["claim_type_review_action"],
                        "claim_type_review_action",
                    )
                ),
                final_claim_type=(
                    EvidenceClaimType(
                        _strict_string(
                            payload["final_claim_type"], "final_claim_type"
                        )
                    )
                    if payload["final_claim_type"] is not None
                    else None
                ),
                claim_type_evidence_spans=_string_tuple(
                    payload["claim_type_evidence_spans"],
                    "claim_type_evidence_spans",
                ),
                claim_type_proposal_rationale=_strict_string(
                    payload["claim_type_proposal_rationale"],
                    "claim_type_proposal_rationale",
                ),
                claim_type_review_rationale=_strict_string(
                    payload["claim_type_review_rationale"],
                    "claim_type_review_rationale",
                ),
                claim_type_proposal_classification_confidence=_strict_confidence(
                    payload["claim_type_proposal_classification_confidence"],
                    "claim_type_proposal_classification_confidence",
                ),
                claim_type_review_classification_confidence=_strict_confidence(
                    payload["claim_type_review_classification_confidence"],
                    "claim_type_review_classification_confidence",
                ),
                records=tuple(
                    _final_record_from_dict(item) for item in payload["records"]
                ),
                ready_for_full_text_count=_strict_nonnegative_int(
                    payload["ready_for_full_text_count"],
                    "ready_for_full_text_count",
                ),
                manual_triage_count=_strict_nonnegative_int(
                    payload["manual_triage_count"], "manual_triage_count"
                ),
                not_assessable_count=_strict_nonnegative_int(
                    payload["not_assessable_count"], "not_assessable_count"
                ),
                blocked_count=_strict_nonnegative_int(
                    payload["blocked_count"], "blocked_count"
                ),
                source_artifacts=tuple(
                    _artifact_from_dict(item) for item in payload["source_artifacts"]
                ),
                stage_artifacts=tuple(
                    _artifact_from_dict(item) for item in payload["stage_artifacts"]
                ),
                artifact_index_relative_path=_strict_string(
                    payload["artifact_index_relative_path"],
                    "artifact_index_relative_path",
                ),
                run_event_log_relative_path=_strict_string(
                    payload["run_event_log_relative_path"],
                    "run_event_log_relative_path",
                ),
                risk_of_bias_assessed=_strict_bool(
                    payload["risk_of_bias_assessed"], "risk_of_bias_assessed"
                ),
                grade_certainty_assessed=_strict_bool(
                    payload["grade_certainty_assessed"],
                    "grade_certainty_assessed",
                ),
                body_of_evidence_synthesized=_strict_bool(
                    payload["body_of_evidence_synthesized"],
                    "body_of_evidence_synthesized",
                ),
                abstract_reporting_is_quality_proxy=_strict_bool(
                    payload["abstract_reporting_is_quality_proxy"],
                    "abstract_reporting_is_quality_proxy",
                ),
                can_proceed_to_full_text_appraisal=_strict_bool(
                    payload["can_proceed_to_full_text_appraisal"],
                    "can_proceed_to_full_text_appraisal",
                ),
                can_proceed_to_body_of_evidence_synthesis=_strict_bool(
                    payload["can_proceed_to_body_of_evidence_synthesis"],
                    "can_proceed_to_body_of_evidence_synthesis",
                ),
                can_enter_claim_ledger=_strict_bool(
                    payload["can_enter_claim_ledger"],
                    "can_enter_claim_ledger",
                ),
                warnings=_string_tuple(payload["warnings"], "warnings"),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid EvidenceAppraisalManifest payload") from error
        _validate_manifest(manifest)
        return manifest


def route_for(
    study_design: EvidenceStudyDesign,
    claim_type: EvidenceClaimType,
) -> AppraisalRouteProfile:
    """Return the first matching route in the reviewed E2a decision tree."""

    if study_design is EvidenceStudyDesign.NOT_ASSESSABLE:
        return AppraisalRouteProfile.NOT_ASSESSABLE
    if study_design is EvidenceStudyDesign.SYSTEMATIC_REVIEW_META_ANALYSIS:
        return AppraisalRouteProfile.SYSTEMATIC_REVIEW_APPRAISAL
    if study_design is EvidenceStudyDesign.RANDOMIZED_TRIAL:
        if claim_type is EvidenceClaimType.INTERVENTION_EFFECT:
            return AppraisalRouteProfile.RANDOMIZED_INTERVENTION_APPRAISAL
        return AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL
    if study_design is EvidenceStudyDesign.NONRANDOMIZED_INTERVENTION:
        if claim_type is EvidenceClaimType.INTERVENTION_EFFECT:
            return AppraisalRouteProfile.NONRANDOMIZED_INTERVENTION_APPRAISAL
        return AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL
    if study_design is EvidenceStudyDesign.DIAGNOSTIC_ACCURACY:
        if claim_type is EvidenceClaimType.DIAGNOSTIC_ACCURACY:
            return AppraisalRouteProfile.DIAGNOSTIC_ACCURACY_APPRAISAL
        return AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL
    if study_design in {
        EvidenceStudyDesign.PREDICTION_MODEL_DEVELOPMENT,
        EvidenceStudyDesign.PREDICTION_MODEL_VALIDATION,
    }:
        if claim_type is EvidenceClaimType.PREDICTION_MODEL:
            return AppraisalRouteProfile.PREDICTION_MODEL_APPRAISAL
        return AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL
    if study_design in {
        EvidenceStudyDesign.PROSPECTIVE_COHORT,
        EvidenceStudyDesign.RETROSPECTIVE_COHORT,
        EvidenceStudyDesign.CASE_CONTROL,
        EvidenceStudyDesign.CROSS_SECTIONAL,
    }:
        if claim_type is EvidenceClaimType.ETIOLOGIC_ASSOCIATION:
            return AppraisalRouteProfile.OBSERVATIONAL_EXPOSURE_APPRAISAL
        if (
            claim_type is EvidenceClaimType.PROGNOSTIC_FACTOR
            and study_design is not EvidenceStudyDesign.CROSS_SECTIONAL
        ):
            return AppraisalRouteProfile.PROGNOSTIC_FACTOR_APPRAISAL
        return AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL
    if study_design in {
        EvidenceStudyDesign.HUMAN_MECHANISTIC,
        EvidenceStudyDesign.PRECLINICAL_ANIMAL,
        EvidenceStudyDesign.IN_VITRO,
    }:
        if claim_type is EvidenceClaimType.MECHANISTIC:
            return AppraisalRouteProfile.MECHANISTIC_APPRAISAL
        return AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL
    return AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL


def readiness_for(route: AppraisalRouteProfile) -> AppraisalReadiness:
    if route is AppraisalRouteProfile.NOT_ASSESSABLE:
        return AppraisalReadiness.NOT_ASSESSABLE
    if route is AppraisalRouteProfile.GENERAL_MANUAL_APPRAISAL:
        return AppraisalReadiness.MANUAL_TRIAGE_REQUIRED
    return AppraisalReadiness.READY_FOR_FULL_TEXT_APPRAISAL


def reporting_signals_from_values(
    *,
    sample_size_reported: bool,
    effect_estimate_reported: bool,
    uncertainty_interval_reported: bool,
    sample_size_spans: tuple[str, ...],
    effect_estimate_spans: tuple[str, ...],
    uncertainty_interval_spans: tuple[str, ...],
) -> AbstractReportingSignals:
    return AbstractReportingSignals(
        sample_size_reported=sample_size_reported,
        effect_estimate_reported=effect_estimate_reported,
        uncertainty_interval_reported=uncertainty_interval_reported,
        sample_size_spans=sample_size_spans,
        effect_estimate_spans=effect_estimate_spans,
        uncertainty_interval_spans=uncertainty_interval_spans,
    )


def _validate_manifest(manifest: EvidenceAppraisalManifest) -> None:
    if (
        manifest.schema_version != "1.0.0"
        or manifest.capability_id
        != "pca.evidence.pubmed_evidence_appraisal_readiness"
        or manifest.capability_version != "0.1.0"
        or manifest.proposal_prompt_version
        != "pubmed_evidence_appraisal_proposal_v1"
        or manifest.review_prompt_version
        != "pubmed_evidence_appraisal_review_v1"
    ):
        raise ValueError("Unsupported EvidenceAppraisalManifest identity")
    if (
        not _APPRAISAL_ID_PATTERN.fullmatch(manifest.appraisal_id)
        or not _WORKFLOW_ID_PATTERN.fullmatch(manifest.workflow_id)
        or not _DIRECTION_WORKFLOW_ID_PATTERN.fullmatch(
            manifest.source_direction_workflow_id
        )
        or not _DIRECTION_SCREENING_ID_PATTERN.fullmatch(
            manifest.source_direction_screening_id
        )
        or not _CLAIM_ID_PATTERN.fullmatch(manifest.claim_id)
        or not manifest.target_claim.strip()
        or len(manifest.target_claim) > 2_000
        or not manifest.records
    ):
        raise ValueError("EvidenceAppraisalManifest identity is invalid")
    if tuple(item.artifact_type for item in manifest.source_artifacts) != (
        "claim_direction_manifest",
        "claim_direction_context",
    ):
        raise ValueError("EvidenceAppraisalManifest sources are invalid")
    if tuple(item.artifact_type for item in manifest.stage_artifacts) != (
        "evidence_appraisal_context",
        "evidence_appraisal_proposal",
        "evidence_appraisal_check",
        "evidence_appraisal_scientific_review",
    ):
        raise ValueError("EvidenceAppraisalManifest stages are invalid")
    pmids = tuple(item.pmid for item in manifest.records)
    if len(pmids) != len(set(pmids)) or any(not item.pmid.isdigit() for item in manifest.records):
        raise ValueError("EvidenceAppraisalManifest PMID set is invalid")
    expected_blocked_count = (
        int(manifest.claim_type_review_action is RelevanceReviewAction.BLOCK)
        + sum(
            item.review_action is RelevanceReviewAction.BLOCK
            for item in manifest.records
        )
    )
    blocked = expected_blocked_count > 0
    expected_status = (
        EvidenceAppraisalStatus.BLOCKED
        if blocked
        else EvidenceAppraisalStatus.APPROVED
    )
    if manifest.status is not expected_status:
        raise ValueError("EvidenceAppraisalManifest status is inconsistent")
    if manifest.blocked_count != expected_blocked_count:
        raise ValueError("EvidenceAppraisalManifest blocked count is inconsistent")
    if manifest.claim_type_review_action is RelevanceReviewAction.BLOCK:
        if manifest.final_claim_type is not None or manifest.claim_type_evidence_spans:
            raise ValueError("Blocked claim type has terminal scientific fields")
    elif manifest.final_claim_type is None or not manifest.claim_type_evidence_spans:
        raise ValueError("Approved claim type lacks terminal fields")
    for item in manifest.records:
        _validate_final_record(item, manifest.final_claim_type)
    counts = {
        readiness: sum(
            item.appraisal_readiness is readiness for item in manifest.records
        )
        for readiness in AppraisalReadiness
    }
    if (
        manifest.ready_for_full_text_count
        != counts[AppraisalReadiness.READY_FOR_FULL_TEXT_APPRAISAL]
        or manifest.manual_triage_count
        != counts[AppraisalReadiness.MANUAL_TRIAGE_REQUIRED]
        or manifest.not_assessable_count
        != counts[AppraisalReadiness.NOT_ASSESSABLE]
    ):
        raise ValueError("EvidenceAppraisalManifest readiness counts are inconsistent")
    if (
        manifest.risk_of_bias_assessed
        or manifest.grade_certainty_assessed
        or manifest.body_of_evidence_synthesized
        or manifest.abstract_reporting_is_quality_proxy
        or manifest.can_proceed_to_body_of_evidence_synthesis
        or manifest.can_enter_claim_ledger
    ):
        raise ValueError("EvidenceAppraisalManifest overstates appraisal completion")
    expected_full_text = (
        manifest.status is EvidenceAppraisalStatus.APPROVED
        and manifest.ready_for_full_text_count > 0
    )
    if manifest.can_proceed_to_full_text_appraisal is not expected_full_text:
        raise ValueError("EvidenceAppraisalManifest full-text gate is inconsistent")


def _validate_final_record(
    record: EvidenceAppraisalFinalRecord,
    claim_type: EvidenceClaimType | None,
) -> None:
    if (
        record.source_direction
        not in {
            ClaimDirection.SUPPORTS,
            ClaimDirection.REFUTES,
            ClaimDirection.MIXED,
        }
        or not 0 <= record.proposal_classification_confidence <= 1
        or not 0 <= record.review_classification_confidence <= 1
    ):
        raise ValueError("EvidenceAppraisal final record is invalid")
    if record.review_action is RelevanceReviewAction.BLOCK:
        terminal_values = (
            record.final_study_design,
            record.sample_size_reported,
            record.effect_estimate_reported,
            record.uncertainty_interval_reported,
            record.appraisal_route_profile,
            record.appraisal_readiness,
        )
        spans = (
            record.design_evidence_spans
            + record.sample_size_spans
            + record.effect_estimate_spans
            + record.uncertainty_interval_spans
        )
        if any(value is not None for value in terminal_values) or spans:
            raise ValueError("Blocked appraisal record has terminal fields")
        return
    if (
        record.final_study_design is None
        or record.sample_size_reported is None
        or record.effect_estimate_reported is None
        or record.uncertainty_interval_reported is None
    ):
        raise ValueError("Non-blocked appraisal record lacks scientific fields")
    if (
        record.final_study_design is EvidenceStudyDesign.NOT_ASSESSABLE
        and record.design_evidence_spans
    ) or (
        record.final_study_design is not EvidenceStudyDesign.NOT_ASSESSABLE
        and not record.design_evidence_spans
    ):
        raise ValueError("Study-design evidence spans are inconsistent")
    _validate_reporting_span_presence(
        record.sample_size_reported,
        record.sample_size_spans,
        "sample size",
    )
    _validate_reporting_span_presence(
        record.effect_estimate_reported,
        record.effect_estimate_spans,
        "effect estimate",
    )
    _validate_reporting_span_presence(
        record.uncertainty_interval_reported,
        record.uncertainty_interval_spans,
        "uncertainty interval",
    )
    if claim_type is None:
        if (
            record.appraisal_route_profile is not None
            or record.appraisal_readiness is not None
        ):
            raise ValueError("Blocked claim type cannot produce a route")
        return
    if (
        record.appraisal_route_profile
        is not route_for(record.final_study_design, claim_type)
        or record.appraisal_readiness
        is not readiness_for(record.appraisal_route_profile)
    ):
        raise ValueError("Appraisal route or readiness is inconsistent")


def _context_record_from_dict(payload: Any) -> EvidenceAppraisalContextRecord:
    expected = {
        "pmid",
        "title",
        "publication_types",
        "abstract_text",
        "abstract_text_sha256",
        "instruction_like_text_detected",
        "source_direction",
    }
    _require_mapping_fields(payload, expected, "EvidenceAppraisalContextRecord")
    return EvidenceAppraisalContextRecord(
        pmid=_strict_string(payload["pmid"], "pmid"),
        title=_strict_string(payload["title"], "title"),
        publication_types=_string_tuple(
            payload["publication_types"], "publication_types"
        ),
        abstract_text=_strict_string(payload["abstract_text"], "abstract_text"),
        abstract_text_sha256=_strict_string(
            payload["abstract_text_sha256"], "abstract_text_sha256"
        ),
        instruction_like_text_detected=_strict_bool(
            payload["instruction_like_text_detected"],
            "instruction_like_text_detected",
        ),
        source_direction=ClaimDirection(
            _strict_string(payload["source_direction"], "source_direction")
        ),
    )


def _proposal_record_from_dict(payload: Any) -> EvidenceAppraisalProposalRecord:
    expected = {
        "pmid",
        "study_design",
        "design_evidence_spans",
        "reporting_signals",
        "rationale",
        "limitations",
        "classification_confidence",
    }
    _require_mapping_fields(payload, expected, "EvidenceAppraisalProposalRecord")
    return EvidenceAppraisalProposalRecord(
        pmid=_strict_string(payload["pmid"], "pmid"),
        study_design=EvidenceStudyDesign(
            _strict_string(payload["study_design"], "study_design")
        ),
        design_evidence_spans=_string_tuple(
            payload["design_evidence_spans"], "design_evidence_spans"
        ),
        reporting_signals=_reporting_signals_from_dict(
            payload["reporting_signals"]
        ),
        rationale=_strict_string(payload["rationale"], "rationale"),
        limitations=_string_tuple(payload["limitations"], "limitations"),
        classification_confidence=_strict_confidence(
            payload["classification_confidence"], "classification_confidence"
        ),
    )


def _review_record_from_dict(payload: Any) -> EvidenceAppraisalReviewRecord:
    expected = {
        "pmid",
        "action",
        "final_study_design",
        "design_evidence_spans",
        "sample_size_reported",
        "effect_estimate_reported",
        "uncertainty_interval_reported",
        "sample_size_spans",
        "effect_estimate_spans",
        "uncertainty_interval_spans",
        "rationale",
        "classification_confidence",
    }
    _require_mapping_fields(payload, expected, "EvidenceAppraisalReviewRecord")
    return EvidenceAppraisalReviewRecord(
        pmid=_strict_string(payload["pmid"], "pmid"),
        action=RelevanceReviewAction(
            _strict_string(payload["action"], "action")
        ),
        final_study_design=(
            EvidenceStudyDesign(
                _strict_string(
                    payload["final_study_design"], "final_study_design"
                )
            )
            if payload["final_study_design"] is not None
            else None
        ),
        design_evidence_spans=_string_tuple(
            payload["design_evidence_spans"], "design_evidence_spans"
        ),
        sample_size_reported=_optional_strict_bool(
            payload["sample_size_reported"], "sample_size_reported"
        ),
        effect_estimate_reported=_optional_strict_bool(
            payload["effect_estimate_reported"], "effect_estimate_reported"
        ),
        uncertainty_interval_reported=_optional_strict_bool(
            payload["uncertainty_interval_reported"],
            "uncertainty_interval_reported",
        ),
        sample_size_spans=_string_tuple(
            payload["sample_size_spans"], "sample_size_spans"
        ),
        effect_estimate_spans=_string_tuple(
            payload["effect_estimate_spans"], "effect_estimate_spans"
        ),
        uncertainty_interval_spans=_string_tuple(
            payload["uncertainty_interval_spans"],
            "uncertainty_interval_spans",
        ),
        rationale=_strict_string(payload["rationale"], "rationale"),
        classification_confidence=_strict_confidence(
            payload["classification_confidence"], "classification_confidence"
        ),
    )


def _final_record_from_dict(payload: Any) -> EvidenceAppraisalFinalRecord:
    expected = {
        "pmid",
        "source_direction",
        "proposed_study_design",
        "review_action",
        "final_study_design",
        "design_evidence_spans",
        "sample_size_reported",
        "effect_estimate_reported",
        "uncertainty_interval_reported",
        "sample_size_spans",
        "effect_estimate_spans",
        "uncertainty_interval_spans",
        "appraisal_route_profile",
        "appraisal_readiness",
        "proposal_rationale",
        "review_rationale",
        "proposal_classification_confidence",
        "review_classification_confidence",
    }
    _require_mapping_fields(payload, expected, "EvidenceAppraisalFinalRecord")
    return EvidenceAppraisalFinalRecord(
        pmid=_strict_string(payload["pmid"], "pmid"),
        source_direction=ClaimDirection(
            _strict_string(payload["source_direction"], "source_direction")
        ),
        proposed_study_design=EvidenceStudyDesign(
            _strict_string(
                payload["proposed_study_design"], "proposed_study_design"
            )
        ),
        review_action=RelevanceReviewAction(
            _strict_string(payload["review_action"], "review_action")
        ),
        final_study_design=(
            EvidenceStudyDesign(
                _strict_string(
                    payload["final_study_design"], "final_study_design"
                )
            )
            if payload["final_study_design"] is not None
            else None
        ),
        design_evidence_spans=_string_tuple(
            payload["design_evidence_spans"], "design_evidence_spans"
        ),
        sample_size_reported=_optional_strict_bool(
            payload["sample_size_reported"], "sample_size_reported"
        ),
        effect_estimate_reported=_optional_strict_bool(
            payload["effect_estimate_reported"], "effect_estimate_reported"
        ),
        uncertainty_interval_reported=_optional_strict_bool(
            payload["uncertainty_interval_reported"],
            "uncertainty_interval_reported",
        ),
        sample_size_spans=_string_tuple(
            payload["sample_size_spans"], "sample_size_spans"
        ),
        effect_estimate_spans=_string_tuple(
            payload["effect_estimate_spans"], "effect_estimate_spans"
        ),
        uncertainty_interval_spans=_string_tuple(
            payload["uncertainty_interval_spans"],
            "uncertainty_interval_spans",
        ),
        appraisal_route_profile=(
            AppraisalRouteProfile(
                _strict_string(
                    payload["appraisal_route_profile"],
                    "appraisal_route_profile",
                )
            )
            if payload["appraisal_route_profile"] is not None
            else None
        ),
        appraisal_readiness=(
            AppraisalReadiness(
                _strict_string(
                    payload["appraisal_readiness"], "appraisal_readiness"
                )
            )
            if payload["appraisal_readiness"] is not None
            else None
        ),
        proposal_rationale=_strict_string(
            payload["proposal_rationale"], "proposal_rationale"
        ),
        review_rationale=_strict_string(
            payload["review_rationale"], "review_rationale"
        ),
        proposal_classification_confidence=_strict_confidence(
            payload["proposal_classification_confidence"],
            "proposal_classification_confidence",
        ),
        review_classification_confidence=_strict_confidence(
            payload["review_classification_confidence"],
            "review_classification_confidence",
        ),
    )


def _reporting_signals_from_dict(payload: Any) -> AbstractReportingSignals:
    expected = {
        "sample_size_reported",
        "effect_estimate_reported",
        "uncertainty_interval_reported",
        "sample_size_spans",
        "effect_estimate_spans",
        "uncertainty_interval_spans",
    }
    _require_mapping_fields(payload, expected, "AbstractReportingSignals")
    return AbstractReportingSignals(
        sample_size_reported=_strict_bool(
            payload["sample_size_reported"], "sample_size_reported"
        ),
        effect_estimate_reported=_strict_bool(
            payload["effect_estimate_reported"], "effect_estimate_reported"
        ),
        uncertainty_interval_reported=_strict_bool(
            payload["uncertainty_interval_reported"],
            "uncertainty_interval_reported",
        ),
        sample_size_spans=_string_tuple(
            payload["sample_size_spans"], "sample_size_spans"
        ),
        effect_estimate_spans=_string_tuple(
            payload["effect_estimate_spans"], "effect_estimate_spans"
        ),
        uncertainty_interval_spans=_string_tuple(
            payload["uncertainty_interval_spans"],
            "uncertainty_interval_spans",
        ),
    )


def _artifact_from_dict(payload: Any) -> EvidenceArtifactReference:
    expected = {
        "artifact_type",
        "relative_path",
        "sha256",
        "byte_size",
        "media_type",
    }
    _require_mapping_fields(payload, expected, "EvidenceArtifactReference")
    return EvidenceArtifactReference(
        artifact_type=_strict_string(payload["artifact_type"], "artifact_type"),
        relative_path=_strict_string(payload["relative_path"], "relative_path"),
        sha256=_strict_string(payload["sha256"], "sha256"),
        byte_size=_strict_positive_int(payload["byte_size"], "byte_size"),
        media_type=_strict_string(payload["media_type"], "media_type"),
    )


def _model_provenance_from_dict(payload: Any) -> ModelProvenance:
    expected = {"provider", "model", "mode", "reasoning_effort"}
    _require_mapping_fields(payload, expected, "ModelProvenance")
    return ModelProvenance(
        provider=_strict_string(payload["provider"], "provider"),
        model=_strict_string(payload["model"], "model"),
        mode=ModelAccessMode(_strict_string(payload["mode"], "mode")),
        reasoning_effort=_strict_string(
            payload["reasoning_effort"], "reasoning_effort"
        ),
    )


def _validate_reporting_span_presence(
    reported: bool,
    spans: tuple[str, ...],
    label: str,
) -> None:
    if reported != bool(spans):
        raise ValueError(f"{label} reporting flag and spans differ")


def _require_exact_fields(
    payload: dict[str, Any],
    cls: type[Any],
    label: str,
) -> None:
    if not isinstance(payload, dict) or set(payload) != set(cls.__dataclass_fields__):
        raise ValueError(f"{label} fields do not match schema")


def _require_mapping_fields(
    payload: Any,
    expected: set[str],
    label: str,
) -> None:
    if not isinstance(payload, dict) or set(payload) != expected:
        raise ValueError(f"{label} fields do not match schema")


def _strict_string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    return value


def _string_tuple(value: Any, field: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in value
    ):
        raise ValueError(f"{field} must be a string list")
    return tuple(value)


def _strict_bool(value: Any, field: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a boolean")
    return value


def _optional_strict_bool(value: Any, field: str) -> bool | None:
    if value is None:
        return None
    return _strict_bool(value, field)


def _strict_confidence(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be numeric")
    result = float(value)
    if not 0 <= result <= 1:
        raise ValueError(f"{field} must be between 0 and 1")
    return result


def _strict_nonnegative_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _strict_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _json_compatible(value: Any) -> Any:
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value
