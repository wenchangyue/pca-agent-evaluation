"""Closed blind-assessment contract and deterministic review mapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from pca_research_agent.coordinator.model_handoff import (
    derive_model_independence_assurance,
    model_executor_identity,
)
from pca_research_agent.evidence.relevance_access import (
    RelevanceModelAccessDecisionBundle,
)
from pca_research_agent.evidence.relevance_models import (
    AbstractAvailability,
    ModelAccessMode,
    ModelProvenance,
    RelevanceAbstractSnapshot,
    RelevanceDecision,
    RelevanceProposal,
    RelevanceReviewAction,
    RelevanceScientificReview,
    RelevanceScientificReviewRecord,
)
from pca_research_agent.evidence.relevance_proposal_bundle import (
    RelevanceProposalBundleError,
    RelevanceProposalBundleStored,
    normalize_relevance_host_assertion,
)
from pca_research_agent.evidence.relevance_review_mapper import (
    BlindAssessmentStatus,
    map_blind_assessment,
)

_INDEPENDENCE_RANK = {
    "SAME_SESSION_NOT_INDEPENDENT": 1,
    "SEPARATE_CALL_SELF_ASSERTED": 2,
    "DISTINCT_SESSION_SELF_ASSERTED": 3,
    "DISTINCT_MODEL_FAMILY_SELF_ASSERTED": 4,
}


class RelevanceBlindAssessmentError(ValueError):
    """Raised when a blind review cannot be validated or mapped safely."""


@dataclass(frozen=True, slots=True)
class RelevanceBlindAssessmentRecord:
    pmid: str
    status: BlindAssessmentStatus
    decision: RelevanceDecision | None
    rationale: str
    evidence_spans: tuple[str, ...]
    confidence: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        payload["decision"] = self.decision.value if self.decision is not None else None
        payload["evidence_spans"] = list(self.evidence_spans)
        return payload


@dataclass(frozen=True, slots=True)
class RelevanceBlindScientificAssessment:
    schema_version: str
    workflow_id: str
    independent_review: bool
    model_provenance: ModelProvenance
    records: tuple[RelevanceBlindAssessmentRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "workflow_id": self.workflow_id,
            "independent_review": self.independent_review,
            "model_provenance": {
                "provider": self.model_provenance.provider,
                "model": self.model_provenance.model,
                "mode": self.model_provenance.mode.value,
                "reasoning_effort": self.model_provenance.reasoning_effort,
            },
            "records": [item.to_dict() for item in self.records],
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
    ) -> RelevanceBlindScientificAssessment:
        if set(payload) != {
            "schema_version",
            "workflow_id",
            "independent_review",
            "model_provenance",
            "records",
        }:
            raise RelevanceBlindAssessmentError(
                "Blind assessment fields do not match the contract"
            )
        try:
            provenance = dict(payload["model_provenance"])
            if set(provenance) != {
                "provider",
                "model",
                "mode",
                "reasoning_effort",
            }:
                raise ValueError("model provenance fields differ")
            independent = payload["independent_review"]
            if not isinstance(independent, bool):
                raise TypeError("independent_review is not boolean")
            records = tuple(
                _record_from_dict(item) for item in payload["records"]
            )
            assessment = cls(
                schema_version=str(payload["schema_version"]),
                workflow_id=str(payload["workflow_id"]),
                independent_review=independent,
                model_provenance=ModelProvenance(
                    provider=str(provenance["provider"]),
                    model=str(provenance["model"]),
                    mode=ModelAccessMode(str(provenance["mode"])),
                    reasoning_effort=str(provenance["reasoning_effort"]),
                ),
                records=records,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RelevanceBlindAssessmentError(
                "Blind assessment payload is malformed"
            ) from error
        if assessment.schema_version not in {"1.0.0", "1.1.0"}:
            raise RelevanceBlindAssessmentError(
                "Blind assessment schema version is unsupported"
            )
        if (assessment.schema_version == "1.1.0"
                and assessment.model_provenance.mode is not ModelAccessMode.PROVIDER_API):
            raise RelevanceBlindAssessmentError("Blind assessment v1.1 requires provider API provenance")
        return assessment


def validate_blind_assessment(
    *,
    snapshot: RelevanceAbstractSnapshot,
    assessment: RelevanceBlindScientificAssessment,
) -> None:
    """Validate exact PMIDs, missing-abstract policy and verbatim spans."""

    if (
        assessment.workflow_id != snapshot.workflow_id
        or not assessment.independent_review
        or len(assessment.records) != len(snapshot.records)
    ):
        raise RelevanceBlindAssessmentError(
            "Blind assessment differs from its frozen snapshot"
        )
    observed = tuple(item.pmid for item in assessment.records)
    expected = tuple(item.pmid for item in snapshot.records)
    if len(observed) != len(set(observed)) or set(observed) != set(expected):
        raise RelevanceBlindAssessmentError(
            "Blind assessment PMID set differs from its snapshot"
        )
    abstracts = {item.pmid: item for item in snapshot.records}
    for record in assessment.records:
        abstract = abstracts[record.pmid]
        _rationale_confidence(record.rationale, record.confidence)
        _evidence_spans(record.evidence_spans, abstract.abstract_text)
        if record.status is BlindAssessmentStatus.UNRESOLVED_BLOCK:
            if record.decision is not None or record.evidence_spans:
                raise RelevanceBlindAssessmentError(
                    "UNRESOLVED_BLOCK cannot include a decision or spans"
                )
            continue
        if record.decision is None:
            raise RelevanceBlindAssessmentError(
                "DECIDED blind assessment requires one decision"
            )
        if (
            abstract.availability is AbstractAvailability.MISSING
            and record.decision is not RelevanceDecision.INSUFFICIENT_ABSTRACT
        ):
            raise RelevanceBlindAssessmentError(
                "Missing abstract requires INSUFFICIENT_ABSTRACT or block"
            )
        if record.decision is RelevanceDecision.RELEVANT:
            if not record.evidence_spans:
                raise RelevanceBlindAssessmentError(
                    "Blind RELEVANT decision requires a verbatim span"
                )
        elif record.evidence_spans:
            raise RelevanceBlindAssessmentError(
                "Non-relevant blind decisions cannot include evidence spans"
            )


def verify_blind_review_host_authority(
    *,
    assessment: RelevanceBlindScientificAssessment,
    host_assertion: dict[str, Any],
    request: dict[str, Any],
    decision_bundle: RelevanceModelAccessDecisionBundle,
    proposal_bundle: RelevanceProposalBundleStored,
) -> tuple[dict[str, Any], str]:
    """Verify stage allowlist, provenance and Proposal-to-review independence."""

    try:
        assertion = normalize_relevance_host_assertion(
            host_assertion,
            expected_stage_name="RelevanceScientificReview",
        )
    except RelevanceProposalBundleError as error:
        raise RelevanceBlindAssessmentError(str(error)) from error
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    allowed = {
        item.executor_identity_sha256
        for item in decision_bundle.decision.model_plan[
            "RelevanceScientificReview"
        ]
    }
    if (
        executor != request.get("model_executor_identity_sha256")
        or executor not in allowed
    ):
        raise RelevanceBlindAssessmentError(
            "Blind review executor is not the approved prepared executor"
        )
    provenance = assessment.model_provenance
    expected_mode = {
        "Codex": ModelAccessMode.CODEX_HOST,
        "Claude Code": ModelAccessMode.CLAUDE_CODE_HOST,
    }.get(assertion["host_client_label"], ModelAccessMode.OTHER_HOST)
    if (
        provenance.provider != assertion["model_provider_label"]
        or provenance.model != assertion["model_name_label"]
        or provenance.mode is not expected_mode
    ):
        raise RelevanceBlindAssessmentError(
            "Blind review model provenance differs from its Host assertion"
        )
    proposal_host = proposal_bundle.bundle.proposal_host_assertion
    assurance = derive_model_independence_assurance(
        predecessor=proposal_host,
        reviewer=assertion,
    )
    minimum = decision_bundle.decision.independent_review_minimum
    if (
        assurance not in _INDEPENDENCE_RANK
        or minimum not in _INDEPENDENCE_RANK
        or _INDEPENDENCE_RANK[assurance] < _INDEPENDENCE_RANK[minimum]
    ):
        raise RelevanceBlindAssessmentError(
            "Blind review does not meet the approved independence minimum"
        )
    return assertion, assurance


def map_blind_assessment_to_scientific_review(
    *,
    proposal: RelevanceProposal,
    assessment: RelevanceBlindScientificAssessment,
) -> RelevanceScientificReview:
    """Apply the frozen exhaustive truth table to each PMID."""

    proposals = {item.pmid: item for item in proposal.records}
    if set(proposals) != {item.pmid for item in assessment.records}:
        raise RelevanceBlindAssessmentError(
            "Blind assessment and Proposal PMID sets differ"
        )
    mapped: list[RelevanceScientificReviewRecord] = []
    for blind in assessment.records:
        proposal_record = proposals[blind.pmid]
        mapping = map_blind_assessment(
            proposal_decision=proposal_record.decision,
            blind_status=blind.status,
            blind_decision=blind.decision,
        )
        spans = (
            blind.evidence_spans
            if mapping.action is RelevanceReviewAction.OVERRIDE
            and mapping.require_blind_spans
            else ()
        )
        mapped.append(
            RelevanceScientificReviewRecord(
                pmid=blind.pmid,
                action=mapping.action,
                final_decision=mapping.final_decision,
                rationale=blind.rationale,
                evidence_spans=spans,
                confidence=blind.confidence,
            )
        )
    return RelevanceScientificReview(
        schema_version="1.0.0",
        workflow_id=assessment.workflow_id,
        independent_review=True,
        model_provenance=assessment.model_provenance,
        records=tuple(mapped),
    )


def _record_from_dict(payload: Any) -> RelevanceBlindAssessmentRecord:
    if not isinstance(payload, dict) or set(payload) != {
        "pmid",
        "status",
        "decision",
        "rationale",
        "evidence_spans",
        "confidence",
    }:
        raise ValueError("Blind assessment record fields differ")
    decision = payload["decision"]
    return RelevanceBlindAssessmentRecord(
        pmid=str(payload["pmid"]),
        status=BlindAssessmentStatus(str(payload["status"])),
        decision=(
            RelevanceDecision(str(decision)) if decision is not None else None
        ),
        rationale=str(payload["rationale"]),
        evidence_spans=tuple(str(item) for item in payload["evidence_spans"]),
        confidence=float(payload["confidence"]),
    )


def _rationale_confidence(rationale: str, confidence: float) -> None:
    if not rationale.strip() or len(rationale) > 2000:
        raise RelevanceBlindAssessmentError(
            "Blind assessment rationale must contain 1-2,000 characters"
        )
    if not 0 <= confidence <= 1:
        raise RelevanceBlindAssessmentError(
            "Blind assessment confidence must be between 0 and 1"
        )


def _evidence_spans(spans: tuple[str, ...], abstract_text: str) -> None:
    if len(spans) > 3 or len(spans) != len(set(spans)):
        raise RelevanceBlindAssessmentError(
            "Blind evidence spans must be unique and contain at most three items"
        )
    if any(not span or len(span) > 300 or span not in abstract_text for span in spans):
        raise RelevanceBlindAssessmentError(
            "Blind evidence spans must be verbatim abstract substrings"
        )
