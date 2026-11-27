from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.coordinator.model_handoff import (
    derive_model_independence_assurance,
)
from pca_research_agent.evidence.relevance_blind_assessment import (
    RelevanceBlindAssessmentError,
    RelevanceBlindScientificAssessment,
    map_blind_assessment_to_scientific_review,
    validate_blind_assessment,
)
from pca_research_agent.evidence.relevance_models import (
    AbstractAvailability,
    AbstractSection,
    ModelAccessMode,
    ModelProvenance,
    RelevanceAbstractRecord,
    RelevanceAbstractSnapshot,
    RelevanceDecision,
    RelevanceProposal,
    RelevanceProposalRecord,
    RelevanceReviewAction,
)


def _record(pmid: str, text: str) -> RelevanceAbstractRecord:
    return RelevanceAbstractRecord(
        pmid=pmid,
        title=f"Title {pmid}",
        publication_types=("Journal Article",),
        availability=(
            AbstractAvailability.PRESENT
            if text
            else AbstractAvailability.MISSING
        ),
        sections=(AbstractSection(None, None, text),) if text else (),
        abstract_text=text,
        abstract_text_sha256=hashlib.sha256(text.encode()).hexdigest(),
        instruction_like_text_detected=False,
    )


def _snapshot() -> RelevanceAbstractSnapshot:
    records = tuple(
        _record(str(1000 + index), f"Evidence sentence {index} about NEPC.")
        for index in range(5)
    ) + (_record("1005", ""),)
    return RelevanceAbstractSnapshot(
        schema_version="2.0.0",
        workflow_id="relevance_0123456789abcdef",
        task_id="blind-mapper",
        evidence_manifest_id="evidence_manifest_0123456789abcdef",
        citation_verification_id="citation_verification_0123456789abcdef",
        research_question_graph_id="rqg_0123456789abcdef",
        research_question_node_id="rq_0123456789abcdef",
        research_question="What characterizes NEPC?",
        source_verified_at_utc="2026-08-13T00:00:00+00:00",
        source_response_sha256="1" * 64,
        trust_boundary="UNTRUSTED_EXTERNAL_DATA",
        records=records,
        query_semantic_validation_artifact={"artifact_type": "query_semantic"},
    )


def _proposal(snapshot: RelevanceAbstractSnapshot) -> RelevanceProposal:
    decisions = (
        RelevanceDecision.RELEVANT,
        RelevanceDecision.NOT_RELEVANT,
        RelevanceDecision.NOT_RELEVANT,
        RelevanceDecision.RELEVANT,
        RelevanceDecision.NOT_RELEVANT,
        RelevanceDecision.INSUFFICIENT_ABSTRACT,
    )
    return RelevanceProposal(
        schema_version="1.0.0",
        workflow_id=snapshot.workflow_id,
        model_provenance=ModelProvenance(
            provider="OpenAI",
            model="GPT-5.6",
            mode=ModelAccessMode.CODEX_HOST,
            reasoning_effort="xhigh",
        ),
        records=tuple(
            RelevanceProposalRecord(
                pmid=abstract.pmid,
                decision=decision,
                rationale="Proposal rationale.",
                evidence_spans=(abstract.abstract_text,)
                if decision is RelevanceDecision.RELEVANT
                else (),
                limitations=("Abstract only.",),
                confidence=0.7,
            )
            for abstract, decision in zip(
                snapshot.records,
                decisions,
                strict=True,
            )
        ),
    )


def _assessment_payload(snapshot: RelevanceAbstractSnapshot) -> dict[str, object]:
    return {
        "schema_version": "1.0.0",
        "workflow_id": snapshot.workflow_id,
        "independent_review": True,
        "model_provenance": {
            "provider": "Anthropic",
            "model": "Claude Opus 5",
            "mode": "CLAUDE_CODE_HOST",
            "reasoning_effort": "high",
        },
        "records": [
            {
                "pmid": "1000",
                "status": "UNRESOLVED_BLOCK",
                "decision": None,
                "rationale": "Cannot resolve this record safely.",
                "evidence_spans": [],
                "confidence": 0.4,
            },
            {
                "pmid": "1001",
                "status": "DECIDED",
                "decision": "NOT_RELEVANT",
                "rationale": "Independent agreement.",
                "evidence_spans": [],
                "confidence": 0.8,
            },
            {
                "pmid": "1002",
                "status": "DECIDED",
                "decision": "RELEVANT",
                "rationale": "Independent override to relevant.",
                "evidence_spans": [snapshot.records[2].abstract_text],
                "confidence": 0.9,
            },
            {
                "pmid": "1003",
                "status": "DECIDED",
                "decision": "NOT_RELEVANT",
                "rationale": "Independent override to not relevant.",
                "evidence_spans": [],
                "confidence": 0.85,
            },
            {
                "pmid": "1004",
                "status": "DECIDED",
                "decision": "INSUFFICIENT_ABSTRACT",
                "rationale": "The abstract is insufficient.",
                "evidence_spans": [],
                "confidence": 0.65,
            },
            {
                "pmid": "1005",
                "status": "DECIDED",
                "decision": "INSUFFICIENT_ABSTRACT",
                "rationale": "No abstract is available.",
                "evidence_spans": [],
                "confidence": 1.0,
            },
        ],
    }


def test_blind_assessment_schema_and_exhaustive_mapping() -> None:
    snapshot = _snapshot()
    payload = _assessment_payload(snapshot)
    schema = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "schemas"
            / "relevance_blind_scientific_assessment.schema.json"
        ).read_text()
    )
    Draft202012Validator(schema).validate(payload)
    assessment = RelevanceBlindScientificAssessment.from_dict(payload)

    validate_blind_assessment(snapshot=snapshot, assessment=assessment)
    review = map_blind_assessment_to_scientific_review(
        proposal=_proposal(snapshot),
        assessment=assessment,
    )

    assert [item.action for item in review.records] == [
        RelevanceReviewAction.BLOCK,
        RelevanceReviewAction.AGREE,
        RelevanceReviewAction.OVERRIDE,
        RelevanceReviewAction.OVERRIDE,
        RelevanceReviewAction.OVERRIDE,
        RelevanceReviewAction.AGREE,
    ]
    assert review.records[0].final_decision is None
    assert review.records[1].final_decision is RelevanceDecision.NOT_RELEVANT
    assert review.records[2].final_decision is RelevanceDecision.RELEVANT
    assert review.records[2].evidence_spans == (
        snapshot.records[2].abstract_text,
    )
    assert review.records[3].final_decision is RelevanceDecision.NOT_RELEVANT
    assert review.records[4].final_decision is (
        RelevanceDecision.INSUFFICIENT_ABSTRACT
    )
    assert review.records[5].action is RelevanceReviewAction.AGREE


def test_missing_abstract_rejects_substantive_blind_decision() -> None:
    snapshot = _snapshot()
    payload = _assessment_payload(snapshot)
    payload["records"][-1]["decision"] = "NOT_RELEVANT"  # type: ignore[index]
    assessment = RelevanceBlindScientificAssessment.from_dict(payload)

    with pytest.raises(
        RelevanceBlindAssessmentError,
        match="Missing abstract requires",
    ):
        validate_blind_assessment(snapshot=snapshot, assessment=assessment)


def test_independence_is_derived_from_host_sessions() -> None:
    proposal = {
        "model_provider_label": "OpenAI",
        "model_name_label": "GPT-5.6",
        "host_client_label": "Codex",
        "host_session_label_sha256": "1" * 64,
    }

    assert derive_model_independence_assurance(
        predecessor=proposal,
        reviewer={**proposal, "host_session_label_sha256": "1" * 64},
    ) == "SAME_SESSION_NOT_INDEPENDENT"
    assert derive_model_independence_assurance(
        predecessor=proposal,
        reviewer={**proposal, "host_session_label_sha256": "2" * 64},
    ) == "DISTINCT_SESSION_SELF_ASSERTED"
    assert derive_model_independence_assurance(
        predecessor=proposal,
        reviewer={
            **proposal,
            "host_client_label": "Claude Code",
            "host_session_label_sha256": "2" * 64,
        },
    ) == "DISTINCT_SESSION_SELF_ASSERTED"
    assert derive_model_independence_assurance(
        predecessor=proposal,
        reviewer={
            "model_provider_label": "Anthropic",
            "model_name_label": "Claude Opus 5",
            "host_client_label": "Claude Code",
            "host_session_label_sha256": "3" * 64,
        },
    ) == "DISTINCT_MODEL_FAMILY_SELF_ASSERTED"
