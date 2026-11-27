"""Versioned deterministic mapping from blind relevance assessment to review action."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum

from pca_research_agent.evidence.relevance_models import (
    RelevanceDecision,
    RelevanceReviewAction,
)

REVIEW_MAPPER_NAME = "blind_assessment_to_review_action"
REVIEW_MAPPER_VERSION = "1.0.0"


class BlindAssessmentStatus(StrEnum):
    DECIDED = "DECIDED"
    UNRESOLVED_BLOCK = "UNRESOLVED_BLOCK"


@dataclass(frozen=True, slots=True)
class BlindReviewMapping:
    action: RelevanceReviewAction
    final_decision: RelevanceDecision | None
    reuse_proposal_spans: bool
    require_blind_spans: bool


REVIEW_MAPPER_TRUTH_TABLE = (
    {
        "blind_status": BlindAssessmentStatus.UNRESOLVED_BLOCK.value,
        "comparison": "ANY_PROPOSAL",
        "action": RelevanceReviewAction.BLOCK.value,
        "final_decision": None,
        "span_policy": "EMPTY",
    },
    {
        "blind_status": BlindAssessmentStatus.DECIDED.value,
        "comparison": "BLIND_EQUALS_PROPOSAL",
        "action": RelevanceReviewAction.AGREE.value,
        "final_decision": "PROPOSAL_DECISION",
        "span_policy": "REUSE_PROPOSAL",
    },
    {
        "blind_status": BlindAssessmentStatus.DECIDED.value,
        "comparison": "BLIND_DIFFERS_AND_RELEVANT",
        "action": RelevanceReviewAction.OVERRIDE.value,
        "final_decision": RelevanceDecision.RELEVANT.value,
        "span_policy": "REQUIRE_BLIND_VERBATIM",
    },
    {
        "blind_status": BlindAssessmentStatus.DECIDED.value,
        "comparison": "BLIND_DIFFERS_AND_NOT_RELEVANT",
        "action": RelevanceReviewAction.OVERRIDE.value,
        "final_decision": RelevanceDecision.NOT_RELEVANT.value,
        "span_policy": "EMPTY",
    },
    {
        "blind_status": BlindAssessmentStatus.DECIDED.value,
        "comparison": "BLIND_DIFFERS_AND_INSUFFICIENT_ABSTRACT",
        "action": RelevanceReviewAction.OVERRIDE.value,
        "final_decision": RelevanceDecision.INSUFFICIENT_ABSTRACT.value,
        "span_policy": "EMPTY",
    },
)


def review_mapper_truth_table_sha256() -> str:
    payload = {
        "mapper_name": REVIEW_MAPPER_NAME,
        "mapper_version": REVIEW_MAPPER_VERSION,
        "truth_table": REVIEW_MAPPER_TRUTH_TABLE,
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def map_blind_assessment(
    *,
    proposal_decision: RelevanceDecision,
    blind_status: BlindAssessmentStatus,
    blind_decision: RelevanceDecision | None,
) -> BlindReviewMapping:
    """Apply the closed v1 truth table after blind payload validation."""

    if blind_status is BlindAssessmentStatus.UNRESOLVED_BLOCK:
        if blind_decision is not None:
            raise ValueError("UNRESOLVED_BLOCK cannot include a blind decision")
        return BlindReviewMapping(
            action=RelevanceReviewAction.BLOCK,
            final_decision=None,
            reuse_proposal_spans=False,
            require_blind_spans=False,
        )
    if blind_status is not BlindAssessmentStatus.DECIDED:
        raise ValueError("Unsupported blind assessment status")
    if blind_decision is None:
        raise ValueError("DECIDED requires one blind decision")
    if blind_decision is proposal_decision:
        return BlindReviewMapping(
            action=RelevanceReviewAction.AGREE,
            final_decision=proposal_decision,
            reuse_proposal_spans=True,
            require_blind_spans=False,
        )
    return BlindReviewMapping(
        action=RelevanceReviewAction.OVERRIDE,
        final_decision=blind_decision,
        reuse_proposal_spans=False,
        require_blind_spans=(blind_decision is RelevanceDecision.RELEVANT),
    )
