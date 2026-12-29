from __future__ import annotations

from dataclasses import replace

import pytest

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.relevance_models import (
    RelevanceDecision,
    RelevanceReviewAction,
)
from pca_research_agent.evidence.relevance_review_mapper import (
    REVIEW_MAPPER_NAME,
    REVIEW_MAPPER_TRUTH_TABLE,
    REVIEW_MAPPER_VERSION,
    BlindAssessmentStatus,
    map_blind_assessment,
    review_mapper_truth_table_sha256,
)
from pca_research_agent.evidence.relevance_runtime_registry import (
    RelevanceRuntimeRegistry,
    RelevanceRuntimeRegistryError,
)
from pca_research_agent.evidence.runtime_registry import (
    EvidenceOperationKind,
    EvidenceRuntimeRegistration,
)


def test_relevance_registry_is_separate_offline_and_versioned() -> None:
    registry = RelevanceRuntimeRegistry()
    item = registry.registration

    assert len(registry.registry_sha256) == 64
    assert item.capability_id == "pca.evidence.pubmed_relevance_screening"
    assert item.capability_version == "0.1.0"
    assert item.maturity == "EXPERIMENTAL"
    assert item.network_required is False
    assert item.max_records == 20
    assert item.max_abstract_characters_per_record == 50_000
    assert item.max_total_abstract_characters == 200_000
    assert item.proposal_prompt_version == "pubmed_relevance_proposal_v1"
    assert item.blind_review_prompt_version == "pubmed_relevance_blind_review_v1"
    assert item.review_mapper_name == REVIEW_MAPPER_NAME
    assert item.review_mapper_version == REVIEW_MAPPER_VERSION
    assert item.review_mapper_truth_table_sha256 == review_mapper_truth_table_sha256()


def test_relevance_registry_rejects_descriptor_drift() -> None:
    capabilities = CapabilityRegistry()
    original = capabilities.capabilities

    def drifted():
        return tuple(
            replace(item, adapter="example.InvalidAdapter")
            if item.capability_id == "pca.evidence.pubmed_relevance_screening"
            else item
            for item in original()
        )

    capabilities.capabilities = drifted  # type: ignore[method-assign]
    with pytest.raises(RelevanceRuntimeRegistryError, match="adapter mismatch"):
        RelevanceRuntimeRegistry(capabilities)


def test_relevance_capability_cannot_appear_in_evidence_runtime_registry() -> None:
    class DuplicateEvidenceRegistry:
        @staticmethod
        def registrations() -> tuple[EvidenceRuntimeRegistration, ...]:
            return (
                EvidenceRuntimeRegistration(
                    capability_id="pca.evidence.pubmed_relevance_screening",
                    capability_version="0.1.0",
                    operation_kind=EvidenceOperationKind.PUBMED_SEARCH,
                    adapter="unused",
                    required_input_type="unused",
                    required_output_type="unused",
                    network_required=False,
                    predecessor_operation_kind=None,
                ),
            )

    with pytest.raises(RelevanceRuntimeRegistryError, match="exactly one"):
        RelevanceRuntimeRegistry(
            evidence_runtime_registry=DuplicateEvidenceRegistry(),  # type: ignore[arg-type]
        )


@pytest.mark.parametrize("proposal", tuple(RelevanceDecision))
def test_unresolved_blind_assessment_always_blocks(
    proposal: RelevanceDecision,
) -> None:
    mapped = map_blind_assessment(
        proposal_decision=proposal,
        blind_status=BlindAssessmentStatus.UNRESOLVED_BLOCK,
        blind_decision=None,
    )
    assert mapped.action is RelevanceReviewAction.BLOCK
    assert mapped.final_decision is None
    assert mapped.reuse_proposal_spans is False
    assert mapped.require_blind_spans is False


@pytest.mark.parametrize(
    ("proposal", "blind"),
    tuple((proposal, blind) for proposal in RelevanceDecision for blind in RelevanceDecision),
)
def test_decided_blind_assessment_exhaustively_maps(
    proposal: RelevanceDecision,
    blind: RelevanceDecision,
) -> None:
    mapped = map_blind_assessment(
        proposal_decision=proposal,
        blind_status=BlindAssessmentStatus.DECIDED,
        blind_decision=blind,
    )
    if proposal is blind:
        assert mapped.action is RelevanceReviewAction.AGREE
        assert mapped.final_decision is proposal
        assert mapped.reuse_proposal_spans is True
        assert mapped.require_blind_spans is False
    else:
        assert mapped.action is RelevanceReviewAction.OVERRIDE
        assert mapped.final_decision is blind
        assert mapped.reuse_proposal_spans is False
        assert mapped.require_blind_spans is (blind is RelevanceDecision.RELEVANT)


def test_blind_mapper_rejects_status_decision_contradictions() -> None:
    with pytest.raises(ValueError, match="cannot include"):
        map_blind_assessment(
            proposal_decision=RelevanceDecision.RELEVANT,
            blind_status=BlindAssessmentStatus.UNRESOLVED_BLOCK,
            blind_decision=RelevanceDecision.NOT_RELEVANT,
        )
    with pytest.raises(ValueError, match="requires"):
        map_blind_assessment(
            proposal_decision=RelevanceDecision.RELEVANT,
            blind_status=BlindAssessmentStatus.DECIDED,
            blind_decision=None,
        )


def test_blind_mapper_truth_table_has_five_closed_rows() -> None:
    assert len(REVIEW_MAPPER_TRUTH_TABLE) == 5
    assert len(review_mapper_truth_table_sha256()) == 64
