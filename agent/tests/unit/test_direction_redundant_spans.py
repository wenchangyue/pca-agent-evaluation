from types import SimpleNamespace

import pytest

from pca_research_agent.evidence.claim_direction import (
    ClaimDirectionProposal,
    ClaimDirectionScientificReview,
    ClaimDirectionScreeningError,
    _validate_review,
)
from tests.unit.test_claim_direction_screening import PMID, SUPPORT_SPAN, _proposal, _review


def test_agree_only_allows_exact_proposal_span_redundancy():
    context = SimpleNamespace(workflow_id="direction_" + "a" * 16, claim_id="claim_" + "b" * 16,
        records=[SimpleNamespace(pmid=PMID, abstract_text=SUPPORT_SPAN + " Different valid quotation.")])
    proposal = ClaimDirectionProposal.from_dict(_proposal(context.workflow_id, context.claim_id))
    for spans in ([], list(proposal.records[0].evidence_spans)):
        review = ClaimDirectionScientificReview.from_dict(_review(context.workflow_id, context.claim_id, spans=spans))
        _validate_review(context, proposal, review)
    review = ClaimDirectionScientificReview.from_dict(_review(context.workflow_id, context.claim_id,
        spans=["Different valid quotation."]))
    with pytest.raises(ClaimDirectionScreeningError, match="AGREE reuses"):
        _validate_review(context, proposal, review)
