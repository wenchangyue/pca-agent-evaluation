from copy import deepcopy

import pytest

from pca_research_agent.evidence.explicit_claim import ExplicitClaimBindingError, _validate_proposal


@pytest.mark.parametrize("text,valid", [
    ("在该队列中，SPOP 与复发相关。", True),
    ("In this cohort, SPOP is associated with recurrence.", True),
    (" ＳＰＯＰ is associated with recurrence", False),
    ("SPOP is associated with recurrence ", False),
    ("SPOP 与复发相关？", False),
])
def test_only_punctuation_width_is_allowed_without_modifying_source(text, valid):
    proposal = {"schema_version": "1.0.0", "workflow_id": "synthetic", "model_provenance": {
        "provider": "synthetic", "model": "synthetic", "mode": "CODEX_HOST", "reasoning_effort": "high"},
        "claims": [{"candidate_id": "candidate_01", "target_claim": text,
            "scope_statement": "synthetic scope", "rationale": "synthetic rationale",
            "source_pmids": ["111"], "truth_status": "UNASSESSED"}]}
    original = deepcopy(proposal)
    context = {"workflow_id": "synthetic", "research_question": "Does SPOP relate to recurrence?",
               "relevant_pmids": ["111"]}
    if valid:
        _validate_proposal(context, proposal)
    else:
        with pytest.raises(ExplicitClaimBindingError):
            _validate_proposal(context, proposal)
    assert proposal == original
