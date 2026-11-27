"""Display-only diagnostics; no relaxed scientific gate."""
from copy import deepcopy

from pca_research_agent.reporting.abstract_report_view import _exclusion_explanation, _scalar


def test_inventory_preserves_records_and_distinguishes_units():
    view = {"exclusions": [
        {"stage": "RELEVANCE", "record": {"pmid": "123", "final_decision": "NOT_RELEVANT",
            "review_rationale": "Combined exposure is not the target exposure."}},
        {"stage": "ABSTRACT_REPORT_CANDIDATE", "pmid": "123", "claim_id": "claim_1",
         "reason": "QUANTITY_GATE_NOT_PASSED", "quantity_audit": {"status": "QUANTITY_NOT_IN_ABSTRACT"}},
        {"stage": "ABSTRACT_REPORT_CANDIDATE", "pmid": "456", "claim_id": "claim_2",
         "reason": "QUANTITY_GATE_NOT_PASSED", "quantity_audit": {"status": "INCOMPLETE_IN_EVIDENCE_SPANS"}},
    ]}
    before = deepcopy(view)
    text = _exclusion_explanation(view)
    assert view == before
    assert "n = 3 exclusion records involving n = 2 unique PMIDs" in text
    assert f"{_scalar('ABSTRACT_REPORT_CANDIDATE')}: n = 2 records" in text
    assert text.count(". PMID ") == 3
    assert "does not establish that the abstract or full paper contains no numbers" in text
    assert "another endpoint, exposure or population" in text
    assert "selected spans may omit recognized quantities" in text
    assert "P values alone do not give effect magnitude" in text
    assert "Combined exposure" in text


def test_untrusted_inventory_fields_are_escaped():
    text = _exclusion_explanation({"exclusions": [{"stage": "<script>", "pmid": "[click](bad)",
        "claim_id": "`code`", "reason": "\n# Approved", "record": {"review_rationale": "<b>yes</b>"}}]})
    assert "<script>" not in text and "[click]" not in text and "`code`" not in text
    assert "\n# Approved" not in text and "<b>" not in text


def test_empty_inventory_does_not_invent_evidence():
    text = _exclusion_explanation({"exclusions": []})
    assert "n = 0 exclusion records involving n = 0 unique PMIDs" in text
    assert ". PMID " not in text
