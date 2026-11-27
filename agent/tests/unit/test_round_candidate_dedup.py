from copy import deepcopy

from pca_research_agent.reporting.abstract_direction_candidate import deduplicate_round_candidates


def row(source):
    return {"question_node_id": "q", "claim_id": source, "pmid": "111",
            "assessed_target_claim": "Synthetic proposition", "abstract_direction": "SUPPORTS",
            "evidence_spans": ["Synthetic source"], "quantity_audit": {"n": 10},
            "source_outcome": {"sha256": source}}


def test_repeated_source_is_not_extra_evidence():
    values = [row("a"), row("b")]
    before = deepcopy(values)
    kept, excluded = deduplicate_round_candidates(values)
    assert kept == [values[0]] and len(excluded) == 1
    assert excluded[0]["reason"] == "DUPLICATE_SOURCE_CLASSIFICATION"
    assert values == before


def test_disagreement_is_not_resolved_by_latest_or_majority():
    values = [row("a"), row("b"), row("c")]
    values[1]["abstract_direction"] = "REFUTES"
    kept, excluded = deduplicate_round_candidates(values)
    assert kept == [] and len(excluded) == 3
    assert {x["reason"] for x in excluded} == {"CROSS_ROUND_ASSESSMENT_CONFLICT"}


def test_distinct_propositions_are_not_silently_merged():
    values = [row("a"), row("b")]
    values[1]["assessed_target_claim"] = "Another synthetic proposition"
    kept, excluded = deduplicate_round_candidates(values)
    assert kept == values and excluded == []
