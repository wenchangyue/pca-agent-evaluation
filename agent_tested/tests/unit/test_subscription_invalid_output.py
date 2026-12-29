"""Completed invalid generation is failed work, never a free retry."""
from pathlib import Path

import pytest

from pca_research_agent.providers.codex_subscription import SubscriptionTransportError
from pca_research_agent.providers.scientific_contracts import scientific_instructions
from pca_research_agent.providers.subscription_receipts import subscription_contract
from tests.unit.test_subscription_native import prepared, raw_result
from tests.unit.test_subscription_rejection_recovery import reject_call


def test_invalid_generation_settles_known_usage_without_mutating_output(tmp_path, monkeypatch):
    caller, _ = prepared(tmp_path)
    raw = raw_result({"wrong_field": True})["raw_jsonl"].encode()
    error = SubscriptionTransportError(raw, exit_code=0, reason="ValidationError")
    row, ref, path = reject_call(caller, monkeypatch, error)
    before = path.read_bytes()
    result = caller.control.resolve_invalid_output(caller.task_id, row["request"]["call_id"],
        diagnostic_ref=ref, operator_id="synthetic operator")
    assert result.outcome == "FAILED"
    assert (result.input_tokens, result.output_tokens) == (100, 50)
    assert path.read_bytes() == before
    budget = caller.control.budget(caller.task_id)
    assert budget.pending is None and budget.settlements[-1] == result
    original_envelope = budget.envelope
    caller.control.authorize_one_model_retry(caller.task_id,
        failed_receipt_sha256=ref["sha256"], researcher_id="synthetic researcher",
        approval="One additional generation for this failed unit only")
    amended = caller.control.budget(caller.task_id)
    assert amended.envelope == original_envelope
    assert amended.spent_usd == budget.spent_usd
    assert amended._attempt_limit(result.reservation.stage, result.reservation.work_unit_id) == original_envelope.max_attempts + 1
    assert amended._attempt_limit("another_stage", "another_unit") == original_envelope.max_attempts
    with pytest.raises(ValueError, match="unamended"):
        caller.control.authorize_one_model_retry(caller.task_id,
            failed_receipt_sha256=ref["sha256"], researcher_id="synthetic researcher",
            approval="Cannot add again")
    with pytest.raises(ValueError, match="one pending"):
        caller.control.resolve_invalid_output(caller.task_id, row["request"]["call_id"],
            diagnostic_ref=ref, operator_id="synthetic operator")


def test_unknown_timeout_cannot_be_settled_as_completed_output(tmp_path, monkeypatch):
    caller, _ = prepared(tmp_path)
    row, ref, _ = reject_call(caller, monkeypatch,
        SubscriptionTransportError(b"", reason="TimeoutError"))
    with pytest.raises(ValueError, match="does not prove"):
        caller.control.resolve_invalid_output(caller.task_id, row["request"]["call_id"],
            diagnostic_ref=ref, operator_id="synthetic operator")
    assert caller.control.budget(caller.task_id).pending is not None


def test_blind_prompt_v2_keeps_v1_and_schema_exact():
    root = Path(__file__).resolve().parents[2] / "schemas"
    old_schema, old_prompt, old_rules = subscription_contract(
        "pubmed_relevance_blind_review", root, prompt_version="pubmed_relevance_blind_review_v1")
    schema, prompt, rules = subscription_contract("pubmed_relevance_blind_review", root)
    assert schema == old_schema
    assert old_prompt == "pubmed_relevance_blind_review_v1"
    assert old_rules == scientific_instructions("pubmed_relevance_blind_review")
    assert prompt == "pubmed_relevance_blind_review_v2"
    assert "evidence_spans MUST be []" in rules
    with pytest.raises(ValueError, match="Unsupported"):
        subscription_contract("pubmed_relevance_blind_review", root, prompt_version="unknown")
