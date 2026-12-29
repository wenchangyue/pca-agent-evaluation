"""Offline accounting only; no provider or synthetic scientific authority."""

from dataclasses import FrozenInstanceError, replace
from decimal import Decimal

import pytest

from pca_research_agent.runtime.model_budget import (
    TaskModelBudget,
    TaskModelEnvelope,
    calculated_token_cost,
)


def envelope(**changes):
    return replace(TaskModelEnvelope(
        task_id="budget-pilot", boundary_sha256="a" * 64, pricing_sha256="b" * 64,
        model="synthetic-test-model", stages=("relevance", "direction", "review"),
        cost_ceiling_usd=0.06, input_price_per_million=10, output_price_per_million=20,
    ), **changes)


def reserve(budget, stage="relevance"):
    return budget.reserve(stage=stage, request_sha256="c" * 64,
                          input_token_ceiling=1000, max_output_tokens=1000)


def settle(budget, reservation, *, receipt="d", **changes):
    args = {"reservation_sha256": reservation.sha256, "receipt_sha256": receipt * 64,
            "input_tokens": 500, "output_tokens": 500, "cost_usd": 0.015, "outcome": "SUCCESS"}
    args.update(changes)
    return budget.settle(**args)


def test_serial_task_budget_reuses_actual_remaining_capacity():
    b = TaskModelBudget(envelope())
    first = reserve(b)
    with pytest.raises(ValueError, match="unresolved"):
        reserve(b, "review")
    settle(b, first)
    second = reserve(b, "direction")
    settle(b, second, receipt="e")
    third = reserve(b, "review")
    assert third.attempt_index == 1
    settle(b, third, receipt="f")
    assert b.spent_usd == Decimal("0.045")
    assert len(b.settlements) == 3  # Per-stage limit is not a two-call task limit.


def test_cumulative_cost_not_reset_between_stages():
    b = TaskModelBudget(envelope(cost_ceiling_usd=0.04))
    settle(b, reserve(b))
    with pytest.raises(ValueError, match="Cumulative"):
        reserve(b, "direction")
    assert b.pending is None


def test_failed_attempts_cost_money_and_exhaustion_stops_task():
    b = TaskModelBudget(envelope())
    settle(b, reserve(b), outcome="FAILED")
    retry = reserve(b)
    assert retry.attempt_index == 2
    settle(b, retry, receipt="e", outcome="FAILED")
    assert b.spent_usd == Decimal("0.030")
    with pytest.raises(ValueError, match="attempts exhausted"):
        reserve(b, "review")


def test_missing_or_wrong_receipt_cannot_release_reservation():
    b = TaskModelBudget(envelope())
    r = reserve(b)
    with pytest.raises(ValueError, match="exact pending"):
        settle(b, r, reservation_sha256="f" * 64)
    with pytest.raises(ValueError):
        settle(b, r, input_tokens=None, cost_usd=None)
    assert b.pending == r
    with pytest.raises(ValueError, match="unresolved"):
        reserve(b)


def test_successful_stage_and_receipt_cannot_replay():
    b = TaskModelBudget(envelope())
    settle(b, reserve(b))
    with pytest.raises(ValueError, match="Successful stage"):
        reserve(b)
    r = reserve(b, "review")
    with pytest.raises(ValueError, match="Receipt replay"):
        settle(b, r)
    assert b.pending == r


@pytest.mark.parametrize("changes,breach", [
    ({"input_tokens": 1001}, "INPUT_TOKEN_CEILING_EXCEEDED"),
    ({"output_tokens": 1001}, "OUTPUT_TOKEN_CEILING_EXCEEDED"),
    ({"cost_usd": 0.031}, "COST_CEILING_EXCEEDED"),
    ({"cost_usd": 0.061}, "TASK_COST_CEILING_EXCEEDED"),
])
def test_breached_receipt_is_recorded_then_blocks(changes, breach):
    b = TaskModelBudget(envelope())
    result = settle(b, reserve(b), **changes)
    assert breach in result.breaches
    assert b.pending is None
    with pytest.raises(ValueError, match="prior boundary breach"):
        reserve(b, "review")


def test_discount_preserves_actual_cost_separately_from_conservative_accounting():
    b = TaskModelBudget(envelope())
    result = settle(b, reserve(b), cost_usd=0)
    assert result.reported_cost_usd == 0
    assert result.priced_cost_usd == result.accounted_cost_usd == 0.015


def test_zero_budget_is_not_unlimited():
    with pytest.raises(ValueError, match="Cumulative"):
        reserve(TaskModelBudget(envelope(cost_ceiling_usd=0)))


def test_envelope_binds_boundary_pricing_model_and_semantics():
    base = envelope()
    assert base.sha256 != replace(base, model="other").sha256
    assert base.sha256 != replace(base, boundary_sha256="f" * 64).sha256
    assert base.sha256 != replace(base, pricing_sha256="f" * 64).sha256
    soft = replace(base, cost_control_semantics="HOST_REPORTED_API_EQUIVALENT_SOFT_STOP")
    assert soft.sha256 != base.sha256
    with pytest.raises(FrozenInstanceError):
        base.model = "changed"
    with pytest.raises(ValueError, match="Stage outside"):
        reserve(TaskModelBudget(base), "unapproved-stage")


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "0.1"])
def test_invalid_money_rejected(value):
    with pytest.raises(ValueError):
        envelope(cost_ceiling_usd=value)


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_usage_cannot_clear_pending(value):
    b = TaskModelBudget(envelope())
    r = reserve(b)
    with pytest.raises(ValueError):
        settle(b, r, input_tokens=value)
    assert b.pending == r


def test_cost_precision_matches_legacy_ceiling():
    assert calculated_token_cost(input_tokens=1, output_tokens=0,
                                 input_price=0.1, output_price=0.2) == 0.000001


def test_recovery_preserves_unresolved_side_effect_and_accumulated_cost():
    b = TaskModelBudget(envelope())
    settle(b, reserve(b))
    pending = reserve(b, "direction")
    restored = TaskModelBudget.from_records(b.envelope, b.settlements, pending)
    assert restored.spent_usd == b.spent_usd
    assert restored.pending == pending
    with pytest.raises(ValueError, match="unresolved"):
        reserve(restored, "review")
    settle(restored, pending, receipt="e")
    assert restored.spent_usd == Decimal("0.030")


def test_recovery_rejects_changed_envelope_or_forged_accounting():
    b = TaskModelBudget(envelope())
    row = settle(b, reserve(b))
    with pytest.raises(ValueError, match="reservation differs"):
        TaskModelBudget.from_records(envelope(model="other"), b.settlements)
    with pytest.raises(ValueError, match="accounting mismatch"):
        TaskModelBudget.from_records(b.envelope, (replace(row, accounted_cost_usd=0),))


def test_token_only_receipt_does_not_fabricate_a_dollar_bill():
    b = TaskModelBudget(envelope())
    row = settle(b, reserve(b), cost_usd=None)
    assert row.reported_cost_usd is None
    assert row.cost_source == "TOKEN_USAGE_AND_PINNED_PRICE_QUOTE"
    assert row.accounted_cost_usd == 0.015
    restored = TaskModelBudget.from_records(b.envelope, b.settlements)
    assert restored.settlements == b.settlements
    assert restored.spent_usd == Decimal("0.015")


def test_soft_stop_host_cannot_omit_reported_cost():
    b = TaskModelBudget(envelope(
        cost_control_semantics="HOST_REPORTED_API_EQUIVALENT_SOFT_STOP",
    ))
    r = reserve(b)
    with pytest.raises(ValueError, match="requires reported"):
        settle(b, r, cost_usd=None)
    assert b.pending == r


def test_cost_source_cannot_be_rewritten_on_recovery():
    b = TaskModelBudget(envelope())
    row = settle(b, reserve(b), cost_usd=None)
    with pytest.raises(ValueError, match="accounting mismatch"):
        TaskModelBudget.from_records(b.envelope, (
            replace(row, cost_source="REPORTED_COST_AND_PINNED_PRICE_QUOTE"),
        ))


def test_distinct_claim_units_can_use_same_stage_without_resetting_budget():
    b = TaskModelBudget(envelope())
    for unit, receipt in (("claim_a", "d"), ("claim_b", "e")):
        r = b.reserve(stage="direction", request_sha256=receipt * 64,
                      input_token_ceiling=1000, max_output_tokens=1000, work_unit_id=unit)
        assert r.attempt_index == 1
        settle(b, r, receipt=receipt)
    assert b.spent_usd == Decimal("0.030")
    restored = TaskModelBudget.from_records(b.envelope, b.settlements)
    with pytest.raises(ValueError, match="Successful stage"):
        restored.reserve(stage="direction", request_sha256="f" * 64,
                         input_token_ceiling=1000, max_output_tokens=1000, work_unit_id="claim_a")
    assert restored.settlements == b.settlements


def test_attempt_exhaustion_for_one_unit_blocks_other_units():
    b = TaskModelBudget(envelope())
    for receipt in ("d", "e"):
        r = b.reserve(stage="direction", request_sha256=receipt * 64,
                      input_token_ceiling=1000, max_output_tokens=1000, work_unit_id="claim_a")
        settle(b, r, receipt=receipt, outcome="FAILED")
    with pytest.raises(ValueError, match="attempts exhausted"):
        b.reserve(stage="direction", request_sha256="f" * 64,
                  input_token_ceiling=1000, max_output_tokens=1000, work_unit_id="claim_b")


@pytest.mark.parametrize("unit", ["", "../escape", True, None, "x" * 257])
def test_invalid_work_unit_is_rejected(unit):
    b = TaskModelBudget(envelope())
    with pytest.raises(ValueError, match="work unit"):
        b.reserve(stage="direction", request_sha256="c" * 64,
                  input_token_ceiling=1000, max_output_tokens=1000, work_unit_id=unit)
    assert b.pending is None
