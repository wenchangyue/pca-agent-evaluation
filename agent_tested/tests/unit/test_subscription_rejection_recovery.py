"""Native append-only recovery without fabricated usage or approval."""
import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from pca_research_agent.coordinator.task_graph_review import review_confirmed_task_graph
from pca_research_agent.providers.codex_subscription import SubscriptionTransportError
from pca_research_agent.runtime.model_budget import TaskModelBudget
from tests.unit.test_subscription_native import prepared
from tests.unit.test_subscription_rejection_classification import rejection


def reject_call(caller, monkeypatch, error=None):
    def fail(request):
        raise error or rejection()
    monkeypatch.setattr(caller.client, "execute", fail)
    with pytest.raises(SubscriptionTransportError):
        review_confirmed_task_graph(caller)
    row = caller.control.model_calls(caller.task_id)[-1]
    paths = list((caller.root/caller.task_id/"model_budget_artifacts").glob("subscription_transport_diagnostic_*.json"))
    path = next(p for p in paths if json.loads(p.read_text())["call_id"] == row["request"]["call_id"])
    ref = caller.control._persist(caller.task_id, "subscription_transport_diagnostic", json.loads(path.read_text()))
    return row, ref, path


def test_rejection_resolution_preserves_evidence_and_replays(tmp_path, monkeypatch):
    caller, client = prepared(tmp_path)
    good = client.execute
    row, ref, path = reject_call(caller, monkeypatch)
    original = path.read_bytes()
    settled = caller.control.resolve_schema_rejection(caller.task_id,row["request"]["call_id"],
        diagnostic_ref=ref,operator_id="synthetic repair operator")
    assert settled.input_tokens is None and settled.output_tokens is None
    assert settled.accounted_cost_usd == row["reservation"]["cost_usd_ceiling"]
    assert settled.outcome == "REQUEST_REJECTED" and path.read_bytes() == original
    budget = caller.control.budget(caller.task_id)
    assert budget.pending is None
    replay = TaskModelBudget.from_records(budget.envelope,budget.settlements)
    assert replay.spent_usd == budget.spent_usd
    monkeypatch.setattr(client,"execute",good)
    caller.config = replace(caller.config,resume_started_at_utc=datetime.now(UTC).isoformat())
    assert review_confirmed_task_graph(caller)["status"] == "APPROVED"
    assert len(client.calls) == 1
    assert len(caller.control.model_calls(caller.task_id)) == 2


def test_unknown_outcome_cannot_be_recovered_as_rejection(tmp_path, monkeypatch):
    caller, _ = prepared(tmp_path)
    row, ref, _ = reject_call(caller,monkeypatch,SubscriptionTransportError(b'',reason="TimeoutError"))
    with pytest.raises(ValueError,match="does not prove"):
        caller.control.resolve_schema_rejection(caller.task_id,row["request"]["call_id"],
            diagnostic_ref=ref,operator_id="synthetic")
    assert caller.control.budget(caller.task_id).pending is not None


def test_wrong_call_and_duplicate_resolution_fail_closed(tmp_path, monkeypatch):
    caller, _ = prepared(tmp_path)
    row, ref, _ = reject_call(caller,monkeypatch)
    with pytest.raises(ValueError,match="one pending"):
        caller.control.resolve_schema_rejection(caller.task_id,"wrong",diagnostic_ref=ref,operator_id="synthetic")
    caller.control.resolve_schema_rejection(caller.task_id,row["request"]["call_id"],
        diagnostic_ref=ref,operator_id="synthetic")
    with pytest.raises(ValueError,match="one pending"):
        caller.control.resolve_schema_rejection(caller.task_id,row["request"]["call_id"],
            diagnostic_ref=ref,operator_id="synthetic")


def test_second_rejection_stops_without_third_transport(tmp_path, monkeypatch):
    caller, _ = prepared(tmp_path)
    for _ in range(2):
        row, ref, _ = reject_call(caller,monkeypatch)
        caller.control.resolve_schema_rejection(caller.task_id,row["request"]["call_id"],
            diagnostic_ref=ref,operator_id="synthetic")
    with pytest.raises(ValueError,match="Repeated request rejection"):
        review_confirmed_task_graph(caller)
    assert len(caller.control.model_calls(caller.task_id)) == 2


def test_rejection_does_not_spend_the_one_generation_attempt(tmp_path):
    caller, _ = prepared(tmp_path)
    budget = TaskModelBudget(replace(caller.control.budget(caller.task_id).envelope,max_attempts=1))
    first = budget.reserve(stage="scientific_review",request_sha256="a"*64,
        input_token_ceiling=100,max_output_tokens=100,work_unit_id="q")
    budget.settle_rejected_request(reservation_sha256=first.sha256,receipt_sha256="b"*64)
    second = budget.reserve(stage="scientific_review",request_sha256="c"*64,
        input_token_ceiling=100,max_output_tokens=100,work_unit_id="q")
    assert second.attempt_index == 2
    budget.settle(reservation_sha256=second.sha256,receipt_sha256="d"*64,
        input_tokens=10,output_tokens=10,cost_usd=None,outcome="FAILED")
    with pytest.raises(ValueError,match="attempts exhausted"):
        budget.assert_can_continue()


def test_recovery_window_without_resolution_cannot_start_transport(tmp_path):
    caller, client = prepared(tmp_path)
    caller.config = replace(caller.config,resume_started_at_utc=datetime.now(UTC).isoformat())
    with pytest.raises(ValueError,match="requires a resolved"):
        review_confirmed_task_graph(caller)
    assert client.calls == []
