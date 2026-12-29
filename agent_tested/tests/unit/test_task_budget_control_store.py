"""Offline provider calls use the native durable Coordinator journal."""

from dataclasses import replace

import pytest

from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.providers.openai_responses import OpenAIResearchIntentClient
from pca_research_agent.runtime.model_budget import TaskModelEnvelope
from tests.unit.test_provider_budget_bridge import Response, Usage

TASK = "native-budget-test"


def setup(tmp_path):
    store = TaskBudgetControlStore(tmp_path)
    store.start_session(task_id=TASK, raw_request="TP53 literature")
    envelope = TaskModelEnvelope(
        task_id=TASK, boundary_sha256="a" * 64, pricing_sha256="b" * 64,
        model="gpt-5.6-sol", stages=("research_intent_extraction",),
        cost_ceiling_usd=1, input_price_per_million=1, output_price_per_million=2,
    )
    store.bind_envelope(TASK, envelope)
    return store, envelope


class DurableClient:
    max_retries = 0

    def __init__(self, root):
        self.root = root
        self.responses = self
        self.calls = 0

    def create(self, **body):
        # A fresh reader must see the reservation before any transport side effect.
        assert TaskBudgetControlStore(self.root).budget(TASK).pending is not None
        self.calls += 1
        response = Response()
        response.usage = Usage(response)
        return response


def call(store, tmp_path, *, unit="task"):
    fake = DurableClient(tmp_path)
    client = OpenAIResearchIntentClient(
        task_id=TASK, runs_root=tmp_path, client=fake,
        call_id_factory=lambda: "provider_call_native_budget" + ("" if unit == "task" else "_" + unit),
        before_call=lambda request: store.reserve_call(
            TASK, request, input_token_ceiling=1000, work_unit_id=unit,
        ),
    )
    client.extract_research_intent({"raw_text": "TP53 literature"})
    return fake


def test_native_journal_restart_and_receipt_settlement(tmp_path):
    store, _ = setup(tmp_path)
    assert call(store, tmp_path).calls == 1
    restarted = TaskBudgetControlStore(tmp_path)
    assert restarted.budget(TASK).pending is not None
    row = restarted.settle_call(TASK, "provider_call_native_budget")
    assert row.reported_cost_usd is None
    assert row.priced_cost_usd == 0.000567
    assert TaskBudgetControlStore(tmp_path).budget(TASK).pending is None
    with restarted.read_state(TASK) as state:
        assert len(state.events) == 5
        assert state.pending_action_intent is None
        assert all("DECIDE" not in (e.action_type.value if e.action_type else "") for e in state.events)


def test_envelope_exact_retry_and_change_rejection(tmp_path):
    store, envelope = setup(tmp_path)
    store.bind_envelope(TASK, envelope)
    with store.read_state(TASK) as state:
        assert len(state.events) == 3
    with pytest.raises(ValueError, match="different"):
        store.bind_envelope(TASK, replace(envelope, cost_ceiling_usd=2))


def test_unsettled_call_blocks_second_transport(tmp_path):
    store, _ = setup(tmp_path)
    call(store, tmp_path)
    with pytest.raises(ValueError):
        call(TaskBudgetControlStore(tmp_path), tmp_path)
    assert store.budget(TASK).pending is not None


def test_legacy_adapter_cannot_create_new_contract(tmp_path):
    with pytest.raises(ResearchTaskControlStoreError, match="claim-gated"):
        ResearchTaskControlStore(tmp_path).start_session(
            task_id=TASK, raw_request="TP53", coordinator_contract_version="claim-gated-0.1.0",
        )
    with pytest.raises(ValueError, match="legacy"):
        TaskBudgetControlStore(tmp_path).start_session(
            task_id=TASK, raw_request="TP53", coordinator_contract_version="m5-0.2.0",
        )


def test_tampered_budget_artifact_rejected_on_restart(tmp_path):
    store, _ = setup(tmp_path)
    path = next((tmp_path / TASK / "model_budget_artifacts").glob("*.json"))
    path.write_bytes(path.read_bytes().replace(b'"cost_ceiling_usd":1', b'"cost_ceiling_usd":2'))
    with pytest.raises(ResearchTaskControlStoreError):
        store.budget(TASK)


def test_two_logical_units_share_stage_and_survive_native_replay(tmp_path):
    store, _ = setup(tmp_path)
    for unit in ("claim_a", "claim_b"):
        assert call(store, tmp_path, unit=unit).calls == 1
        store = TaskBudgetControlStore(tmp_path)
        assert store.budget(TASK).pending.work_unit_id == unit
        store.settle_call(TASK, "provider_call_native_budget_" + unit)
    assert [r.reservation.work_unit_id for r in store.budget(TASK).settlements] == ["claim_a", "claim_b"]
    with pytest.raises(ValueError, match="Successful stage"):
        call(store, tmp_path, unit="claim_a")
