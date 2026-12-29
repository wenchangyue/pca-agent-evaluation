"""Exercise native request/receipt stores using an offline SDK double."""

import json
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.model_budget_receipts import (
    reserve_provider_request,
    settle_provider_call,
)
from pca_research_agent.providers.openai_responses import (
    OpenAIProviderConfigurationError,
    OpenAIResearchIntentClient,
    ProviderCallStore,
    ProviderCallStoreError,
)
from pca_research_agent.runtime.model_budget import TaskModelBudget, TaskModelEnvelope
from tests.unit.test_openai_provider import _FakeResponse, _intent_candidate


class Response(_FakeResponse):
    def __init__(self, *, changes=None):
        super().__init__(_intent_candidate())
        self.changes = changes or {}
        self.usage = self

    def to_dict(self):
        usage = {
            "input_tokens": 321, "output_tokens": 123, "total_tokens": 444,
            "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 50},
        }
        usage.update(self.changes)
        # The SDK response and its usage object have separate serialization APIs.
        return {"id": self.id, "model": self.model, "status": "completed",
                "output_text": self.output_text, "usage": usage, "service_tier": "default"}


class Usage:
    def __init__(self, response):
        self.response = response

    def to_dict(self):
        return self.response.to_dict()["usage"]


class Client:
    max_retries = 0

    def __init__(self, budget, response):
        self.responses = self
        self.budget = budget
        self.response = response
        response.usage = Usage(response)
        self.calls = []

    def create(self, **body):
        assert self.budget.pending is not None  # Reservation precedes side effect.
        self.calls.append(body)
        return self.response


def setup(tmp_path, *, changes=None, before=None):
    budget = TaskModelBudget(TaskModelEnvelope(
        task_id="provider-budget-test", boundary_sha256="a" * 64,
        pricing_sha256="b" * 64, model="gpt-5.6-sol",
        stages=("research_intent_extraction",), cost_ceiling_usd=1,
        input_price_per_million=1, output_price_per_million=2,
    ))
    fake = Client(budget, Response(changes=changes))
    client = OpenAIResearchIntentClient(
        task_id=budget.envelope.task_id, runs_root=tmp_path, client=fake,
        call_id_factory=lambda: "provider_call_budget_test",
        before_call=before or (lambda request: reserve_provider_request(
            budget, request, input_token_ceiling=1000,
        )),
    )
    return budget, fake, client


def test_native_provider_receipt_settles_token_quote_without_fake_bill(tmp_path):
    budget, fake, client = setup(tmp_path)
    client.extract_research_intent({"raw_text": "TP53 research"})
    assert fake.calls[0]["service_tier"] == "default"
    row = settle_provider_call(
        budget, ProviderCallStore(tmp_path), call_id="provider_call_budget_test",
    )
    assert row.reported_cost_usd is None
    assert row.cost_source == "TOKEN_USAGE_AND_PINNED_PRICE_QUOTE"
    assert row.input_tokens == 321 and row.output_tokens == 123
    assert row.priced_cost_usd == 0.000567  # Reasoning output is not added twice.
    assert budget.pending is None


def test_before_call_refusal_has_no_network_call_or_fake_receipt(tmp_path):
    def reject(request):
        raise ValueError("Durable reservation unavailable")
    budget, fake, client = setup(tmp_path, before=reject)
    with pytest.raises(ValueError, match="reservation unavailable"):
        client.extract_research_intent({"raw_text": "TP53 research"})
    assert not fake.calls and client.last_receipt is None
    assert not list(tmp_path.rglob("receipt.json"))
    assert budget.pending is None


def test_hidden_sdk_retry_is_rejected_before_reservation(tmp_path):
    budget, fake, client = setup(tmp_path)
    fake.max_retries = 2
    with pytest.raises(OpenAIProviderConfigurationError, match="max_retries=0"):
        client.extract_research_intent({"raw_text": "TP53 research"})
    assert not fake.calls and budget.pending is None


def test_hook_cannot_reserve_one_request_then_rewrite_it(tmp_path):
    def rewrite(request):
        request["request_body"]["max_output_tokens"] = 1
    _, fake, client = setup(tmp_path, before=rewrite)
    with pytest.raises(OpenAIProviderConfigurationError, match="must not rewrite"):
        client.extract_research_intent({"raw_text": "TP53 research"})
    assert not fake.calls and client.last_receipt is None


@pytest.mark.parametrize("changes", [
    {"total_tokens": 445}, {"input_tokens": None},
    {"input_tokens_details": {"cached_tokens": 999, "cache_write_tokens": 0}},
    {"input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 2}},
])
def test_invalid_or_unsupported_usage_does_not_clear_pending(tmp_path, changes):
    budget, _, client = setup(tmp_path, changes=changes)
    client.extract_research_intent({"raw_text": "TP53 research"})
    with pytest.raises((ValueError, TypeError)):
        settle_provider_call(budget, ProviderCallStore(tmp_path), call_id="provider_call_budget_test")
    assert budget.pending is not None


def test_rewritten_normalized_usage_is_rejected_even_when_json_remains_valid(tmp_path):
    budget, _, client = setup(tmp_path)
    client.extract_research_intent({"raw_text": "TP53 research"})
    path = tmp_path / ProviderCallStore(tmp_path).receipt_path(
        budget.envelope.task_id, "provider_call_budget_test",
    )
    payload = json.loads(path.read_text())
    payload["usage"]["input_tokens"] = 320
    path.write_text(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    with pytest.raises(ValueError, match="inconsistent"):
        settle_provider_call(budget, ProviderCallStore(tmp_path), call_id="provider_call_budget_test")
    assert budget.pending is not None


def test_modified_request_artifact_cannot_settle(tmp_path):
    budget, _, client = setup(tmp_path)
    client.extract_research_intent({"raw_text": "TP53 research"})
    path = next(tmp_path.rglob("request.json"))
    path.write_text("{}\n")
    with pytest.raises(ProviderCallStoreError):
        settle_provider_call(budget, ProviderCallStore(tmp_path), call_id="provider_call_budget_test")
    assert budget.pending is not None


def test_changed_model_envelope_cannot_accept_old_request(tmp_path):
    budget, _, client = setup(tmp_path)
    client.extract_research_intent({"raw_text": "TP53 research"})
    with pytest.raises(ValueError):
        TaskModelBudget.from_records(replace(budget.envelope, model="other"), (), budget.pending)
