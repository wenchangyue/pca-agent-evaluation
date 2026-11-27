"""Offline native-journal recovery tests, not live authority or science."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.scientific_calls import BudgetedScientificCaller
from pca_research_agent.coordinator.task_boundary_confirmation import (
    envelope_from_packet,
    prepare_confirmation_packet,
)
from pca_research_agent.evidence.relevance import (
    relevance_blind_review_model_request,
    relevance_proposal_model_request,
)
from pca_research_agent.providers.openai_responses import OpenAIProviderConfig
from pca_research_agent.providers.scientific_contracts import RUNTIME_FIELDS, SCIENTIFIC_CONTRACTS
from tests.unit.test_provider_budget_bridge import Response, Usage
from tests.unit.test_relevance_blind_assessment import _proposal, _snapshot
from tests.unit.test_task_boundary_confirmation import confirm, setup

OP = "pubmed_relevance_proposal"
TASK = "boundary-test"


class FakeClient:
    max_retries = 0

    def __init__(self, response):
        self.responses = self
        self.response = response
        self.calls = []

    def create(self, **body):
        self.calls.append(body)
        self.response.id = f"response_{len(self.calls)}"
        return self.response


def harness(tmp_path, *, confirm_boundary=True):
    control, packet, symbols = setup(tmp_path)
    envelope = replace(envelope_from_packet(packet), model="gpt-5.6-sol",
                       stages=(*SCIENTIFIC_CONTRACTS, "scientific_review"))
    packet = prepare_confirmation_packet(packet["front_door"], envelope, symbols=symbols)
    if confirm_boundary:
        confirm(control, packet, symbols)
    control.bind_envelope(TASK, envelope)
    snapshot = _snapshot()
    request = relevance_proposal_model_request(snapshot)
    output = {k: v for k, v in _proposal(snapshot).to_dict().items() if k not in RUNTIME_FIELDS}
    response = Response()
    response.output_text = json.dumps(output)
    response.usage = Usage(response)
    fake = FakeClient(response)

    def authorize(confirmation, operation, native):
        # Synthetic authority only: test plumbing against this exact fixture.
        assert confirmation["task_id"] == TASK
        assert operation == OP and native == request

    runner = BudgetedScientificCaller(
        runs_root=tmp_path / "runs", task_id=TASK, config=OpenAIProviderConfig(max_retries=0),
        client=fake, authorize_request=authorize, input_token_bound=lambda _: 1000,
    )
    return runner, request, fake


def test_completed_call_is_reused_without_a_second_charge(tmp_path):
    runner, request, fake = harness(tmp_path)
    first = runner.execute(OP, request)
    second = runner.execute(OP, request)
    assert not first.reused and second.reused and first.call_id == second.call_id
    assert first.output == second.output
    assert len(fake.calls) == 1
    assert len(runner.control.model_calls(TASK)) == 1
    assert len(runner.control.budget(TASK).settlements) == 1


def test_receipt_landed_before_crash_is_settled_on_resume(tmp_path, monkeypatch):
    runner, request, fake = harness(tmp_path)
    original = runner.control.settle_call
    monkeypatch.setattr(runner.control, "settle_call", lambda *a: (_ for _ in ()).throw(RuntimeError("crash")))
    with pytest.raises(RuntimeError, match="crash"):
        runner.execute(OP, request)
    assert runner.control.budget(TASK).pending is not None
    monkeypatch.setattr(runner.control, "settle_call", original)
    resumed = runner.execute(OP, request)
    assert resumed.reused and len(fake.calls) == 1
    assert runner.control.budget(TASK).pending is None


def test_unknown_usage_keeps_pending_and_never_blind_retries(tmp_path):
    runner, request, fake = harness(tmp_path)
    fake.response.changes = {"input_tokens": None}
    with pytest.raises(ValueError, match="usage"):
        runner.execute(OP, request)
    with pytest.raises(ValueError, match="usage"):
        runner.execute(OP, request)
    assert len(fake.calls) == 1 and runner.control.budget(TASK).pending is not None


def test_counted_invalid_outputs_exhaust_attempts_without_unbounded_retry(tmp_path):
    runner, request, fake = harness(tmp_path)
    fake.response.output_text = "{}"
    with pytest.raises(ValueError, match="attempts exhausted"):
        runner.execute(OP, request)
    assert len(fake.calls) == 2
    budget = runner.control.budget(TASK)
    assert len(budget.settlements) == 2 and budget.spent_usd > 0 and budget.pending is None


def test_no_confirmation_means_no_transport(tmp_path):
    runner, request, fake = harness(tmp_path, confirm_boundary=False)
    with pytest.raises(ValueError, match="No researcher-confirmed"):
        runner.execute(OP, request)
    assert not fake.calls


def test_authorization_rejection_and_rewrite_precede_transport(tmp_path):
    runner, request, fake = harness(tmp_path)
    runner.authorize_request = lambda *args: (_ for _ in ()).throw(ValueError("scope rejected"))
    with pytest.raises(ValueError, match="scope rejected"):
        runner.execute(OP, request)
    runner.authorize_request = lambda c, o, r: r.update(extra="rewritten")
    with pytest.raises(ValueError, match="must not rewrite"):
        runner.execute(OP, deepcopy(request))
    assert not fake.calls and not runner.control.model_calls(TASK)


def test_reuse_rejects_changed_configuration(tmp_path):
    runner, request, fake = harness(tmp_path)
    runner.execute(OP, request)
    runner.config = replace(runner.config, max_output_tokens=runner.config.max_output_tokens + 1)
    with pytest.raises(ValueError, match="different request/config"):
        runner.execute(OP, request)
    assert len(fake.calls) == 1


def test_accounting_breach_cannot_be_returned_as_scientific_success(tmp_path):
    runner, request, fake = harness(tmp_path)
    runner.input_token_bound = lambda _: 1
    with pytest.raises(ValueError, match="exceeded"):
        runner.execute(OP, request)
    with pytest.raises(ValueError, match="prior boundary breach"):
        runner.execute(OP, request)
    assert len(fake.calls) == 1


def test_review_without_settled_proposal_is_rejected_before_transport(tmp_path):
    runner, _, fake = harness(tmp_path)
    runner.authorize_request = lambda *args: None
    with pytest.raises(ValueError, match="settled exact proposal"):
        runner.execute("pubmed_relevance_blind_review", relevance_blind_review_model_request(_snapshot()))
    assert not fake.calls


def test_review_source_substitution_is_rejected_before_transport(tmp_path):
    runner, request, fake = harness(tmp_path)
    proposal = runner.execute(OP, request)
    runner.authorize_request = lambda *args: None
    review_request = relevance_blind_review_model_request(_snapshot())
    review_request["task_context"]["research_question"] = "A substituted question"
    with pytest.raises(ValueError, match="differs from its proposal source"):
        runner.execute("pubmed_relevance_blind_review", review_request, proposal_call_id=proposal.call_id)
    assert len(fake.calls) == 1


def test_unknown_transport_outcome_is_not_reissued(tmp_path):
    runner, request, fake = harness(tmp_path)

    def disconnected(**body):
        fake.calls.append(body)
        raise ConnectionError("Synthetic dropped response")

    fake.create = disconnected
    for _ in range(2):
        with pytest.raises(ValueError, match="receipt does not match"):
            runner.execute(OP, request)
    assert len(fake.calls) == 1 and runner.control.budget(TASK).pending is not None


def test_token_bound_cannot_mutate_request_before_reservation(tmp_path):
    runner, request, fake = harness(tmp_path)

    def mutate(native):
        native["request_body"]["max_output_tokens"] = 1
        return 1000

    runner.input_token_bound = mutate
    with pytest.raises(ValueError, match="Token bound must not rewrite"):
        runner.execute(OP, request)
    assert not fake.calls and not runner.control.model_calls(TASK)
