"""Native receipt and accounting integration using synthetic transport only."""
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.preparation_scope import SourceBoundRequestedAction
from pca_research_agent.coordinator.subscription_preparation import (
    RecordedPreparationClient,
    SubscriptionPreparationCaller,
)
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.dispatcher.classifier import StructuredSemanticClassifier
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.providers.codex_subscription import SEMANTICS, SubscriptionConfig
from pca_research_agent.runtime.model_budget import TaskModelEnvelope
from tests.unit.test_subscription_native import raw_result

TEXT = "查文献：使用 TCGA-PRAD 的前列腺癌 PTEN 研究报告了什么？只总结已发表结果，不下载数据。"


def setup(tmp_path):
    root, task = tmp_path / "runs", "synthetic-action"
    guard = SourceBoundRequestedAction(runs_root=root, task_id=task, raw_text=TEXT)
    control = TaskBudgetControlStore(root)
    control.start_session(task_id=task, raw_request=TEXT)
    control.bind_envelope(task, TaskModelEnvelope(task_id=task,
        boundary_sha256=guard.request_sha256, pricing_sha256="b" * 64, model="gpt-5.6-sol",
        stages=("requested_action_classification",), cost_ceiling_usd=1,
        input_price_per_million=1, output_price_per_million=2,
        cost_control_semantics=SEMANTICS))

    class Transport:
        def __init__(self):
            self.calls = []

        def execute(self, request):
            self.calls.append(deepcopy(request))
            data = request["input_payload"]
            output = {key: data[key] for key in ("contract_version", "input_sha256")}
            output.update(requested_action="LITERATURE", evidence_spans=["只总结已发表结果，不下载数据"],
                          confidence=0.9, rationale=["Synthetic literature-only action"])
            return raw_result(output, len(self.calls))

    transport = Transport()
    caller = SubscriptionPreparationCaller(runs_root=root, task_id=task,
        config=SubscriptionConfig(executable="/synthetic/codex", max_task_calls=1),
        client=transport, authorize_request=guard, input_token_bound=lambda _: 1000)
    return caller, transport, guard


def test_action_uses_native_receipt_and_reuses_without_second_call(tmp_path):
    caller, transport, guard = setup(tmp_path)
    client = RecordedPreparationClient(caller)
    dispatcher = Dispatcher(StructuredSemanticClassifier(client, action_aware=True))
    first = dispatcher.dispatch(DispatchRequest(raw_text=TEXT))
    assert first.route.value == "EXPERT_EVIDENCE_QA"
    assert dispatcher.dispatch(DispatchRequest(raw_text=TEXT)) == first
    assert len(transport.calls) == 1
    assert caller.control.budget(caller.task_id).pending is None
    assert len(caller.control.budget(caller.task_id).settlements) == 1
    binding = client.bindings["requested_action_classification"]
    receipt = caller.providers.load(task_id=caller.task_id, call_id=binding["call_id"])
    assert receipt.receipt.prompt_version == "requested_action.v1"
    assert receipt.request["input_payload"] == guard.request
    with pytest.raises(ValueError, match="No researcher-confirmed"):
        caller.control.confirmed_boundary(caller.task_id)


def test_modified_action_request_fails_before_transport(tmp_path):
    caller, transport, guard = setup(tmp_path)
    request = deepcopy(guard.request)
    request["raw_text"] = "changed"
    with pytest.raises(ValueError, match="exact envelope"):
        caller.execute("requested_action_classification", request)
    assert not transport.calls and not caller.control.model_calls(caller.task_id)
    leaked = guard.request
    leaked["raw_text"] = "changed"
    assert guard.request["raw_text"] == TEXT


def test_old_preparation_envelope_does_not_authorize_action(tmp_path):
    from tests.unit.test_subscription_preparation import prepared

    caller, transport = prepared(tmp_path)
    with pytest.raises(ValueError):
        caller.execute("requested_action_classification", {})
    assert not transport.calls
