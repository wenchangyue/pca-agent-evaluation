"""Three-stage native preparation with synthetic model outputs, no network."""
from copy import deepcopy

import pytest

from pca_research_agent.coordinator import semantic_preparation_entry as entry
from pca_research_agent.coordinator.semantic_confirmation import recorded_semantic_draft
from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from tests.unit.test_strict_preparation import TEXT, GraphClient, candidate
from tests.unit.test_subscription_native import raw_result
from tests.unit.test_subscription_preparation import symbols as reference_fixture

pytestmark = pytest.mark.usefixtures("fixed_production_profile_clock")

symbols = reference_fixture


def test_cli_action_aware_only_prepares_offline_packet(tmp_path, symbols, capsys):
    import json

    from pca_research_agent.cli import main

    assert main(["prepare-semantic-research", TEXT, "--action-aware",
                 "--hgnc-snapshot", str(tmp_path / "synthetic_symbols.tsv"),
                 "--hgnc-sha256", symbols.sha256]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "PREPARATION_REQUEST_NOT_EXECUTED"
    assert result["request_packet"]["max_calls"] == 3
    assert not result["request_packet"]["research_execution_authorized"]


@pytest.mark.parametrize("action,expected_calls", [
    ("LITERATURE", 3), ("ANALYSIS", 1), ("MIXED", 1), ("UNRESOLVED", 1)])
def test_action_controls_preparation_with_shared_native_accounting(
        tmp_path, symbols, monkeypatch, action, expected_calls):
    calls = []

    class Transport:
        def __init__(self, config, **kwargs):
            assert config.max_task_calls == 3 and config.max_retries == 0

        def execute(self, request):
            calls.append(deepcopy(request))
            data = request["input_payload"]
            if request["operation"] == "requested_action_classification":
                output = {k: data[k] for k in ("contract_version", "input_sha256")}
                output.update(requested_action=action, evidence_spans=[data["raw_text"]],
                              confidence=0.9, rationale=["Synthetic action for contract test"])
            elif request["operation"] == "research_intent_extraction":
                output = candidate()
                output["constraints"] = ["DATA_DOWNLOAD_PROHIBITED"]
            else:
                output = GraphClient().compose_question_graph(data)
            return raw_result(output, len(calls))

    monkeypatch.setattr(entry.shutil, "which", lambda _: "/synthetic/codex")
    monkeypatch.setattr(entry, "subscription_readiness", lambda _: {})
    monkeypatch.setattr(entry, "CodexSubscriptionTransport", Transport)
    text = TEXT + " 仅总结 TCGA-PRAD 相关论文，不下载数据。"
    packet = entry.prepare_semantic_request(text, symbols=symbols, cost_ceiling_usd=100,
                                           action_aware=True)
    assert packet["scope"]["schema_version"] == "1.3.0"
    args = {"packet": packet, "expected_sha256": packet_sha256(packet), "operator_id": "synthetic",
            "runs_root": tmp_path / "runs", "symbols": symbols}
    result = entry.execute_semantic_request(**args)
    assert len(calls) == expected_calls and not result["research_execution_authorized"]
    assert entry.execute_semantic_request(**args) == result and len(calls) == expected_calls
    control = TaskBudgetControlStore(tmp_path / "runs")
    task = packet["model_envelope"]["task_id"]
    assert control.budget(task).pending is None
    assert len(control.budget(task).settlements) == expected_calls
    if action == "LITERATURE":
        draft = recorded_semantic_draft(runs_root=tmp_path / "runs",
            preparation=result["recorded_preparation"], symbols=symbols,
            cost_ceiling_usd=100, max_attempts=1)
        assert draft["status"] == "AWAITING_TASK_BOUNDARY_CONFIRMATION"
        assert len(draft["preparation_receipts"]) == 3
        assert not any(draft["permissions"].values())
    else:
        assert "recorded_preparation" not in result
        assert result["status"] == ("DISPATCH_BLOCKED" if action == "UNRESOLVED"
                                    else "V01_SCOPE_REVIEW_REQUIRED")
    assert len(calls) == expected_calls
