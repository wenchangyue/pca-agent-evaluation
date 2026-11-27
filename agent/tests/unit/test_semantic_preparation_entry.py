"""Production wiring with synthetic transport, never subscription or API access."""
import json
from copy import deepcopy

import pytest

from pca_research_agent.coordinator import semantic_preparation_entry as entry
from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from tests.unit.test_strict_preparation import TEXT, GraphClient, candidate
from tests.unit.test_subscription_native import raw_result
from tests.unit.test_subscription_preparation import symbols as reference_fixture

pytestmark = pytest.mark.usefixtures("fixed_production_profile_clock")

symbols = reference_fixture


@pytest.mark.parametrize("reason,expected", [
    ("ValidationError", "BLOCKED_BY_MODEL_OUTPUT"),
    ("TimeoutError", "BLOCKED_BY_SUBSCRIPTION_TRANSPORT"),
])
def test_failed_preparation_is_blocked_without_candidate_or_retry(tmp_path, symbols, monkeypatch, reason, expected):
    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
    from pca_research_agent.providers.codex_subscription import SubscriptionTransportError

    calls = []
    class FailedTransport:
        def __init__(self, *args, **kwargs):
            pass

        def execute(self, request):
            calls.append(request)
            raise SubscriptionTransportError(b'private-untrusted-output', exit_code=0, reason=reason)

    monkeypatch.setattr(entry.shutil, "which", lambda _: "/synthetic/codex")
    monkeypatch.setattr(entry, "subscription_readiness", lambda _: {})
    monkeypatch.setattr(entry, "CodexSubscriptionTransport", FailedTransport)
    packet = entry.prepare_semantic_request(TEXT, symbols=symbols, cost_ceiling_usd=100)
    arguments = {"packet": packet, "expected_sha256": packet_sha256(packet),
                 "operator_id": "synthetic", "runs_root": tmp_path / "runs", "symbols": symbols}
    result = entry.execute_semantic_request(**arguments)
    assert result["status"] == expected and len(calls) == 1
    assert not result["automatic_retry"] and not result["research_task_completed"]
    assert "candidate" not in result and "recorded_preparation" not in result
    assert 'private-untrusted-output' not in json.dumps(result)
    control = TaskBudgetControlStore(tmp_path / "runs")
    task = packet["model_envelope"]["task_id"]
    assert control.budget(task).pending is not None
    assert control.model_calls(task)[0]["settlement"] is None
    assert list((tmp_path / "runs" / task).rglob('subscription_transport_diagnostic_*.json'))
    assert not list((tmp_path / "runs" / task).rglob('recorded_preparation_*.json'))
    with pytest.raises((ValueError, OSError)):
        entry.execute_semantic_request(**arguments)
    assert len(calls) == 1


@pytest.fixture
def fake_transport(monkeypatch):
    calls = []
    class Transport:
        def __init__(self, config, *, workspace):
            assert config.max_task_calls == 2 and config.max_retries == 0

        def execute(self, request):
            calls.append(deepcopy(request))
            output = (candidate() if request["operation"] == "research_intent_extraction"
                      else GraphClient().compose_question_graph(request["input_payload"]))
            return raw_result(output, len(calls))
    monkeypatch.setattr(entry.shutil, "which", lambda _: "/synthetic/codex")
    monkeypatch.setattr(entry, "subscription_readiness", lambda _: {})
    monkeypatch.setattr(entry, "CodexSubscriptionTransport", Transport)
    return calls


@pytest.mark.parametrize("profile", [None, "clinical_abstract_context_v1"])
def test_entry_runs_two_source_bound_stages_and_reuses(tmp_path, symbols, fake_transport, profile):
    from pca_research_agent.coordinator.semantic_confirmation import recorded_semantic_draft

    packet = entry.prepare_semantic_request(TEXT, symbols=symbols, cost_ceiling_usd=100,
                                           preparation_profile=profile)
    arguments = {"packet": packet, "expected_sha256": packet_sha256(packet),
                 "operator_id": "synthetic-operator", "runs_root": tmp_path / "runs", "symbols": symbols}
    result = entry.execute_semantic_request(**arguments)
    assert result["status"] == "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING"
    assert not result["research_execution_authorized"] and len(fake_transport) == 2
    assert entry.execute_semantic_request(**arguments) == result and len(fake_transport) == 2
    draft = recorded_semantic_draft(runs_root=tmp_path / "runs",
        preparation=result["recorded_preparation"], symbols=symbols, cost_ceiling_usd=100,
        max_attempts=1)
    assert draft["status"] == "AWAITING_TASK_BOUNDARY_CONFIRMATION"
    assert draft["research_question_graph"] == json.loads(json.dumps(
        result["candidate"]["research_question_graph"]))
    assert len(fake_transport) == 2


def test_profile_switch_cannot_rewrite_recorded_preparation(tmp_path, symbols, fake_transport):
    from pca_research_agent.coordinator.semantic_confirmation import recorded_semantic_draft

    packet = entry.prepare_semantic_request(TEXT, symbols=symbols, cost_ceiling_usd=100,
                                           preparation_profile="clinical_abstract_context_v1")
    result = entry.execute_semantic_request(packet=packet, expected_sha256=packet_sha256(packet),
        operator_id="synthetic", runs_root=tmp_path / "runs", symbols=symbols)
    changed = deepcopy(result["recorded_preparation"])
    changed["scope"].pop("preparation_profile")
    changed["scope"]["schema_version"] = "1.1.0"
    with pytest.raises(ValueError, match="pinned native envelope"):
        recorded_semantic_draft(runs_root=tmp_path / "runs", preparation=changed,
                               symbols=symbols, cost_ceiling_usd=100, max_attempts=1)
    assert len(fake_transport) == 2


def test_analysis_scope_stop_has_no_replayable_preparation(tmp_path, symbols, fake_transport):
    text = "请下载 TCGA-PRAD 数据，分析 PTEN 表达与前列腺癌预后的关系。"
    packet = entry.prepare_semantic_request(text, symbols=symbols, cost_ceiling_usd=100)
    result = entry.execute_semantic_request(packet=packet, expected_sha256=packet_sha256(packet),
        operator_id="synthetic", runs_root=tmp_path / "runs", symbols=symbols)
    assert result["status"] == "V01_SCOPE_REVIEW_REQUIRED"
    assert "recorded_preparation" not in result and not fake_transport
    assert not list((tmp_path / "runs").rglob("recorded_preparation_*.json"))


@pytest.mark.parametrize("profile", ["clinical_abstract_applicability_v2", "clinical_abstract_applicability_v3",
                                     "clinical_abstract_neutral_v4"])
def test_applicability_profile_native_entry_and_receipt_replay(tmp_path, symbols, fake_transport, monkeypatch, profile):
    import sys

    payload = candidate()
    payload["question_types"].append("genomic")
    payload["context"]["species_model"] = {
        "values": ["人类患者"], "status": "INFERRED", "evidence": ["前列腺癌"]}
    monkeypatch.setattr(sys.modules[__name__], "candidate", lambda: deepcopy(payload))
    test_entry_runs_two_source_bound_stages_and_reuses(
        tmp_path, symbols, fake_transport, profile)
    graph_request = fake_transport[1]["input_payload"]
    assert not {"biomarker_or_outcome__intended_use", "single_gene_or_protein__identity_cross_species"} & {
        n["node_id"] for n in graph_request["candidate_nodes"]}
    assert len(graph_request["projection_record"]["omitted_template_nodes"]) == 2


@pytest.mark.parametrize("change", ["hash", "scope", "limits", "model"])
def test_modified_entry_packet_cannot_call_transport(tmp_path, symbols, fake_transport, change):
    packet = entry.prepare_semantic_request(TEXT, symbols=symbols, cost_ceiling_usd=100)
    expected = packet_sha256(packet)
    if change == "hash":
        expected = "a" * 64
    elif change == "scope":
        packet["scope"]["research_execution_authorized"] = True
    elif change == "limits":
        packet["max_calls"] = 24
    else:
        packet["model_envelope"]["model"] = "unauthorized-model"
    if change != "hash":
        expected = packet_sha256(packet)
    with pytest.raises(ValueError):
        entry.execute_semantic_request(packet=packet, expected_sha256=expected,
            operator_id="synthetic", runs_root=tmp_path / "runs", symbols=symbols)
    assert not fake_transport and not (tmp_path / "runs").exists()


def test_scope_mismatch_preserves_settled_intent_without_graph_or_retry(
        tmp_path, symbols, fake_transport, monkeypatch, capsys):
    import sys

    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore

    payload = candidate()
    payload["question_types"].extend(["genomic", "analysis"])
    payload["context"]["species_model"] = {
        "values": ["human"], "status": "INFERRED", "evidence": ["前列腺癌"]}
    original = deepcopy(payload)
    monkeypatch.setattr(sys.modules[__name__], "candidate", lambda: deepcopy(payload))
    packet = entry.prepare_semantic_request(TEXT, symbols=symbols, cost_ceiling_usd=100,
                                           preparation_profile="clinical_abstract_neutral_v4")
    arguments = {"packet": packet, "expected_sha256": packet_sha256(packet),
                 "operator_id": "synthetic", "runs_root": tmp_path / "runs", "symbols": symbols}
    result = entry.execute_semantic_request(**arguments)
    assert result["status"] == "PREPARATION_SCOPE_REVIEW_REQUIRED"
    assert "analysis" in result["research_intent"]["question_types"]
    assert any("unexpected=['analysis']" in issue for issue in result["issues"])
    assert not result["automatic_retry"] and not result["research_execution_authorized"]
    assert not result["research_task_completed"]
    assert "candidate" not in result and "recorded_preparation" not in result
    assert len(fake_transport) == 1 and payload == original
    task = packet["model_envelope"]["task_id"]
    control = TaskBudgetControlStore(tmp_path / "runs")
    assert control.budget(task).pending is None
    assert control.model_calls(task)[0]["settlement"] is not None
    assert not list((tmp_path / "runs" / task).rglob("recorded_preparation_*.json"))
    assert entry.execute_semantic_request(**arguments) == result
    assert len(fake_transport) == 1
    from pca_research_agent.cli import main

    monkeypatch.setattr(entry, "execute_semantic_request", lambda **_: result)
    request_path = tmp_path / "request.json"
    request_path.write_text(json.dumps(packet))
    assert main(["prepare-semantic-research", TEXT, "--hgnc-snapshot",
                 str(tmp_path / "synthetic_symbols.tsv"), "--hgnc-sha256", symbols.sha256,
                 "--execute", "--request-packet", str(request_path),
                 "--confirm-sha256", packet_sha256(packet), "--operator-id", "synthetic",
                 "--runs-root", str(tmp_path / "runs")]) == 2
    assert json.loads(capsys.readouterr().out)["status"] == result["status"]


def test_cli_default_is_offline_and_opt_in_executes(tmp_path, symbols, fake_transport, capsys):
    from pca_research_agent.cli import main

    common = ["prepare-semantic-research", TEXT, "--hgnc-snapshot", str(tmp_path / "synthetic_symbols.tsv"),
              "--hgnc-sha256", symbols.sha256]
    assert main([*common, "--cost-ceiling-usd", "100", "--output-dir", str(tmp_path / "drafts")]) == 0
    draft = json.loads(capsys.readouterr().out)
    assert draft["status"] == "PREPARATION_REQUEST_NOT_EXECUTED" and not fake_transport
    assert main([*common, "--execute", "--request-packet", draft["request_packet_artifact_path"],
                 "--confirm-sha256", draft["request_packet_sha256"], "--operator-id", "synthetic",
                 "--runs-root", str(tmp_path / "runs")]) == 0
    result = json.loads(capsys.readouterr().out)
    assert len(fake_transport) == 2 and not result["research_execution_authorized"]
