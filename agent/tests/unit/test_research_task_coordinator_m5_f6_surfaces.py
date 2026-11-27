from __future__ import annotations

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pca_research_agent import mcp_server
from pca_research_agent.cli import main
from pca_research_agent.coordinator import ResearchTaskControlStore
from pca_research_agent.coordinator.task_completion_actions import (
    HISTORICAL_COORDINATOR_CONTRACT_VERSION,
    M5_COORDINATOR_CONTRACT_VERSION,
)
from pca_research_agent.host_bridge import CodexHostBridge
from tests.unit.test_research_task_coordinator_m5_f2 import (
    PROPOSER,
    TASK_ID,
    _coordinator,
    _proposal_result,
    _stage_receipt,
)

REQUEST = "全面研究 AR 在前列腺癌中的机制并分析数据"


def test_host_start_explicitly_opts_into_m5_without_changing_historical_default(
    tmp_path: Path,
) -> None:
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    bridge.start_research_task("historical-task", REQUEST)
    bridge.start_research_task(
        "m5-task",
        REQUEST,
        coordinator_contract_version=M5_COORDINATOR_CONTRACT_VERSION,
    )

    store = ResearchTaskControlStore(tmp_path)
    with store.read_state("historical-task") as historical:
        assert (
            historical.session.coordinator_contract_version
            == HISTORICAL_COORDINATOR_CONTRACT_VERSION
        )
    with store.read_state("m5-task") as m5:
        assert m5.session.coordinator_contract_version == M5_COORDINATOR_CONTRACT_VERSION


def test_cli_start_passes_explicit_m5_contract_to_host(tmp_path: Path) -> None:
    with patch("pca_research_agent.cli.CodexHostBridge") as bridge:
        bridge.return_value.start_research_task.return_value = {"status": "READY"}
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(
                [
                    "start-research-task",
                    "--task-id",
                    "cli-m5",
                    "--text",
                    REQUEST,
                    "--coordinator-contract-version",
                    M5_COORDINATOR_CONTRACT_VERSION,
                    "--runs-root",
                    str(tmp_path),
                    "--compact",
                ]
            )

    assert exit_code == 0
    assert json.loads(output.getvalue()) == {"status": "READY"}
    assert (
        bridge.return_value.start_research_task.call_args.kwargs["coordinator_contract_version"]
        == M5_COORDINATOR_CONTRACT_VERSION
    )


def test_cli_advance_routes_m5_researcher_decision_only_to_matching_action(
    tmp_path: Path,
) -> None:
    decision = {"action": "APPROVE", "researcher_id": "researcher-test"}
    decision_path = tmp_path / "decision.json"
    decision_path.write_text(json.dumps(decision))
    with patch("pca_research_agent.cli.CodexHostBridge") as bridge:
        bridge.return_value.advance_research_task.return_value = {"status": "ADVANCED"}
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(
                [
                    "advance-research-task",
                    "--task-id",
                    "cli-m5-decision",
                    "--expected-control-revision",
                    "7",
                    "--action",
                    "DECIDE_REPORT_RESULT",
                    "--researcher-decision-file",
                    str(decision_path),
                    "--runs-root",
                    str(tmp_path),
                    "--compact",
                ]
            )

    assert exit_code == 0
    call = bridge.return_value.advance_research_task.call_args
    assert call.args == ("cli-m5-decision", 7, "DECIDE_REPORT_RESULT")
    assert call.kwargs["researcher_decision"] == decision
    assert call.kwargs["provider_config"] is None


def test_cli_rejects_missing_decision_and_generic_m5_model_execution(tmp_path: Path) -> None:
    for action, message in (
        ("SELECT_COVERAGE_EPOCH", "--researcher-decision-file is required"),
        (
            "SUBMIT_REPORT_PROPOSAL",
            "M5 model actions require the Host prepare/adopt lifecycle",
        ),
    ):
        errors = StringIO()
        with (
            patch("pca_research_agent.cli.CodexHostBridge") as bridge,
            redirect_stderr(errors),
        ):
            exit_code = main(
                [
                    "advance-research-task",
                    "--task-id",
                    "cli-m5-reject",
                    "--expected-control-revision",
                    "3",
                    "--action",
                    action,
                    "--runs-root",
                    str(tmp_path),
                ]
            )
        assert exit_code == 2
        assert message in errors.getvalue()
        bridge.return_value.advance_research_task.assert_not_called()


def test_host_and_mcp_forward_m5_structured_result_and_generic_advance(
    tmp_path: Path,
) -> None:
    structured_result = {"schema_version": "1.0.0", "proposal": {"scope": "bounded"}}
    receipts = [{"stage_name": "proposal", "receipt_sha256": "a" * 64}]
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    with patch.object(bridge, "_research_task_coordinator") as coordinator:
        coordinator.return_value.adopt_research_task_model_action_result.return_value = {
            "status": "ADOPTED"
        }
        result = bridge.adopt_research_task_model_action_result(
            "host-m5-adopt",
            9,
            "SUBMIT_REPORT_PROPOSAL",
            "b" * 64,
            "",
            receipts,
            structured_result,
        )
    assert result == {"status": "ADOPTED"}
    assert (
        coordinator.return_value.adopt_research_task_model_action_result.call_args.kwargs[
            "structured_result"
        ]
        == structured_result
    )

    with patch.object(mcp_server, "bridge", autospec=True) as mcp_bridge:
        mcp_bridge.advance_research_task.return_value = {"status": "ADVANCED"}
        advanced = mcp_server.advance_research_task(
            "mcp-m5",
            4,
            "CAPTURE_REPORT_WRITING_INPUTS",
        )
        mcp_bridge.adopt_research_task_model_action_result.return_value = {"status": "ADOPTED"}
        adopted = mcp_server.adopt_research_task_model_action_result(
            "mcp-m5",
            5,
            "SUBMIT_REPORT_PROPOSAL",
            "c" * 64,
            "",
            receipts,
            structured_result,
        )

    assert advanced == {"status": "ADVANCED"}
    assert adopted == {"status": "ADOPTED"}
    assert mcp_bridge.advance_research_task.call_args.args[:3] == (
        "mcp-m5",
        4,
        "CAPTURE_REPORT_WRITING_INPUTS",
    )
    assert mcp_bridge.adopt_research_task_model_action_result.call_args.args[-1] == (
        structured_result
    )
    assert "advance_research_task" in mcp_server.mcp._tool_manager._tools


def test_host_surface_delegates_to_one_real_m5_runtime_and_model_adoption(
    tmp_path: Path,
) -> None:
    coordinator, _ = _coordinator(tmp_path)
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    with patch.object(bridge, "_research_task_coordinator", return_value=coordinator):
        initial = bridge.research_task_state(TASK_ID)
        after_authoring = bridge.advance_research_task(
            TASK_ID,
            initial["control_revision"],
            "PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING",
        )
        prepared = bridge.prepare_research_task_model_action(
            TASK_ID,
            after_authoring["control_revision"],
            "SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL",
            PROPOSER,
        )
        result = _proposal_result(prepared)
        adopted = bridge.adopt_research_task_model_action_result(
            TASK_ID,
            prepared["control_revision"],
            "SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL",
            prepared["action_key_sha256"],
            "",
            _stage_receipt(
                prepared,
                result=result,
                executor=PROPOSER,
                session_digit="d",
                independence="NOT_APPLICABLE",
            ),
            result,
        )

    assert adopted["next_action"] == "PREPARE_DELIVERY_SCOPE_REVIEW"
