from __future__ import annotations

import json
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from pca_research_agent.cli import main
from pca_research_agent.host_bridge import CodexHostBridge

REQUEST = "全面研究 AR 在前列腺癌中的机制并分析数据"


def test_host_starts_and_reloads_one_task_control_session(tmp_path: Path) -> None:
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)

    started = bridge.start_research_task("host-task", REQUEST)
    reloaded = bridge.research_task_state("host-task")

    assert started == reloaded
    assert started["status"] == "READY_FOR_DECOMPOSITION"
    assert started["control_revision"] == 1
    assert started["next_action"] == "DECOMPOSE"


def test_cli_start_and_state_share_the_same_durable_record(tmp_path: Path) -> None:
    start_output = StringIO()
    with redirect_stdout(start_output):
        start_code = main(
            [
                "start-research-task",
                "--task-id",
                "cli-task",
                "--text",
                REQUEST,
                "--runs-root",
                str(tmp_path),
                "--compact",
            ]
        )
    state_output = StringIO()
    with redirect_stdout(state_output):
        state_code = main(
            [
                "research-task-state",
                "--task-id",
                "cli-task",
                "--runs-root",
                str(tmp_path),
                "--compact",
            ]
        )

    assert start_code == state_code == 0
    assert json.loads(start_output.getvalue()) == json.loads(state_output.getvalue())


def test_cli_start_passes_custom_playbook_registry_to_host(tmp_path: Path) -> None:
    expected = {"status": "READY_FOR_DECOMPOSITION"}
    registry_path = tmp_path / "playbooks"
    with patch("pca_research_agent.cli.CodexHostBridge") as bridge:
        bridge.return_value.start_research_task.return_value = expected
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(
                [
                    "start-research-task",
                    "--task-id",
                    "cli-custom-registry",
                    "--text",
                    REQUEST,
                    "--runs-root",
                    str(tmp_path),
                    "--registry-path",
                    str(registry_path),
                    "--compact",
                ]
            )

    assert exit_code == 0
    assert json.loads(output.getvalue()) == expected
    assert bridge.call_args.kwargs["registry_path"] == registry_path


def test_cli_start_and_state_close_empty_registry_without_traceback(
    tmp_path: Path,
) -> None:
    empty_registry = tmp_path / "empty-playbooks"
    empty_registry.mkdir()

    for command in ("start-research-task", "research-task-state"):
        arguments = [
            command,
            "--task-id",
            "cli-empty-registry",
            "--runs-root",
            str(tmp_path / "runs"),
            "--registry-path",
            str(empty_registry),
            "--compact",
        ]
        if command == "start-research-task":
            arguments.extend(("--text", REQUEST))
        output = StringIO()
        errors = StringIO()

        with redirect_stdout(output), redirect_stderr(errors):
            exit_code = main(arguments)

        assert exit_code == 1
        assert output.getvalue() == ""
        assert "contains no JSON entries" in errors.getvalue()
        assert "Traceback" not in errors.getvalue()


def test_cli_advance_routes_exact_revision_action_and_provider_config(
    tmp_path: Path,
) -> None:
    expected = {
        "status": "RECOVERY_REQUIRED",
        "control_revision": 2,
    }
    with patch("pca_research_agent.cli.CodexHostBridge") as bridge:
        bridge.return_value.advance_research_task.return_value = expected
        output = StringIO()
        with redirect_stdout(output):
            exit_code = main(
                [
                    "advance-research-task",
                    "--task-id",
                    "cli-advance",
                    "--expected-control-revision",
                    "1",
                    "--action",
                    "DECOMPOSE",
                    "--runs-root",
                    str(tmp_path),
                    "--openai-model",
                    "gpt-test",
                    "--openai-reasoning-effort",
                    "high",
                    "--openai-max-output-tokens",
                    "4096",
                    "--compact",
                ]
            )

    assert exit_code == 0
    assert json.loads(output.getvalue()) == expected
    call = bridge.return_value.advance_research_task.call_args
    assert call.args == ("cli-advance", 1, "DECOMPOSE")
    config = call.kwargs["provider_config"]
    assert config.model == "gpt-test"
    assert config.reasoning_effort == "high"
    assert config.max_output_tokens == 4096
    assert call.kwargs["researcher_decision"] is None
