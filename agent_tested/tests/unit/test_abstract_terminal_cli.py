"""CLI routing only; source verification is tested by the native workflow suite."""

import json

import pytest

from pca_research_agent.cli import main
from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionWorkflow


def test_cli_routes_final_packet_and_exact_user_file_without_inventing_a_decision(tmp_path, monkeypatch, capsys):
    calls = []

    def prepare(self, **kwargs):
        calls.append(("prepare", kwargs))
        return {"status": "RESEARCHER_FINAL_DECISION_REQUIRED", "research_task_completed": False}

    def decide(self, **kwargs):
        calls.append(("decide", kwargs))
        return {"status": "PARTIAL", "research_task_completed": False}

    monkeypatch.setattr(ResearchTaskTerminalDecisionWorkflow, "prepare_abstract", prepare)
    monkeypatch.setattr(ResearchTaskTerminalDecisionWorkflow, "decide_abstract", decide)
    common = ["--task-id", "fixture-task", "--runs-root", str(tmp_path / "runs")]
    assert main(["prepare-abstract-final-review", *common, "--report-workflow-id", "fixture-report"]) == 0
    assert not json.loads(capsys.readouterr().out)["research_task_completed"]
    assert calls == [("prepare", {"task_id": "fixture-task", "report_workflow_id": "fixture-report"})]
    path = tmp_path / "decision.json"
    value = {"action": "ACCEPT_PARTIAL_AND_CLOSE", "source_packet_sha256": "a" * 64,
             "researcher_id": "synthetic", "confirmed_limits": True, "decision_reason": "Synthetic fixture only"}
    path.write_text(json.dumps(value))
    args = ["decide-abstract-report", *common, "--workflow-id", "fixture-final", "--decision-file", str(path)]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PARTIAL"
    assert calls[-1][1]["researcher_input"] == value
    for content in ("[]", "not json"):
        path.write_text(content)
        assert main(args) == 1
        captured = capsys.readouterr()
        assert not captured.out and "failed" in captured.err
    assert len(calls) == 2


@pytest.mark.parametrize("command", ["prepare-abstract-final-review", "decide-abstract-report"])
def test_final_cli_requires_explicit_identifiers(command):
    with pytest.raises(SystemExit) as error:
        main([command])
    assert error.value.code == 2
