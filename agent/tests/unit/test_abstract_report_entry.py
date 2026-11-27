"""Native report owner/CLI preview, without new approvals or task state."""

import hashlib
import json

import pytest

from pca_research_agent.cli import main
from pca_research_agent.reporting.abstract_claim_admission import admit_abstract_direction_claims
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflow,
    ResearchTaskReportWorkflowError,
)
from tests.unit.test_abstract_claim_admission import setup


def inventory(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("quantified", [True, False])
def test_native_owner_and_cli_preview_are_source_bound_and_read_only(tmp_path, monkeypatch, capsys, quantified):
    caller, plan, sdk, network = setup(tmp_path, monkeypatch, quantified=quantified)
    workflow = ResearchTaskReportWorkflow(caller.root)
    kwargs = {"task_id": caller.task_id, "plan_id": plan.plan_id}
    if quantified:
        with pytest.raises(ResearchTaskReportWorkflowError, match="admitted to ClaimLedger"):
            workflow.preview_abstract_report(**kwargs)
    admitted = admit_abstract_direction_claims(runs_root=caller.root, **kwargs)
    before = inventory(caller.root)
    result = workflow.preview_abstract_report(**kwargs)
    assert result["read_only"] and not result["report_authorized"] and not result["research_task_completed"]
    assert result["status"] == ("ABSTRACT_REPORT_AWAITING_REVIEW" if quantified else "NO_REPORT")
    argv = ["preview-abstract-report", "--task-id", caller.task_id, "--plan-id", plan.plan_id,
            "--runs-root", str(caller.root)]
    assert main([*argv, "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out) == result
    assert main(argv) == 0
    assert capsys.readouterr().out == result["markdown"]
    assert inventory(caller.root) == before
    assert len(network.calls) == 3 and len(sdk.calls) == 8
    source = caller.root / result["view"]["coverage"]["outcome_sources"][0]["artifact"]["relative_path"]
    original = source.read_bytes()
    source.write_bytes(original + b" ")
    assert main(argv) == 1
    failure = capsys.readouterr()
    assert not failure.out and "preview failed" in failure.err
    source.write_bytes(original)
    assert admitted["report_authorized"] is False
