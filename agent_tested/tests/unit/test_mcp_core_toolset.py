"""Core MCP navigation uses persisted synthetic native task artifacts."""

import json

import pytest

from pca_research_agent.analysis import recipe_runner
from pca_research_agent.workflow import pca_next_step
from tests.unit.test_native_recipe_execution import successful_runner
from tests.unit.test_recipe_task_path import (
    _declare_local,
    _focused_cohort_inputs,
    _local_confirmation,
)


def _snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_next_step_unknown_and_unsafe_task(tmp_path):
    for task_id in ("missing", "../outside"):
        with pytest.raises(ValueError, match="Unknown task|Invalid task_id"):
            pca_next_step(task_id, tmp_path)


def test_next_step_native_review_and_researcher_flags(tmp_path, monkeypatch):
    # Observe real helper transitions; the observer itself must never write.
    from pca_research_agent.host_bridge import CodexHostBridge

    original_review = CodexHostBridge.finalize_focused_plan_review
    original_confirm = CodexHostBridge.confirm_focused_plan_decision

    def review(bridge, task_id, *args, **kwargs):
        before = _snapshot(tmp_path)
        step = pca_next_step(task_id, tmp_path)
        assert step["next_tool"] == "finalize_focused_plan_review"
        assert step["human_checkpoint"] is False
        assert _snapshot(tmp_path) == before
        return original_review(bridge, task_id, *args, **kwargs)

    def confirm(bridge, task_id, *args, **kwargs):
        step = pca_next_step(task_id, tmp_path)
        assert step["next_tool"] == "confirm_focused_plan_decision"
        assert step["human_checkpoint"] is True
        assert "researcher_decision" in step["required_arguments"]
        return original_confirm(bridge, task_id, *args, **kwargs)

    monkeypatch.setattr(CodexHostBridge, "finalize_focused_plan_review", review)
    monkeypatch.setattr(CodexHostBridge, "confirm_focused_plan_decision", confirm)
    _, call = _focused_cohort_inputs(tmp_path)
    step = pca_next_step(call["task_id"], tmp_path)
    assert step["completion"] == "unknown"
    assert step["next_tool"] == "prepare_task_analysis_inputs"
    local = next(s for s in step["after_success"] if s["next_tool"] == "confirm_local_data_use")
    assert local["human_checkpoint"] is True
    assert "researcher_id" in local["required_arguments"]
    assert "not an idempotent" in local["note"]


def test_next_step_local_confirmation_result_and_report(tmp_path, monkeypatch):
    bridge, call = _focused_cohort_inputs(tmp_path)
    _declare_local(call)
    bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    before = _snapshot(tmp_path)
    step = pca_next_step(call["task_id"], tmp_path)
    assert step["stage"] == "LOCAL_DECLARATION_RECORDED"
    assert step["next_tool"] == "execute_task_recipe"
    assert step["human_checkpoint"] is False
    assert _snapshot(tmp_path) == before
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", successful_runner)
    assert bridge.execute_task_recipe(**call)["status"] == "SCIENTIFIC_REVIEW_REQUIRED"
    before = _snapshot(tmp_path)
    step = pca_next_step(call["task_id"], tmp_path)
    assert step["stage"] == "RESULT_RECORDED"
    assert "confirm_local_data_use" in step["completed_steps"]
    assert step["next_tool"] == "summarize_recipe_result"
    assert step["after_success"]["next_tool"] == "render_recipe_report"
    assert _snapshot(tmp_path) == before
    # The navigator detects file presence, never asserts scientific validation.
    report = tmp_path / call["task_id"] / "REPORT.html"
    report.write_text("<html>Synthetic report-presence fixture</html>")
    step = pca_next_step(call["task_id"], tmp_path)
    assert step["stage"] == "REPORT_PRESENT"
    assert step["report_path"] == str(report)
    assert step["next_tool"] is None
    assert "not" in step["note"]


def test_next_step_public_fetch_and_ambiguous_state(tmp_path):
    _, call = _focused_cohort_inputs(tmp_path)
    task = tmp_path / call["task_id"]
    fetch = task / "public_fetch" / "synthetic"
    fetch.mkdir(parents=True)
    payload = {"plan_id": call["plan_id"], "work_node_id": call["work_node_id"]}
    (fetch / "fetch_manifest.json").write_text(json.dumps(payload))
    step = pca_next_step(call["task_id"], tmp_path)
    assert step["stage"] == "INPUT_PREPARATION_COMPLETION_UNKNOWN"
    assert "fetch_public_recipe_inputs" in step["completed_steps"]
    other = fetch.with_name("second")
    other.mkdir()
    (other / "fetch_manifest.json").write_text(json.dumps(payload))
    step = pca_next_step(call["task_id"], tmp_path)
    assert step["stage"] == "AMBIGUOUS"
    assert step["next_tool"] is None


@pytest.mark.parametrize("toolset", ["core", "governed", "full"])
def test_core_toolset_and_prompt_over_stdio(tmp_path, toolset):
    import asyncio
    import os
    import sys

    from mcp.client.stdio import stdio_client

    from mcp import ClientSession, StdioServerParameters
    from pca_research_agent.mcp_server import CORE_TOOL_NAMES, GOVERNED_TOOL_NAMES, _workflow_text

    governed = {
        "research_task_intake", "research_task_plan", "propose_focused_plan",
        "finalize_focused_plan_review", "confirm_focused_plan_decision",
        "get_focused_plan_compilation", "fetch_public_recipe_inputs",
        "prepare_task_analysis_inputs", "confirm_local_data_use", "execute_task_recipe",
        "summarize_recipe_result", "render_recipe_report", "pca_next_step", "pca_workflow_guide", "pca_skills", "pca_check_independence",
        "pca_lookup",
    }
    core = {
        "pca_workflow_guide", "pca_find_data", "pca_run_analysis", "pca_skills", "pca_check_independence",
        "pca_lookup", "pca_check_deliverable", "render_recipe_report", "summarize_recipe_result",
    }
    assert CORE_TOOL_NAMES == core
    assert GOVERNED_TOOL_NAMES == governed
    expected = core if toolset == "core" else governed

    async def check():
        server = StdioServerParameters(
            command=sys.executable, args=["-m", "pca_research_agent.mcp_server"],
            env={**os.environ, "PCA_MCP_TOOLSET": toolset, "PCA_RUNS_ROOT": str(tmp_path),
                 "PCA_UPSTREAM_ASSESSMENTS": str(tmp_path / "missing-pins.json")},
        )
        async with stdio_client(server) as streams, ClientSession(*streams) as session:
            initialized = await session.initialize()
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            if toolset == "full":
                assert core | governed <= names
                assert len(names) == 213
            else:
                assert names == expected
            skills = await session.call_tool("pca_skills", {})
            assert not skills.isError
            index = json.loads(skills.content[0].text)
            assert len(index["matches"]) >= 70
            unknown = await session.call_tool("pca_skills", {"name": "missing-skill"})
            assert unknown.isError and "Unknown skill name" in unknown.content[0].text
            prompts = await session.list_prompts()
            assert "prostate_research_task" in {prompt.name for prompt in prompts.prompts}
            guide = await session.call_tool("pca_workflow_guide", {})
            assert not guide.isError
            text = next(block.text for block in guide.content if hasattr(block, "text"))
            prompt = await session.get_prompt("prostate_research_task")
            assert text == prompt.messages[0].content.text == _workflow_text()
            if toolset == "core":
                assert initialized.instructions == text
            assert len(text.split()) <= 700  # D-279 route and boundaries (was 600)
            assert all(name in text for name in core)
            assert "ASSOCIATION_ONLY" in text
            if toolset != "governed":
                catalog = await session.call_tool("pca_find_data", {})
                assert not catalog.isError
                payload = json.loads(next(block.text for block in catalog.content if hasattr(block, "text")))
                assert payload["status"] == "NO_MATCH"
                assert payload["datasets"] == payload["alternatives"] == []
                refused = await session.call_tool("pca_run_analysis", {
                    "question": "Analyze TCGA-PRAD", "dataset_id": "cbioportal:prad_tcga_pan_can_atlas_2018",
                    "method": "survival_cox", "parameters": {},
                })
                assert not refused.isError
                payload = json.loads(next(block.text for block in refused.content if hasattr(block, "text")))
                assert payload["error"] == "RESEARCHER_APPROVAL_REQUIRED: researcher_id, statement"
                assert payload["stage"] == "approval" and payload["hint"]
            if toolset != "core":
                missing = await session.call_tool("pca_next_step", {"task_id": "missing"})
                assert missing.isError
    asyncio.run(check())
    assert list(tmp_path.iterdir()) == []


def test_bad_toolset_refuses_startup(tmp_path):
    import os
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pca_research_agent.mcp_server"],
        env={**os.environ, "PCA_MCP_TOOLSET": "unknown", "PCA_RUNS_ROOT": str(tmp_path)},
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode != 0
    assert "PCA_MCP_TOOLSET must be 'full', 'core', or 'governed'" in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_assessment_config_override_fails_closed(tmp_path, monkeypatch):
    from pca_research_agent.analysis import public_admission

    monkeypatch.setenv("PCA_UPSTREAM_ASSESSMENTS", str(tmp_path / "missing.json"))
    with pytest.raises(ValueError, match="PCA_UPSTREAM_ASSESSMENTS"):
        public_admission.trusted_assessment(public_admission.DATASET_ID, "survival_cox")


def test_assessment_config_override_uses_pinned_evidence(tmp_path, monkeypatch):
    from pca_research_agent.analysis import public_admission
    from tests.unit.test_public_admission import pinned

    fixture = pinned.__wrapped__(tmp_path, monkeypatch)
    monkeypatch.setenv("PCA_UPSTREAM_ASSESSMENTS", str(fixture["config"]))
    monkeypatch.setattr(public_admission, "CONFIG_PATH", tmp_path / "unused-default.json")
    assessment = public_admission.trusted_assessment(public_admission.DATASET_ID, "survival_cox")
    assert assessment.samples == tuple(fixture["samples"])


def test_core_contract_errors_are_actionable_and_do_not_write(tmp_path, monkeypatch):
    from pca_research_agent import mcp_server
    from pca_research_agent.host_bridge import CodexHostBridge, FocusedPlanHostBridgeError

    original_propose = CodexHostBridge.propose_focused_plan
    original_review = CodexHostBridge.finalize_focused_plan_review
    original_confirm = CodexHostBridge.confirm_focused_plan_decision
    checked = set()

    def propose(bridge, task_id, bundle_id, selections, *args, **kwargs):
        monkeypatch.setattr(mcp_server, "bridge", ToolBridge(bridge))
        malformed = [{**selections[0], "notes": "SECRET_VALUE"}]
        del malformed[0]["focus_reason"]
        before = _snapshot(tmp_path)
        with pytest.raises(FocusedPlanHostBridgeError) as error:
            mcp_server.propose_focused_plan(task_id, bundle_id, malformed, *args, **kwargs)
        message = str(error.value)
        assert "missing keys: ['focus_reason']" in message
        assert "unexpected keys: ['notes']" in message
        assert "Required keys:" in message
        assert "SECRET_VALUE" not in message
        assert _snapshot(tmp_path) == before
        checked.add("propose")
        return original_propose(bridge, task_id, bundle_id, selections, *args, **kwargs)

    def review(bridge, task_id, candidate_id, scientific_review):
        before = _snapshot(tmp_path)
        with pytest.raises(FocusedPlanHostBridgeError) as error:
            mcp_server.finalize_focused_plan_review(
                task_id, candidate_id, {**scientific_review, "overall_recommendation": "SECRET_VALUE"},
            )
        message = str(error.value)
        assert "overall_recommendation" in message
        assert all(value in message for value in ("APPROVE", "REVISE", "NEEDS_CLARIFICATION"))
        assert "SECRET_VALUE" not in message
        assert _snapshot(tmp_path) == before
        checked.add("review")
        return original_review(bridge, task_id, candidate_id, scientific_review)

    def confirm(bridge, task_id, candidate_id, receipt_id, researcher_decision):
        # The pilot used these two aliases instead of the exact decision contract keys.
        malformed = dict(researcher_decision)
        malformed["notes"] = malformed.pop("decision_reason")
        malformed["experimental_approvals"] = malformed.pop("approved_experimental_capabilities")
        before = _snapshot(tmp_path)
        with pytest.raises(FocusedPlanHostBridgeError) as error:
            mcp_server.confirm_focused_plan_decision(task_id, candidate_id, receipt_id, malformed)
        message = str(error.value)
        assert "missing keys: ['approved_experimental_capabilities', 'decision_reason']" in message
        assert "unexpected keys: ['experimental_approvals', 'notes']" in message
        assert f"Required keys: {sorted(researcher_decision)}" in message
        assert "action allowed values: [APPROVE_FOCUSED_EXECUTION]" in message
        assert _snapshot(tmp_path) == before
        checked.add("confirm")
        return original_confirm(bridge, task_id, candidate_id, receipt_id, researcher_decision)

    # Call the original bridge methods from MCP wrappers to avoid the fixture hooks recursing.
    class ToolBridge:
        def __init__(self, bridge):
            self.bridge = bridge

        def propose_focused_plan(self, *args, **kwargs):
            return original_propose(self.bridge, *args, **kwargs)

        def finalize_focused_plan_review(self, *args, **kwargs):
            return original_review(self.bridge, *args, **kwargs)

        def confirm_focused_plan_decision(self, *args, **kwargs):
            return original_confirm(self.bridge, *args, **kwargs)

    monkeypatch.setattr(CodexHostBridge, "propose_focused_plan", propose)
    monkeypatch.setattr(CodexHostBridge, "finalize_focused_plan_review", review)
    monkeypatch.setattr(CodexHostBridge, "confirm_focused_plan_decision", confirm)
    _focused_cohort_inputs(tmp_path)
    assert checked == {"propose", "review", "confirm"}


def test_intake_bad_enum_names_allowed_values_without_echo(monkeypatch, tmp_path):
    from pca_research_agent import mcp_server
    from pca_research_agent.host_bridge import CodexHostBridge

    monkeypatch.setattr(mcp_server, "bridge", CodexHostBridge(e2n_runs_root=tmp_path))
    with pytest.raises(ValueError) as error:
        mcp_server.research_task_intake("Plan prostate cancer research", input_mode="SECRET_VALUE")
    message = str(error.value)
    assert "input_mode allowed values:" in message and "TEXT" in message
    assert "context allowed values:" in message and "RESEARCH_SESSION" in message
    assert "SECRET_VALUE" not in message


def test_guide_requires_verbatim_contract_fields():
    from pca_research_agent.mcp_server import pca_workflow_guide

    assert "Copy the exact `*_contract` objects" in pca_workflow_guide()
    assert "field names verbatim" in pca_workflow_guide()


def test_recipe_parameter_errors_are_actionable_without_values():
    from pca_research_agent.analysis.recipes import prepare_recipe

    with pytest.raises(ValueError) as error:
        prepare_recipe("SECRET_VALUE", {})
    assert "allowed values:" in str(error.value)
    assert "survival_cox" in str(error.value)
    assert "SECRET_VALUE" not in str(error.value)
    with pytest.raises(ValueError) as error:
        prepare_recipe("survival_cox", {"notes": "SECRET_VALUE"})
    assert "unexpected keys: ['notes']" in str(error.value)
    assert "Required keys:" in str(error.value)
    result = prepare_recipe("cohort_selection", {"unit": "SECRET_VALUE"})
    assert result["status"] == "INVALID_PARAMETERS"
    errors = str(result["parameter_errors"])
    assert "allowed values:" in errors
    assert "patient_id" in errors and "sample_id" in errors
    assert "SECRET_VALUE" not in errors
    result = prepare_recipe("survival_cox", {"time": {"content": "SECRET_VALUE"}})
    assert result["status"] == "INVALID_PARAMETERS"
    assert "expected type string" in str(result["parameter_errors"])
    assert "SECRET_VALUE" not in str(result["parameter_errors"])


def test_focused_decision_type_and_action_errors_include_contract():
    from pca_research_agent.host_bridge import _focused_researcher_decision
    from pca_research_agent.planning.focus import FocusedPlanError
    from tests.unit.test_focused_plan_host_cli import _decision

    for key, value, expected in (
        ("action", "SECRET_VALUE", "APPROVE_FOCUSED_EXECUTION"),
        ("researcher_id", [], "non-empty string"),
        ("reviewed_all_node_exclusions", "SECRET_VALUE", "boolean"),
        ("approved_experimental_capabilities", "SECRET_VALUE", "array of non-empty strings"),
    ):
        decision = {**_decision(), key: value}
        with pytest.raises(FocusedPlanError) as error:
            _focused_researcher_decision(decision)
        assert expected in str(error.value)
        assert f"Required keys: {sorted(decision)}" in str(error.value)
        assert "SECRET_VALUE" not in str(error.value)
