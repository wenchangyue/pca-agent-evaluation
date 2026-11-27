"""Native stage outcomes from synthetic science; not final report approval."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.direction_terminal_audit import verify_task_direction_terminal
from pca_research_agent.coordinator.models import ControlAction
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.evidence.claim_direction import (
    ClaimDirectionWorkflowStore,
    _canonical_json_bytes,
)
from pca_research_agent.evidence.claim_direction_models import ClaimDirectionManifest
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.planning.task_literature_plan import build_task_literature_plan
from pca_research_agent.task_completion.literature_coverage import (
    project_task_literature_coverage,
    task_literature_coverage,
)
from tests.unit.test_scientific_literature_flow import ScientificSDK
from tests.unit.test_task_literature_admission import prepared


def setup_outcome(tmp_path, *, sdk_options=None, **kwargs):
    flow, args, sdk, guard, _ = prepared(tmp_path, **kwargs)
    if sdk_options is not None:
        sdk = ScientificSDK(**sdk_options)
        flow.caller.client = sdk
    plan = build_task_literature_plan(runs_root=flow.root, task_id=flow.caller.task_id,
                                      decomposition_bundle_id=guard.decomposition_bundle_id)
    reference = ResearchPlanStore(flow.root).persist(plan)["artifact"]
    return flow, sdk, plan, reference, flow.run(**args)


def test_native_outcome_binds_idempotently_and_replays_sources(tmp_path, monkeypatch):
    flow, sdk, plan, ref, result = setup_outcome(tmp_path)
    control, task = flow.caller.control, flow.caller.task_id
    initial = task_literature_coverage(runs_root=flow.root, task_id=task, plan_id=plan.plan_id)
    assert initial["status"] == "INCOMPLETE_EXECUTION_ACCOUNTING"
    assert initial["not_recorded_work_node_count"] == 4
    def reject_state_reentry(*args, **kwargs):
        raise AssertionError("Outcome binding recursively reentered read_state")

    with monkeypatch.context() as context:
        context.setattr(TaskBudgetControlStore, "read_state", reject_state_reentry)
        reference = control.bind_literature_outcome(task, plan_artifact=ref, flow_result=result)
    assert control.bind_literature_outcome(task, plan_artifact=ref, flow_result=result) == reference
    resumed = TaskBudgetControlStore(flow.root)
    outcomes = resumed.literature_outcomes(task, plan_id=plan.plan_id)
    assert len(outcomes) == 1 and outcomes[0]["artifact"] == reference
    outcome = outcomes[0]["outcome"]
    assert all(r["status"] == "EXECUTION_RECORDED" for r in outcome["outcomes"])
    assert not outcome["question_answered"] and not outcome["report_authorized"]
    assert len(sdk.calls) == 6
    coverage = task_literature_coverage(runs_root=flow.root, task_id=task, plan_id=plan.plan_id)
    assert coverage["status"] == "ALL_LITERATURE_LANES_ACCOUNTED"
    assert coverage["executed_work_node_count"] == 4
    assert coverage["executed_requested_class_count"] == 2
    assert coverage["original_questions_answered_count"] == 0
    assert not coverage["report_authorized"] and not coverage["task_completion_authorized"]
    with pytest.raises(ValueError, match="Duplicate"):
        project_task_literature_coverage(plan, outcomes * 2)
    broken = deepcopy(list(outcomes))
    broken[0]["outcome"]["outcomes"][0]["status"] = "NOT_EXECUTED_NO_ELIGIBLE_INPUT"
    with pytest.raises(ValueError, match="dependency closure"):
        project_task_literature_coverage(plan, broken)
    with resumed.read_state(task) as state:
        assert all("DECIDE" not in (e.action_type.value if e.action_type else "") for e in state.events)


def test_no_eligible_citations_persist_honest_unexecuted_downstream(tmp_path):
    flow, sdk, plan, ref, result = setup_outcome(tmp_path, all_bad=True)
    flow.caller.control.bind_literature_outcome(flow.caller.task_id, plan_artifact=ref, flow_result=result)
    outcome = flow.caller.control.literature_outcomes(flow.caller.task_id, plan_id=plan.plan_id)[0]["outcome"]
    assert outcome["terminal_reason"] == "NO_ELIGIBLE_CITATIONS" and not sdk.calls
    assert outcome["outcomes"][-1]["status"] == "NOT_EXECUTED_NO_ELIGIBLE_INPUT"
    coverage = task_literature_coverage(runs_root=flow.root, task_id=flow.caller.task_id, plan_id=plan.plan_id)
    assert coverage["executed_work_node_count"] == 2
    assert coverage["not_executed_no_eligible_input_count"] == 2
    assert coverage["executed_requested_class_count"] == 2
    assert coverage["original_questions_answered_count"] == 0


def test_omitted_direction_does_not_create_an_outcome_event(tmp_path):
    flow, _, plan, ref, result = setup_outcome(tmp_path)
    result["directions"] = []
    with pytest.raises(ValueError, match="exactly one direction"):
        flow.caller.control.bind_literature_outcome(flow.caller.task_id, plan_artifact=ref, flow_result=result)
    assert not flow.caller.control.literature_outcomes(flow.caller.task_id, plan_id=plan.plan_id)


def test_outcome_intent_can_recover_without_more_model_calls(tmp_path, monkeypatch):
    flow, sdk, plan, ref, result = setup_outcome(tmp_path)
    control, task = flow.caller.control, flow.caller.task_id
    append = control._append

    def interrupt_binding(state, action, request_ref, **kwargs):
        if action is ControlAction.BIND_TASK_LITERATURE_OUTCOME and kwargs.get("result_ref"):
            raise RuntimeError("simulated interruption before outcome binding")
        return append(state, action, request_ref, **kwargs)

    monkeypatch.setattr(control, "_append", interrupt_binding)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        control.bind_literature_outcome(task, plan_artifact=ref, flow_result=deepcopy(result))
    resumed = TaskBudgetControlStore(flow.root)
    resumed.bind_literature_outcome(task, plan_artifact=ref, flow_result=result)
    assert len(resumed.literature_outcomes(task, plan_id=plan.plan_id)) == 1
    assert len(sdk.calls) == 6


@pytest.mark.parametrize(("options", "excluded_stage", "calls", "executed"), [
    ({"two_claims": True, "block_first_direction": True}, "CLAIM_DIRECTION", 8, 4),
    ({"block_claim": True}, "EXPLICIT_CLAIMS", 4, 3),
])
def test_rejected_claims_stay_visible_without_inflating_execution(tmp_path, options, excluded_stage, calls, executed):
    flow, sdk, plan, ref, result = setup_outcome(tmp_path, sdk_options=options)
    control, task = flow.caller.control, flow.caller.task_id
    control.bind_literature_outcome(task, plan_artifact=ref, flow_result=result)
    outcome = control.literature_outcomes(task, plan_id=plan.plan_id)[0]["outcome"]
    assert sum(r["stage"] == excluded_stage for r in outcome["exclusions"]) == 1
    coverage = task_literature_coverage(runs_root=flow.root, task_id=task, plan_id=plan.plan_id)
    assert coverage["executed_work_node_count"] == executed
    assert coverage["executed_requested_class_count"] == 2 and len(sdk.calls) == calls


def test_changed_scientific_source_invalidates_journaled_outcome(tmp_path):
    flow, sdk, plan, ref, result = setup_outcome(tmp_path)
    control, task = flow.caller.control, flow.caller.task_id
    control.bind_literature_outcome(task, plan_artifact=ref, flow_result=result)
    source = flow.root / result["directions"][0]["stage_artifacts"][0]["relative_path"]
    source.write_bytes(source.read_bytes() + b" ")
    with pytest.raises((ValueError, RuntimeError)):
        control.literature_outcomes(task, plan_id=plan.plan_id)
    assert len(sdk.calls) == 6


@pytest.mark.parametrize(("options", "selector"), [
    ({"relevant": False}, "relevance"), ({"block_claim": True}, "explicit_claims"), ({}, "directions"),
])
def test_preterminal_artifact_cannot_be_bound_as_completed(tmp_path, options, selector):
    flow, sdk, plan, ref, result = setup_outcome(tmp_path, sdk_options=options)
    manifest = result[selector][0] if selector == "directions" else result[selector]
    path = flow.root / manifest["run_event_log_relative_path"]
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:-1]))
    with pytest.raises((ValueError, RuntimeError), match="completion event"):
        flow.caller.control.bind_literature_outcome(flow.caller.task_id, plan_artifact=ref, flow_result=result)
    assert not flow.caller.control.literature_outcomes(flow.caller.task_id, plan_id=plan.plan_id)
    assert len(sdk.calls) == {"relevance": 2, "explicit_claims": 4, "directions": 6}[selector]


def test_direction_terminal_must_reconstruct_reviewed_records(tmp_path):
    flow, _, _, _, result = setup_outcome(tmp_path)
    manifest = ClaimDirectionManifest.from_dict(result["directions"][0])
    forged = replace(manifest, records=(replace(manifest.records[0], review_rationale="Forged rationale."),))
    with pytest.raises(ValueError, match="reconstruct from reviewed"):
        verify_task_direction_terminal(root=flow.root, manifest=forged)


def test_rehashed_direction_manifest_cannot_replace_reviewed_meaning(tmp_path):
    flow, _, plan, ref, result = setup_outcome(tmp_path)
    payload = deepcopy(result["directions"][0])
    index_path = flow.root / payload["artifact_index_relative_path"]
    index = json.loads(index_path.read_text())
    payload["records"][0]["review_rationale"] = "A different, unreviewed interpretation."
    content = _canonical_json_bytes(payload)
    manifest_ref = index["files"][-1]
    (flow.root / manifest_ref["relative_path"]).write_bytes(content)
    manifest_ref["sha256"], manifest_ref["byte_size"] = hashlib.sha256(content).hexdigest(), len(content)
    index_path.write_bytes(_canonical_json_bytes(index))
    # Local file/index hashes alone are consistent; native source reconstruction
    # must independently reject the changed reviewed meaning.
    loaded = ClaimDirectionWorkflowStore(flow.root).load_manifest(
        task_id=flow.caller.task_id, workflow_id=payload["workflow_id"],
        direction_screening_id=payload["direction_screening_id"],
    )
    assert loaded.records[0].review_rationale == payload["records"][0]["review_rationale"]
    with pytest.raises(ValueError, match="reconstruct from reviewed"):
        flow.caller.control.bind_literature_outcome(flow.caller.task_id, plan_artifact=ref, flow_result=result)
    assert not flow.caller.control.literature_outcomes(flow.caller.task_id, plan_id=plan.plan_id)
