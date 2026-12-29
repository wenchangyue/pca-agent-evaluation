"""Native plan/source/file checks; synthetic plan is not production registration."""
import json
from dataclasses import replace
from unittest.mock import Mock

import pytest

from pca_research_agent.analysis.dataset_passport import (
    DatasetAdmissionBlocked,
    require_native_recipe_admission,
)
from pca_research_agent.planning.store import ResearchPlanStore
from tests.unit import test_task_analysis_inputs as input_fixtures
from tests.unit.test_plan_execution_runtime import _plan


@pytest.fixture
def prepared(tmp_path):
    return input_fixtures.prepared.__wrapped__(tmp_path)


def native(prepared, root):
    bridge, call, source = prepared
    record = bridge.prepare_task_analysis_inputs(**call)["record"]
    plan = _plan(call["task_id"], two_nodes=False)
    node = replace(plan.nodes[0], question_node_id=call["question_node_id"],
                   capability_class="dataset_discovery")
    plan = replace(plan, graph_id=call["expected_graph_id"], review_id=record["review_id"], nodes=(node,))
    ResearchPlanStore(root).persist(plan)
    args = {k: call[k] for k in ("task_id", "decomposition_bundle_id", "method", "parameters", "inputs")}
    args.update(runs_root=root, plan_id=plan.plan_id, work_node_id=node.work_node_id,
                statistical_unit="PATIENT")
    return args, source


def test_real_native_sources_reach_missing_component_block(prepared, tmp_path):
    args, _ = native(prepared, tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(DatasetAdmissionBlocked) as error:
        require_native_recipe_admission(**args)
    assert len(error.value.assessment["blockers"]) == 5
    assert error.value.assessment["binding"]["plan_id"] == args["plan_id"]
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["file", "node", "method", "bundle"])
def test_native_mismatches_never_reach_component_assessment(prepared, tmp_path, fault):
    args, source = native(prepared, tmp_path)
    if fault == "file":
        source.write_text("changed")
    elif fault == "node":
        args["work_node_id"] = "wrong"
    elif fault == "bundle":
        args["decomposition_bundle_id"] = "wrong"
    else:
        args["method"] = "survival_cox"
    with pytest.raises((ValueError, RuntimeError)) as error:
        require_native_recipe_admission(**args)
    assert not isinstance(error.value, DatasetAdmissionBlocked)


@pytest.mark.parametrize("field", [
    "source_decomposition_bundle_id", "source_graph_id", "focused_graph_id",
    "focused_review_id", "missing_compilation",
])
def test_invalid_focused_compilation_rejects_without_writes(tmp_path, monkeypatch, field):
    from pca_research_agent.analysis import dataset_passport, recipe_runner
    from tests.unit.test_recipe_task_path import _focused_cohort_inputs

    bridge, call = _focused_cohort_inputs(tmp_path)
    focus_root = tmp_path / call["task_id"] / "focused_plans"
    if field == "missing_compilation":
        focus_root.rename(tmp_path / "removed_compilations")
    else:
        manifest_path, = focus_root.glob("*/focused_plan_compilation_manifest.json")
        manifest = json.loads(manifest_path.read_text())
        # Preserve the identifier's format while changing the persisted identity.
        original = manifest[field]
        manifest[field] = original[:-1] + ("0" if original[-1] != "0" else "1")
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        )
    assessment = Mock(side_effect=AssertionError("Invalid sources must not reach admission"))
    runner = Mock(side_effect=AssertionError("Invalid sources must not run the kernel"))
    monkeypatch.setattr(dataset_passport, "assess_dataset_admission", assessment)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    before = input_fixtures.snapshot(tmp_path)
    with pytest.raises(ValueError) as error:
        require_native_recipe_admission(runs_root=tmp_path, **call)
    assert not isinstance(error.value, DatasetAdmissionBlocked)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "RECIPE_SOURCE_INVALID", result
    assert input_fixtures.snapshot(tmp_path) == before
    assessment.assert_not_called()
    runner.assert_not_called()
