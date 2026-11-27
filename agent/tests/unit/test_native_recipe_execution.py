"""Native execution with synthetic sources and test-only admission verifiers."""

import hashlib
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.analysis import dataset_passport, recipe_runner
from pca_research_agent.analysis.execution import sha256_file
from pca_research_agent.analysis.recipes import RECIPES, prepare_recipe
from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.planning import executor as executor_module
from pca_research_agent.planning.executor import AnalysisPlanExecutionError, AnalysisPlanExecutor
from pca_research_agent.planning.runtime import WorkNodeRuntimeStatus
from pca_research_agent.planning.store import ResearchPlanStore
from tests.unit import test_native_recipe_admission as admission_fixtures
from tests.unit.test_plan_execution_runtime import _plan
from tests.unit.test_task_analysis_inputs import snapshot


@pytest.fixture
def prepared(tmp_path):
    return admission_fixtures.prepared.__wrapped__(tmp_path)


@pytest.fixture
def executor():
    return AnalysisPlanExecutor()


def native(prepared, root, *, capability_id="pca.recipe.cohort_selection"):
    bridge, call, source = prepared
    record = bridge.prepare_task_analysis_inputs(**call)["record"]
    registry = CapabilityRegistry()
    descriptor = next(d for d in registry.capabilities() if d.capability_id == capability_id)
    plan = _plan(call["task_id"], two_nodes=False)
    node = replace(
        plan.nodes[0], question_node_id=call["question_node_id"],
        capability_id=descriptor.capability_id, capability_version=descriptor.version,
        capability_class=descriptor.capability_class, adapter=descriptor.adapter,
        workflow=descriptor.workflow, execution_mode=descriptor.execution_mode.value,
        input_types=descriptor.input_types, output_types=descriptor.output_types,
        prerequisites=descriptor.prerequisites, validator_ids=descriptor.validator_ids,
        guardrail_ids=descriptor.guardrail_ids,
    )
    plan = replace(plan, graph_id=call["expected_graph_id"], review_id=record["review_id"],
                   registry_version=registry.registry_version, nodes=(node,))
    ResearchPlanStore(root).persist(plan)
    args = {k: call[k] for k in ("task_id", "decomposition_bundle_id", "method", "parameters", "inputs")}
    args.update(runs_root=root, plan_id=plan.plan_id, work_node_id=node.work_node_id,
                statistical_unit="PATIENT")
    return args, source


@pytest.fixture
def accept_verifiers(monkeypatch):
    def verifier(component):
        def verify(binding):
            return dataset_passport.ComponentVerification(
                component, dataset_passport._digest(binding), "ACCEPT", ("a" * 64,))
        return verify

    monkeypatch.setattr(dataset_passport, "_VERIFIERS", {
        component: verifier(component) for component in dataset_passport.COMPONENTS
    })


def node_state(executor, args):
    return executor.state(**{k: args[k] for k in ("runs_root", "task_id", "plan_id")}).node(
        args["work_node_id"])


def successful_runner(request_path, output_dir):
    request = json.loads(request_path.read_text())
    assert all(Path(path).is_absolute() and Path(path).is_file()
               for path in request["inputs"].values())
    output_dir.mkdir()
    recipe = prepare_recipe(request["method"], request["parameters"])
    for name in recipe["expected_outputs"]:
        (output_dir / name).write_text("synthetic fixture\n")
    (output_dir / "result.json").write_text(json.dumps({"status": "SCIENTIFIC_REVIEW_REQUIRED"}))
    return subprocess.CompletedProcess([], 0, "", "")


def assert_success(executor, args, manifest):
    directory = args["runs_root"] / args["task_id"] / "analyses" / manifest["analysis_id"]
    assert json.loads((directory / "stage_manifest.json").read_text()) == manifest
    assert manifest["schema_version"] == "recipe_stage_manifest.v1"
    assert manifest["method"] == args["method"]
    assert manifest["recipe_sha256"] == prepare_recipe(args["method"], args["parameters"])["recipe_sha256"]
    assessment = dataset_passport.require_native_recipe_admission(**args)
    assert manifest["admission_binding_sha256"] == assessment["binding_sha256"]
    assert manifest["admission_decision"] == "ACCEPT"
    assert manifest["inputs"] == {
        role: sha256_file(args["runs_root"] / item["artifact"]["relative_path"])
        for role, item in args["inputs"].items()
    }
    assert manifest["outputs"] == {
        path.relative_to(directory / "outputs").as_posix(): sha256_file(path)
        for path in (directory / "outputs").rglob("*") if path.is_file()
    }
    assert set(prepare_recipe(args["method"], args["parameters"])["expected_outputs"]) <= set(manifest["outputs"])
    assert manifest["result_status"] == "SCIENTIFIC_REVIEW_REQUIRED"
    state = node_state(executor, args)
    assert state.status is WorkNodeRuntimeStatus.REVIEW_REQUIRED
    events = executor._execution_store(args["runs_root"]).events(
        task_id=args["task_id"], plan_id=args["plan_id"])
    assert manifest["analysis_id"] == "analysis_" + hashlib.sha256(events[0].attempt_id.encode()).hexdigest()[:16]
    assert manifest["plan_context"]["work_node_id"] == args["work_node_id"]
    assert manifest["plan_context"]["plan_id"] == args["plan_id"]
    return directory


def test_production_blocked_before_attempt_or_write(prepared, tmp_path, monkeypatch):
    args, _ = native(prepared, tmp_path)
    runner = Mock(side_effect=AssertionError("must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    before = snapshot(tmp_path)
    with pytest.raises(AnalysisPlanExecutionError) as error:
        AnalysisPlanExecutor().execute_recipe(**args)
    assert error.value.code == "DATASET_ADMISSION_BLOCKED"
    assert len(error.value.assessment["blockers"]) == 5
    assert snapshot(tmp_path) == before
    runner.assert_not_called()


def test_fixture_admitted_execution(prepared, tmp_path, executor, accept_verifiers, monkeypatch):
    args, _ = native(prepared, tmp_path)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    manifest = executor.execute_recipe(**args)
    directory = assert_success(executor, args, manifest)
    request = json.loads((directory / "request.json").read_text())
    assert request["method"] == args["method"]
    assert request["parameters"] == args["parameters"]
    runner.assert_called_once()


@pytest.mark.parametrize("failure", ["exit", "status", "timeout"])
def test_kernel_failure_retained(prepared, tmp_path, executor, accept_verifiers, monkeypatch, failure):
    args, _ = native(prepared, tmp_path)
    original = b'{"status":"FAILED","error":"synthetic kernel failure"}'

    def fail(request, output):
        if failure == "timeout":
            raise subprocess.TimeoutExpired("Rscript", 600)
        output.mkdir()
        if failure == "exit":
            (output / "failure.json").write_bytes(original)
            return subprocess.CompletedProcess([], 1, "", "synthetic failure")
        (output / "result.json").write_text('{"status":"FAILED"}')
        return subprocess.CompletedProcess([], 0, "", "")

    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", fail)
    with pytest.raises(AnalysisPlanExecutionError) as error:
        executor.execute_recipe(**args)
    assert error.value.code == "RECIPE_KERNEL_FAILED"
    assert node_state(executor, args).status is WorkNodeRuntimeStatus.FAILED_RETRYABLE
    failure_path, = tmp_path.rglob("failure.json")
    assert json.loads(failure_path.read_text())["status"] == "FAILED"
    if failure == "exit":
        assert failure_path.read_bytes() == original
    events = executor._execution_store(tmp_path).events(task_id=args["task_id"], plan_id=args["plan_id"])
    assert events[-1].error_code == "RECIPE_KERNEL_FAILED"
    assert not list(tmp_path.rglob("stage_manifest.json"))


def test_changed_input_no_write(prepared, tmp_path, executor, monkeypatch):
    args, source = native(prepared, tmp_path)
    source.write_text("changed")
    runner = Mock(side_effect=AssertionError("must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    before = snapshot(tmp_path)
    with pytest.raises(AnalysisPlanExecutionError) as error:
        executor.execute_recipe(**args)
    assert error.value.code == "RECIPE_SOURCE_INVALID"
    assert snapshot(tmp_path) == before
    runner.assert_not_called()


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_real_r_cohort_execution(prepared, tmp_path, executor, accept_verifiers):
    args, _ = native(prepared, tmp_path)
    directory = assert_success(executor, args, executor.execute_recipe(**args))
    result = json.loads((directory / "outputs" / "result.json").read_text())
    assert result["n_samples"] == 1
    assert result["n_patients"] == 1


@pytest.mark.parametrize("method", RECIPES)
def test_real_recipe_registration(method):
    registry = CapabilityRegistry()
    workflows = AnalysisWorkflowRegistry(registry)
    registration = workflows.by_capability(f"pca.recipe.{method}", "0.1.0")
    assert registration == workflows.by_cli_name("recipe-" + method.replace("_", "-"))
    descriptor = next(d for d in registry.capabilities() if d.capability_id == registration.capability_id)
    assert descriptor.adapter == registration.adapter
    assert registration.workflow_id == descriptor.capability_id
    assert registration.workflow_version == descriptor.version == "0.1.0"
    assert descriptor.maturity.value == "EXPERIMENTAL"
    assert descriptor.resource_ids == ()
    assert descriptor.network_required is False
    assert descriptor.input_types == tuple(RECIPES[method]["inputs"])
    assert descriptor.output_types == tuple(RECIPES[method]["outputs"])
    assert RECIPES[method]["limits"] in descriptor.known_failure_modes
    root = Path(__file__).resolve().parents[2]
    tool_ids = {json.loads(p.read_text()).get("tool_id") for p in (root / "registry/tools").glob("*.json")}
    tool = RECIPES[method]["tool"]
    assert descriptor.tool_ids == ((tool,) if tool in tool_ids else ())
    schema = json.loads((root / "schemas/capability_descriptor.schema.json").read_text())
    payload = json.loads((root / f"registry/capabilities/recipe_{method}.json").read_text())
    Draft202012Validator(schema).validate(payload)
    workflow = registration.factory()
    assert workflow.method == method
    with pytest.raises(RuntimeError, match="Recipe WorkNodes run only through AnalysisPlanExecutor.execute_recipe"):
        workflow.run()


def test_legacy_execution_cannot_run_recipe(prepared, tmp_path, executor, monkeypatch):
    args, _ = native(prepared, tmp_path)
    runner = Mock(side_effect=AssertionError("must not run"))
    process = Mock(side_effect=AssertionError("must not start R"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    monkeypatch.setattr(recipe_runner.subprocess, "run", process)
    with pytest.raises(
        (AnalysisPlanExecutionError, RuntimeError),
        match=("Public-data download or analysis is blocked|"
               "Recipe WorkNodes run only through AnalysisPlanExecutor.execute_recipe"),
    ):
        executor.execute(**{k: args[k] for k in ("runs_root", "task_id", "plan_id", "work_node_id")})
    runner.assert_not_called()
    process.assert_not_called()


@pytest.mark.parametrize("admitted", [False, True])
def test_method_capability_mismatch_no_write(prepared, tmp_path, executor, monkeypatch, admitted, request):
    if admitted:
        request.getfixturevalue("accept_verifiers")
    # A valid source request with a different registered capability must fail
    # before either admission assessment or kernel execution.
    args, _ = native(prepared, tmp_path, capability_id="pca.recipe.genomic_association")
    runner = Mock(side_effect=AssertionError("must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    before = snapshot(tmp_path)
    with pytest.raises(AnalysisPlanExecutionError) as error:
        executor.execute_recipe(**args)
    assert error.value.code == "RECIPE_SOURCE_INVALID"
    assert snapshot(tmp_path) == before
    runner.assert_not_called()


def test_review_required_verifier_blocks_before_write(
    prepared, tmp_path, executor, accept_verifiers, monkeypatch,
):
    args, _ = native(prepared, tmp_path)
    component = dataset_passport.COMPONENTS[0]
    monkeypatch.setitem(
        dataset_passport._VERIFIERS, component,
        lambda binding: dataset_passport.ComponentVerification(
            component, dataset_passport._digest(binding), "REVIEW_REQUIRED", (),
        ),
    )
    runner = Mock(side_effect=AssertionError("must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    before = snapshot(tmp_path)
    with pytest.raises(AnalysisPlanExecutionError) as error:
        executor.execute_recipe(**args)
    assert error.value.code == "DATASET_ADMISSION_BLOCKED"
    assert error.value.assessment["passport_verified"] is False
    assert error.value.assessment["blockers"] == [component + ":REVIEW_REQUIRED"]
    assert snapshot(tmp_path) == before
    runner.assert_not_called()


@pytest.mark.parametrize("extra_constraint", [None, "DATA_ANALYSIS_PROHIBITED"])
def test_verified_passport_removes_only_passport_constraints(
    prepared, tmp_path, executor, accept_verifiers, monkeypatch, extra_constraint,
):
    from pca_research_agent.decomposition.execution_constraints import (
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
    )

    args, _ = native(prepared, tmp_path)
    constraints = [
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_DOWNLOAD,
        DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS,
    ]
    if extra_constraint:
        constraints.append(extra_constraint)
    guard = Mock(return_value=tuple(constraints))
    monkeypatch.setattr(executor_module, "blocking_execution_constraints", guard)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    before = snapshot(tmp_path)
    if extra_constraint:
        with pytest.raises(
            AnalysisPlanExecutionError,
            match="ResearchIntent explicitly prohibits",
        ):
            executor.execute_recipe(**args)
        assert snapshot(tmp_path) == before
        runner.assert_not_called()
    else:
        assert_success(executor, args, executor.execute_recipe(**args))
        runner.assert_called_once()
    guard.assert_called_once()
