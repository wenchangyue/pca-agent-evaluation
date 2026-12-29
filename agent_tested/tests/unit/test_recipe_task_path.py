"""Synthetic recipe paths through public planning and execution bridge methods."""

import hashlib
import json
import os
from unittest.mock import Mock

import pytest

from pca_research_agent.analysis import recipe_runner
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.runtime import PlanExecutionStore, WorkNodeRuntimeStatus
from tests.unit.test_dataset_passport import install
from tests.unit.test_focused_plan_host_cli import _decision
from tests.unit.test_native_recipe_execution import successful_runner
from tests.unit.test_unified_task_plan import READY_CASES, approve, inputs


def test_recipe_task_path_stops_at_existing_adoption_gate(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    case = next(case for case in READY_CASES if case["id"] == "cohort")
    args, handoff = inputs(bridge, case)
    args.update(
        scientific_review=approve(handoff["question_graph"]),
        expected_graph_id=handoff["question_graph"]["graph_id"],
    )
    matched = bridge.research_task_plan(**args)
    selections = [
        {"node_id": match["node_id"], "capability_id": candidate["capability_id"],
         "version": candidate["version"]}
        for match in matched["capability_retrieval"]["node_matches"]
        for candidate in match["candidates"]
    ]
    assert any(s["capability_id"] == "pca.recipe.cohort_selection" for s in selections)
    args.update(
        capability_selections=selections,
        experimental_approvals=[f"{s['capability_id']}@{s['version']}" for s in selections],
    )
    preview = bridge.research_task_plan(**args)
    assert preview["status"] == "PLAN_PREVIEW_BLOCKED"
    assert len(preview["runtime_gaps"]) == 2
    assert {gap["reason"] for gap in preview["runtime_gaps"]} == {
        "PLAN_RUNTIME_REGISTRATION_MISSING",
    }
    assert preview["missing_dependencies"] == ["COHORT_EXECUTION_CONTRACT_NOT_IMPLEMENTED"]
    plan = preview["plan_preview"]
    assert plan["status"] == "BLOCKED"
    assert plan["warnings"] == [
        ("Question node dataset_or_cohort__dataset_identity lacks selected capabilities for: "
         "['dataset_discovery', 'dataset_identity_validation']"),
    ]
    assert all(node["status"] == "READY" for node in plan["nodes"])
    adopted = bridge.research_task_plan(
        **args, persist_plan=True, expected_plan_id=plan["plan_id"],
    )
    assert adopted["status"] == "PLAN_ADOPTION_BLOCKED"
    assert adopted["plan_persisted"] is False
    assert not list(tmp_path.rglob("*"))


def _focused_cohort_inputs(tmp_path):
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    case = next(case for case in READY_CASES if case["id"] == "cohort")
    args, handoff = inputs(bridge, case)
    graph = handoff["question_graph"]
    checkpoint = bridge.research_task_plan(
        **args, scientific_review=approve(graph),
        expected_graph_id=graph["graph_id"], save_checkpoint=True,
    )
    assert checkpoint["status"] == "HOST_CAPABILITY_SELECTION_REQUIRED", checkpoint
    task_id = args["task_id"]
    bundle_id = checkpoint["planning_checkpoint"]["decomposition_bundle_id"]
    focus_id = "dataset_or_cohort__cohort_eligibility"
    proposed = bridge.propose_focused_plan(
        task_id, bundle_id,
        [{"node_id": focus_id, "capability_id": "pca.recipe.cohort_selection",
          "version": "0.1.0", "focus_reason": "Test only the cohort-selection recipe."}],
        "synthetic-planner", "Exercise the bounded synthetic cohort recipe path.",
    )
    assert proposed["status"] == "FOCUSED_PLAN_SCIENTIFIC_REVIEW_REQUIRED", proposed
    reviewed = bridge.finalize_focused_plan_review(
        task_id, proposed["focused_plan_candidate_id"],
        approve(proposed["model_request"]["research_question_graph"]),
    )
    assert reviewed["status"] == "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED", reviewed
    approval = ["pca.recipe.cohort_selection@0.1.0"]
    assert reviewed["researcher_decision_contract"]["required_experimental_capabilities"] == approval
    decision = _decision()
    decision.update(
        researcher_id="synthetic-researcher",
        approved_experimental_capabilities=approval,
    )
    persisted = bridge.confirm_focused_plan_decision(
        task_id, proposed["focused_plan_candidate_id"],
        reviewed["focused_plan_review_receipt_id"], decision,
    )
    assert persisted["status"] == "FOCUSED_PLAN_COMPILATION_PERSISTED", persisted
    recovered = bridge.get_focused_plan_compilation(
        task_id, proposed["focused_plan_candidate_id"],
    )
    assert recovered["status"] == "FOCUSED_PLAN_COMPILATION_RECOVERED", recovered
    assert recovered["plan_id"] == persisted["plan_id"]
    assert recovered["full_scope_claim"] is False
    assert recovered["omitted_scope_must_remain_visible"] is True
    seed = {item["source_question_node_id"]: item for item in recovered["e2n_scope_seed"]}
    assert set(seed) == {node["node_id"] for node in graph["nodes"]}
    assert seed[focus_id]["coverage_state"] == "COVERED_BY_FOCUS"
    omitted = set(seed) - {focus_id}
    assert "dataset_or_cohort__dataset_identity" in omitted
    assert all(seed[node]["coverage_state"] == "UNCOVERED" for node in omitted)
    assert all(seed[node]["execution_focus_disposition"] != "INCLUDED" for node in omitted)

    # Inspect the artifact produced by the bridge; never write native stores directly.
    plan = json.loads(
        (tmp_path / recovered["persisted_plan_artifact"]["relative_path"]).read_text()
    )
    assert plan["status"] == "READY"
    assert len(plan["nodes"]) == 1
    node = plan["nodes"][0]
    assert node["question_node_id"] == focus_id
    assert node["capability_id"] == "pca.recipe.cohort_selection"
    assert node["status"] == "READY"

    source = tmp_path / task_id / "synthetic_cohort.tsv"
    source.write_text("sample_id\tpatient_id\tstage\ns1\tp1\tprimary\n")
    source.chmod(0o600)
    call = {
        "task_id": task_id, "decomposition_bundle_id": bundle_id,
        "expected_graph_id": graph["graph_id"], "question_node_id": focus_id,
        "method": "cohort_selection",
        "parameters": {"unit": "patient_id", "filters": {"stage": ["primary"]}},
        "inputs": {"metadata": {
            "dataset_id": "synthetic", "release_id": "fixture-v1",
            "artifact": {
                "artifact_type": "synthetic_metadata",
                "relative_path": source.relative_to(tmp_path).as_posix(),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "byte_size": source.stat().st_size, "media_type": "text/tab-separated-values",
            },
        }},
    }
    prepared = bridge.prepare_task_analysis_inputs(**call)
    assert prepared["status"] == "TASK_INPUTS_PREPARED_NOT_AUTHORIZED", prepared
    assert prepared["input_bytes_verified"] is True
    execution = {key: call[key] for key in (
        "task_id", "decomposition_bundle_id", "method", "parameters", "inputs",
    )}
    execution.update(plan_id=plan["plan_id"], work_node_id=node["work_node_id"],
                     statistical_unit="PATIENT")
    return bridge, execution


def test_cohort_recipe_reaches_admission_block_via_focused_plan(tmp_path, monkeypatch):
    bridge, call = _focused_cohort_inputs(tmp_path)
    runner = Mock(side_effect=AssertionError("Blocked admission must not run the kernel"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "DATASET_ADMISSION_BLOCKED", result
    assert len(result["assessment"]["blockers"]) == 5
    assert not list(tmp_path.rglob("analyses"))
    runner.assert_not_called()


def test_cohort_recipe_runs_when_test_verifiers_admit(tmp_path, monkeypatch):
    bridge, call = _focused_cohort_inputs(tmp_path)
    install(monkeypatch)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    runner.assert_called_once()
    state = PlanExecutionStore(tmp_path).state(
        task_id=call["task_id"], plan_id=call["plan_id"],
    )
    assert state.node(call["work_node_id"]).status is WorkNodeRuntimeStatus.REVIEW_REQUIRED


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_cohort_recipe_runs_with_real_r_when_test_verifiers_admit(tmp_path, monkeypatch):
    bridge, call = _focused_cohort_inputs(tmp_path)
    install(monkeypatch)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    state = PlanExecutionStore(tmp_path).state(
        task_id=call["task_id"], plan_id=call["plan_id"],
    )
    assert state.node(call["work_node_id"]).status is WorkNodeRuntimeStatus.REVIEW_REQUIRED
    directory = tmp_path / call["task_id"] / "analyses" / result["stage_manifest"]["analysis_id"]
    output = json.loads((directory / "outputs" / "result.json").read_text())
    assert output["n_samples"] == 1
    assert output["n_patients"] == 1


def _local_confirmation(bridge, call):
    """Preparation records carry parameters into the fixed confirmation signature."""
    from pca_research_agent.analysis.dataset_passport import _focused_compilation_for_plan

    compilation = _focused_compilation_for_plan(bridge._e2n_runs_root(), call["task_id"], call["plan_id"])
    manifest = compilation.manifest
    node = next(n for n in compilation.plan.nodes if n.work_node_id == call["work_node_id"])
    prepared = bridge.prepare_task_analysis_inputs(
        task_id=call["task_id"], decomposition_bundle_id=call["decomposition_bundle_id"],
        expected_graph_id=manifest.source_graph_id, question_node_id=node.question_node_id,
        method=call["method"], parameters=call["parameters"], inputs=call["inputs"],
    )
    return {"task_id": call["task_id"], "plan_id": call["plan_id"], "work_node_id": call["work_node_id"],
            "inputs": prepared["record"], "researcher_id": "synthetic-researcher",
            "rights_to_use": True, "ethics_basis": "Synthetic fixture; stated exemption",
            "deidentified": True}


def _declare_local(call):
    for item in call["inputs"].values():
        item["source_type"] = "LOCAL_RESEARCHER_TABLE"


def _replace_local_table(root, call, content):
    item = call["inputs"]["metadata"]
    source = root / item["artifact"]["relative_path"]
    source.write_text(content)
    item["artifact"].update(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                            byte_size=source.stat().st_size)


def test_local_cohort_production_admission_runs_focused_recipe(tmp_path, monkeypatch):
    from pca_research_agent.analysis.dataset_passport import require_native_recipe_admission

    bridge, call = _focused_cohort_inputs(tmp_path)
    _declare_local(call)
    confirmation = bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    assert confirmation["status"] == "LOCAL_DATA_USE_CONFIRMED_NOT_AUTHORIZED"
    assert confirmation["passport_verified"] is False
    assert confirmation["execution_authorized"] is False
    artifact = tmp_path / confirmation["artifact"]["relative_path"]
    assert artifact.stat().st_mode & 0o777 == 0o600
    assert len(list(artifact.parent.iterdir())) == 1
    assessment = require_native_recipe_admission(runs_root=tmp_path, **call)
    assert assessment["binding_sha256"] == confirmation["binding_sha256"]
    assert assessment["passport_verified"] is True
    access = next(c for c in assessment["components"] if c["component"] == "access_and_license")
    assert confirmation["artifact"]["sha256"] in access["evidence_sha256"]
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    runner.assert_called_once()
    assert PlanExecutionStore(tmp_path).state(
        task_id=call["task_id"], plan_id=call["plan_id"],
    ).node(call["work_node_id"]).status is WorkNodeRuntimeStatus.REVIEW_REQUIRED


@pytest.mark.parametrize("fault", [
    "no_confirmation", "public", "undeclared", "mrn", "email", "date", "duplicate_patient",
    "wrong_unit", "changed_bytes", "changed_parameters", "changed_path", "changed_hash",
    "corrupt_confirmation",
])
def test_local_production_blocks_before_runner_or_analyses(tmp_path, monkeypatch, fault):
    bridge, call = _focused_cohort_inputs(tmp_path)
    _declare_local(call)
    if fault == "public":
        call["inputs"]["metadata"]["dataset_id"] = "local-TCGA-PRAD"
    if fault in {"mrn", "email", "date", "duplicate_patient"}:
        table = "sample_id\tpatient_id\tstage\ns1\tp1\tprimary\n"
        if fault == "mrn":
            table = "sample_id\tpatient_id\tstage\tmrn\ns1\tp1\tprimary\t123\n"
        elif fault == "email":
            table = table.replace("primary", "person@example.org")
        elif fault == "date":
            table = table.replace("primary", "2020-01-03")
        else:
            table += "s2\tp1\tprimary\n"
        _replace_local_table(tmp_path, call, table)
    if fault not in {"no_confirmation", "undeclared"}:
        confirmation = bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    if fault == "undeclared":
        del call["inputs"]["metadata"]["source_type"]
    elif fault == "wrong_unit":
        call["statistical_unit"] = "SAMPLE"
    elif fault == "changed_parameters":
        call["parameters"]["filters"]["stage"] = ["mcrpc"]
    elif fault == "changed_bytes":
        (tmp_path / call["inputs"]["metadata"]["artifact"]["relative_path"]).write_text("changed")
    elif fault == "changed_hash":
        _replace_local_table(tmp_path, call, "sample_id\tpatient_id\tstage\ns1\tp1\tprimary\ns2\tp2\tprimary\n")
    elif fault == "changed_path":
        ref = call["inputs"]["metadata"]["artifact"]
        source = tmp_path / ref["relative_path"]
        new = source.with_name("renamed.tsv")
        new.write_bytes(source.read_bytes())
        new.chmod(0o600)
        ref["relative_path"] = new.relative_to(tmp_path).as_posix()
    elif fault == "corrupt_confirmation":
        path = tmp_path / confirmation["artifact"]["relative_path"]
        payload = json.loads(path.read_text())
        payload["rights_to_use"] = False
        path.write_text(json.dumps(payload))
    runner = Mock(side_effect=AssertionError("Blocked inputs must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == ("RECIPE_SOURCE_INVALID" if fault == "changed_bytes" else "DATASET_ADMISSION_BLOCKED"), result
    assert not list(tmp_path.rglob("analyses"))
    runner.assert_not_called()


@pytest.mark.parametrize("field,value", [
    ("researcher_id", ""), ("researcher_id", " "), ("rights_to_use", False), ("rights_to_use", 1),
    ("deidentified", False), ("deidentified", 1), ("ethics_basis", " "),
])
def test_local_confirmation_requires_explicit_researcher_statement(tmp_path, field, value):
    bridge, call = _focused_cohort_inputs(tmp_path)
    _declare_local(call)
    args = _local_confirmation(bridge, call)
    args[field] = value
    with pytest.raises(ValueError):
        bridge.confirm_local_data_use(**args)
    assert not list(tmp_path.rglob("local_data_use"))


def test_local_confirmation_is_immutable_and_reverifies_bytes(tmp_path):
    bridge, call = _focused_cohort_inputs(tmp_path)
    _declare_local(call)
    args = _local_confirmation(bridge, call)
    result = bridge.confirm_local_data_use(**args)
    path = tmp_path / result["artifact"]["relative_path"]
    before = path.read_bytes()
    args["ethics_basis"] = "different exemption"
    with pytest.raises(FileExistsError):
        bridge.confirm_local_data_use(**args)
    assert path.read_bytes() == before
    (tmp_path / call["inputs"]["metadata"]["artifact"]["relative_path"]).write_text("changed")
    from pca_research_agent.coordinator.input_binding import WorkNodeInputBindingError

    with pytest.raises((ValueError, WorkNodeInputBindingError)):
        bridge.confirm_local_data_use(**args)
    assert path.read_bytes() == before


def test_undeclared_inputs_cannot_be_confirmed(tmp_path):
    bridge, call = _focused_cohort_inputs(tmp_path)
    with pytest.raises(ValueError, match="LOCAL_RESEARCHER_TABLE"):
        bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    assert not list(tmp_path.rglob("local_data_use"))


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_local_cohort_production_admission_runs_real_r(tmp_path):
    bridge, call = _focused_cohort_inputs(tmp_path)
    _declare_local(call)
    bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    directory = tmp_path / call["task_id"] / "analyses" / result["stage_manifest"]["analysis_id"]
    output = json.loads((directory / "outputs" / "result.json").read_text())
    assert output["n_samples"] == 1
    assert output["n_patients"] == 1
    assert result["stage_manifest"]["admission_decision"] == "ACCEPT"
