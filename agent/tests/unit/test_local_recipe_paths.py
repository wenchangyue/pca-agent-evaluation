"""Synthetic host-to-recipe paths using production local-table admission."""

import copy
import hashlib
import json
import os
import random
from unittest.mock import Mock

import pytest

from pca_research_agent.analysis import recipe_runner
from pca_research_agent.host_bridge import CodexHostBridge
from pca_research_agent.planning.runtime import PlanExecutionStore, WorkNodeRuntimeStatus
from tests.unit.test_focused_plan_host_cli import _decision
from tests.unit.test_local_admission import PARAMETERS
from tests.unit.test_native_recipe_execution import successful_runner
from tests.unit.test_recipe_task_path import _declare_local, _local_confirmation
from tests.unit.test_unified_intake import CASES, assessment
from tests.unit.test_unified_task_plan import approve

METHODS = ("survival_cox", "differential_expression")


def _focused_path(root, method, fault=False, cohort=False, endpoint="PFS"):
    survival = method == "survival_cox"
    genomic = method == "genomic_association"
    question = (
        "In my de-identified local prostate cancer cohort table, is AR alteration associated "
        "with progression-free survival? Return a Cox model."
        if survival else
        "In my de-identified local prostate cancer bulk RNA-seq integer counts and metadata, compare "
        "gene expression between AR altered and unaltered groups, with one sample per independent patient. "
        "Return differential expression results."
    )
    if genomic:
        question = ("In TCGA-PRAD, compare TP53 mutation frequency between recorded race groups, "
                    "with one sample per independent patient. Return genomic association results.")
    if endpoint == "BCR":
        question = question.replace("progression-free survival", "biochemical recurrence")
    focus = "single_gene_or_protein__" + (
        "clinical_association" if survival else "human_disease_distribution"
    )
    subject = "TP53" if genomic else "AR"
    intent = {
        "language": "en", "confidence": 0.9,
        "subjects": [{"input_name": subject, "subject_type": "gene_or_protein",
                      "normalized_name": subject, "identity_status": "UNVERIFIED"}],
        "question_types": ["prognosis" if survival else "genomic" if genomic else "expression", "analysis"],
        "context": {"disease": {"values": ["prostate_cancer"], "status": "EXPLICIT",
                                "evidence": [question]}},
        "desired_outputs": [question], "constraints": [], "critical_ambiguities": [], "notes": [],
    }
    for field in (
        "disease_stage", "subtype", "specimen_site", "treatment_context", "species_model",
        "comparator", "clinical_endpoint", "time_origin", "analysis_unit", "data_modality",
        "biological_compartment",
    ):
        intent["context"][field] = {"values": [], "status": "UNRESOLVED", "evidence": []}
    explicit = ({"clinical_endpoint": [endpoint], "analysis_unit": ["patient"]}
                if survival else {"analysis_unit": ["sample"], "data_modality": ["bulk_rnaseq"]})
    if genomic:
        explicit = {"analysis_unit": ["patient"], "data_modality": ["mutation"]}
    for field, values in explicit.items():
        intent["context"][field] = {"values": values, "status": "EXPLICIT", "evidence": [question]}
    if survival:
        intent["critical_ambiguities"].append({
            "field": "time_origin", "reason": "The question does not specify when PFS starts.",
            "question": "What is the time origin for progression-free survival?",
        })
    digest = hashlib.sha256(question.encode()).hexdigest()
    source = {
        "input_sha256": digest, "scope": "RESEARCH", "purpose": "ANALYSIS",
        "scope_evidence": [question], "purpose_evidence": [question],
        "subject_anchors": {subject: [subject]},
        "requested_action": {"contract_version": "requested_action.v1", "input_sha256": digest,
                             "requested_action": "ANALYSIS", "evidence_spans": [question],
                             "confidence": 0.9, "rationale": ["Explicit local analysis request"]},
    }
    if cohort:
        assert method == "differential_expression"
        # Keep the frozen public-cohort wording unchanged. Execution below uses
        # explicitly declared synthetic local inputs, never relabeled public data.
        case = next(case for case in CASES if case["id"] == "analysis")
        question = case["text"]
        intent = copy.deepcopy(case["research_intent"])
        for field, values in {"data_modality": ["bulk_rnaseq"], "analysis_unit": ["sample"]}.items():
            intent["context"][field] = {
                "values": values, "status": "INFERRED", "evidence": [question],
            }
        source = assessment(case)
        focus = "dataset_or_cohort__requested_analysis"
    bridge = CodexHostBridge(e2n_runs_root=root)
    staged = bridge.research_task_intake(question, intent, source_assessment=source)
    if survival:
        assert staged["status"] == "NEEDS_CLARIFICATION", staged
        assert {item["field"] for item in staged["clarifications"]} == {"time_origin"}
        # Researcher supplies the origin through intake, not by clearing ambiguities.
        staged = bridge.research_task_intake(
            question, staged["validated_intent"], source_assessment=source,
            clarification_answers={"time_origin": ["diagnosis"]},
            expected_intent_id=staged["validated_intent"]["intent_id"],
        )
    assert staged["status"] == "HOST_SELECTION_REQUIRED", staged
    assert focus in {n["node_id"] for n in staged["candidate_nodes"]}, staged
    selection = [{"node_id": focus, "question": question,
                  "why_included": "Requested local analysis",
                  "selection_reason": "Explicit researcher question"}]
    handoff = bridge.research_task_intake(
        question, staged["validated_intent"], selection, source_assessment=source,
        expected_intent_id=staged["validated_intent"]["intent_id"],
    )
    assert handoff["status"] == "HANDOFF_READY", handoff
    graph = handoff["question_graph"]
    if cohort:
        selected = next(node for node in graph["nodes"] if node["node_id"] == focus)
        assert selected["dependencies"] == ("dataset_or_cohort__method_input_fit",)
        assert selected["allowed_claim_level"] == "ASSOCIATION_ONLY"
    task_id = "local-" + method.replace("_", "-")
    checkpoint = bridge.research_task_plan(
        text=question, task_id=task_id, research_intent=handoff["validated_intent"],
        selected_nodes=selection, source_assessment=source,
        expected_intent_id=handoff["validated_intent"]["intent_id"],
        scientific_review=approve(graph), expected_graph_id=graph["graph_id"], save_checkpoint=True,
    )
    assert checkpoint["status"] == "HOST_CAPABILITY_SELECTION_REQUIRED", checkpoint
    bundle = checkpoint["planning_checkpoint"]["decomposition_bundle_id"]
    capability = "pca.recipe." + method
    proposed = bridge.propose_focused_plan(
        task_id, bundle, [{"node_id": focus, "capability_id": capability, "version": "0.1.0",
                           "focus_reason": "Exercise requested synthetic local recipe"}],
        "synthetic-planner", "Bounded synthetic local analysis path",
    )
    assert proposed["status"] == "FOCUSED_PLAN_SCIENTIFIC_REVIEW_REQUIRED", proposed
    if cohort:
        provenance = proposed["model_request"]["focus_provenance"]
        partition = next(item for item in provenance["node_partitions"]
                         if item["node_id"] == focus)
        assert partition["omitted_dependency_node_ids"] == [
            "dataset_or_cohort__method_input_fit",
        ]
        assert provenance["full_scope_claim"] is False
    candidate = proposed["focused_plan_candidate_id"]
    reviewed = bridge.finalize_focused_plan_review(
        task_id, candidate, approve(proposed["model_request"]["research_question_graph"]),
    )
    assert reviewed["status"] == "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED", reviewed
    decision = _decision()
    decision.update(researcher_id="synthetic-researcher",
                    approved_experimental_capabilities=[capability + "@0.1.0"])
    persisted = bridge.confirm_focused_plan_decision(
        task_id, candidate, reviewed["focused_plan_review_receipt_id"], decision,
    )
    assert persisted["status"] == "FOCUSED_PLAN_COMPILATION_PERSISTED", persisted
    recovered = bridge.get_focused_plan_compilation(task_id, candidate)
    assert recovered["status"] == "FOCUSED_PLAN_COMPILATION_RECOVERED", recovered
    plan = json.loads((root / recovered["persisted_plan_artifact"]["relative_path"]).read_text())
    node, = plan["nodes"]
    assert node["question_node_id"] == focus
    assert node["capability_id"] == capability
    if not survival:
        assert node["capability_class"] == ("genomic_analysis" if genomic else "bulk_analysis")

    if genomic:
        # Public-fetch callers supply their admitted inputs after plan confirmation.
        return bridge, {"task_id": task_id, "decomposition_bundle_id": bundle,
                        "plan_id": plan["plan_id"], "work_node_id": node["work_node_id"],
                        "method": method, "parameters": copy.deepcopy(PARAMETERS[method]),
                        "inputs": {}, "statistical_unit": "PATIENT"}

    rng = random.Random(42)
    parameters = copy.deepcopy(PARAMETERS[method])
    if survival:
        parameters["endpoint"] = endpoint
        parameters["time_origin"] = "diagnosis"
        rows = []
        for i in range(80):
            exposure = i % 2
            event_time = rng.expovariate((1 + exposure * 0.5) / 20)
            censor = rng.uniform(10, 40)
            patient = "p0" if fault and i == 79 else f"p{i}"
            rows.append(f"{patient}\t{min(event_time, censor):.6f}\t"
                        f"{int(event_time < censor)}\t{exposure}\n")
        tables = {"table": "patient_id\ttime\tevent\tgroup\n" + "".join(rows)}
    else:
        parameters["pair_by"] = None
        samples = [f"s{i}" for i in range(6)]
        rows = []
        for g in range(240):
            values = [int(rng.gammavariate(8, 10)) * (3 if g < 20 and i >= 3 else 1)
                      for i in range(6)]
            rows.append("\t".join([f"G{g:03d}", *map(str, values)]) + "\n")
        metadata = "sample_id\tpatient_id\tgroup" + ("\temail" if fault else "") + "\n"
        metadata += "".join(f"{s}\tp{i}\t{'a' if i < 3 else 'b'}"
                            + ("\twithheld" if fault else "") + "\n"
                            for i, s in enumerate(samples))
        tables = {"counts": "\t".join(["gene_id", *samples]) + "\n" + "".join(rows),
                  "metadata": metadata}
    bound = {}
    for role, content in tables.items():
        path = root / task_id / f"{role}.tsv"
        path.write_text(content)
        path.chmod(0o600)
        bound[role] = {"dataset_id": "owned-synthetic-study", "release_id": "v1",
                       "artifact": {"artifact_type": "synthetic_" + role,
                                    "relative_path": path.relative_to(root).as_posix(),
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "byte_size": path.stat().st_size,
                                    "media_type": "text/tab-separated-values"}}
    call = {"task_id": task_id, "decomposition_bundle_id": bundle, "plan_id": plan["plan_id"],
            "work_node_id": node["work_node_id"], "method": method, "parameters": parameters,
            "inputs": bound, "statistical_unit": "PATIENT" if survival else "SAMPLE"}
    _declare_local(call)
    confirmation = bridge.confirm_local_data_use(**_local_confirmation(bridge, call))
    assert confirmation["status"] == "LOCAL_DATA_USE_CONFIRMED_NOT_AUTHORIZED", confirmation
    return bridge, call


def _assert_outputs(root, call, result):
    assert result["status"] == "SCIENTIFIC_REVIEW_REQUIRED", result
    manifest = result["stage_manifest"]
    assert manifest["admission_decision"] == "ACCEPT"
    expected = ({"cox.tsv", "ph_diagnostics.tsv"} if call["method"] == "survival_cox"
                else {"differential_expression.tsv"})
    assert expected <= set(manifest["outputs"])
    directory = root / call["task_id"] / "analyses" / manifest["analysis_id"] / "outputs"
    for name, digest in manifest["outputs"].items():
        assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest
    state = PlanExecutionStore(root).state(task_id=call["task_id"], plan_id=call["plan_id"])
    assert state.node(call["work_node_id"]).status is WorkNodeRuntimeStatus.REVIEW_REQUIRED


@pytest.mark.parametrize("method", METHODS)
def test_local_recipe_production_admission_fake_runner(tmp_path, monkeypatch, method):
    bridge, call = _focused_path(tmp_path, method)
    runner = Mock(side_effect=successful_runner)
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    _assert_outputs(tmp_path, call, bridge.execute_task_recipe(**call))
    runner.assert_called_once()


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
@pytest.mark.parametrize("method", METHODS)
def test_local_recipe_production_admission_real_r(tmp_path, method):
    bridge, call = _focused_path(tmp_path, method)
    _assert_outputs(tmp_path, call, bridge.execute_task_recipe(**call))


@pytest.mark.parametrize("method", METHODS)
def test_local_recipe_production_rejects_unsafe_input(tmp_path, monkeypatch, method):
    bridge, call = _focused_path(tmp_path, method, fault=True)
    runner = Mock(side_effect=AssertionError("Rejected local inputs must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "DATASET_ADMISSION_BLOCKED", result
    component, reason = (("identity_and_reuse", "DUPLICATE_UNIT_OR_GENE_ID")
                         if method == "survival_cox" else ("access_and_license", "IDENTIFYING_HEADER"))
    checked = next(c for c in result["assessment"]["components"] if c["component"] == component)
    assert checked["decision"] == "REJECT_FOR_THIS_USE", checked
    assert checked["limitations"] == [reason]
    assert not list(tmp_path.rglob("analyses"))
    runner.assert_not_called()


def _cohort_requested_analysis(tmp_path, monkeypatch, real_r):
    bridge, call = _focused_path(tmp_path, "differential_expression", cohort=True)
    runner = Mock(side_effect=successful_runner)
    if not real_r:
        monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    _assert_outputs(tmp_path, call, bridge.execute_task_recipe(**call))
    if not real_r:
        runner.assert_called_once()


def test_cohort_requested_analysis_local_recipe(tmp_path, monkeypatch):
    _cohort_requested_analysis(tmp_path, monkeypatch, real_r=False)


@pytest.mark.skipif(os.environ.get("PCA_RUN_R_KERNEL_TESTS") != "1", reason="Opt-in real R kernel")
def test_cohort_requested_analysis_local_recipe_real_r(tmp_path, monkeypatch):
    _cohort_requested_analysis(tmp_path, monkeypatch, real_r=True)


def test_execute_endpoint_disagrees_with_plan(tmp_path, monkeypatch):
    bridge, call = _focused_path(tmp_path, "survival_cox")
    runner = Mock(side_effect=AssertionError("mismatched endpoint must not run"))
    monkeypatch.setattr(recipe_runner, "run_recipe_kernel", runner)
    call["parameters"]["endpoint"] = "OS"
    result = bridge.execute_task_recipe(**call)
    assert result["status"] == "HOST_REPAIR", result
    assert "plan clinical_endpoint" in result["repair_reason"]
    assert "PFS" in result["repair_reason"] and "OS" in result["repair_reason"]
    runner.assert_not_called()
