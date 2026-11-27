from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pca_research_agent.analysis.registry import (
    AnalysisWorkflowRegistry,
    AnalysisWorkflowRegistryError,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.coordinator.input_binding import (
    WorkNodeInputBindingBuilder,
    WorkNodeInputBindingError,
    WorkNodeInputBindingStore,
    WorkNodeIOContractCatalog,
)
from pca_research_agent.coordinator.models import ControlAction
from pca_research_agent.coordinator.service import ResearchTaskCoordinator
from pca_research_agent.coordinator.store import ResearchTaskControlStore
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanEdge,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
)
from pca_research_agent.planning.runtime import RuntimeArtifactReference
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    write_private,
)


def _content(payload: dict[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="fixture is not canonical",
    )


def _artifact(
    root: Path,
    relative_path: str,
    *,
    artifact_type: str,
    payload: dict[str, Any] | None = None,
    content: bytes | None = None,
    media_type: str = "application/json",
) -> dict[str, Any]:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    path.parent.chmod(0o700)
    raw = content if content is not None else _content(payload or {})
    write_private(path, raw)
    return {
        **artifact_reference(
            artifact_type=artifact_type,
            relative_path=relative_path,
            content=raw,
        ),
        "media_type": media_type,
    }


def _node(
    *,
    work_node_id: str,
    capability_id: str,
    capability_version: str,
    adapter: str,
    dependencies: tuple[str, ...],
) -> WorkNode:
    return WorkNode(
        work_node_id=work_node_id,
        question_node_id=f"question_{work_node_id[-4:]}",
        question="Synthetic binding test",
        capability_class="survival_result_verification",
        capability_id=capability_id,
        capability_version=capability_version,
        maturity="EXPERIMENTAL",
        execution_mode="LOCAL_PYTHON",
        adapter=adapter,
        workflow=None,
        dependencies=dependencies,
        input_types=("descriptive-only",),
        output_types=("descriptive-only",),
        prerequisites=(),
        validator_ids=(),
        guardrail_ids=(),
        network_required=True,
        approval_status="APPROVED",
        status=WorkNodeStatus.READY,
    )


def _fixture(
    root: Path,
    *,
    analysis_unit: str = "one patient represented by one sequenced primary tumor sample",
    duplicate_matrix: bool = False,
    resource_id: str | None = "cbioportal.prad_tcga_pan_can_atlas_2018",
) -> tuple[WorkNodeInputBindingBuilder, Any, WorkNode, dict[str, Any]]:
    task_id = "task-binding"
    task_root = root / task_id
    task_root.mkdir(mode=0o700)
    producer = _node(
        work_node_id="work_1111111111111111",
        capability_id="pca.survival.tp53_pfs",
        capability_version="0.1.0",
        adapter="pca_research_agent.analysis.tp53_pfs.Tp53PfsSurvivalWorkflow",
        dependencies=(),
    )
    consumer = _node(
        work_node_id="work_2222222222222222",
        capability_id="pca.survival.cox_lifelines_verifier",
        capability_version="0.1.1",
        adapter=(
            "pca_research_agent.analysis.lifelines_verifier_v1_1."
            "LifelinesCoxVerifierWorkflowV1_1"
        ),
        dependencies=(producer.work_node_id,),
    )
    plan = ResearchPlanGraph(
        schema_version="1.0.0",
        task_id=task_id,
        plan_id="plan_1111111111111111",
        plan_version=1,
        graph_id="graph_binding",
        review_id="review_binding",
        retrieval_id="retrieval_binding",
        registry_version="test-registry-v1",
        status=PlanStatus.READY,
        next_stage="EXECUTION",
        nodes=(producer, consumer),
        edges=(PlanEdge(source=producer.work_node_id, target=consumer.work_node_id),),
        global_stop_conditions=("Stop on mismatch",),
        coverage_budget=CoverageBudget(2, 2, 2, 2),
        warnings=(),
        can_execute=True,
    )
    plan_artifact = _artifact(
        root,
        f"{task_id}/plans/{plan.plan_id}/research_plan_graph.json",
        artifact_type="research_plan_graph",
        payload=plan.to_dict(),
    )
    workflow_ref = _artifact(
        root,
        f"{task_id}/analyses/analysis_1111111111111111/workflow/workflow.json",
        artifact_type="analysis_workflow_contract",
        payload={"workflow_id": producer.capability_id, "version": producer.capability_version},
    )
    matrix_ref = _artifact(
        root,
        f"{task_id}/analyses/analysis_1111111111111111/inputs/patient_survival.csv",
        artifact_type="survival_analysis_input_matrix",
        content=b"patient_id,time,event\nP1,10,1\n",
        media_type="text/csv",
    )
    statistics_ref = _artifact(
        root,
        f"{task_id}/analyses/analysis_1111111111111111/results/statistics.csv",
        artifact_type="analysis_statistics",
        content=b"term,estimate\ntp53,1.2\n",
        media_type="text/csv",
    )
    artifacts = [workflow_ref, matrix_ref, statistics_ref]
    if duplicate_matrix:
        artifacts.append(
            _artifact(
                root,
                f"{task_id}/analyses/analysis_1111111111111111/inputs/patient_survival_copy.csv",
                artifact_type="survival_analysis_input_matrix",
                content=b"patient_id,time,event\nP1,10,1\n",
                media_type="text/csv",
            )
        )
    stage_payload: dict[str, Any] = {
        "analysis_id": "analysis_1111111111111111",
        "workflow_id": producer.capability_id,
        "workflow_version": producer.capability_version,
        "analysis_unit": analysis_unit,
        "artifacts": artifacts,
    }
    if resource_id is not None:
        stage_payload["resource_id"] = resource_id
    stage_ref = _artifact(
        root,
        f"{task_id}/analyses/analysis_1111111111111111/stage_manifest.json",
        artifact_type="analysis_stage_manifest",
        payload=stage_payload,
    )
    final_ref = _artifact(
        root,
        f"{task_id}/analyses/analysis_1111111111111111/final_manifest.json",
        artifact_type="analysis_final_manifest",
        payload={
            "analysis_id": stage_payload["analysis_id"],
            "status": "APPROVED",
            "stage_manifest_sha256": stage_ref["sha256"],
        },
    )
    final_index_ref = _artifact(
        root,
        f"{task_id}/analyses/analysis_1111111111111111/final_artifact_index.json",
        artifact_type="analysis_final_artifact_index",
        payload={"analysis_id": stage_payload["analysis_id"], "files": [final_ref]},
    )
    completion_ref = _artifact(
        root,
        f"{task_id}/plans/{plan.plan_id}/execution/completions/{producer.work_node_id}/work_node_completion.json",
        artifact_type="work_node_completion",
        payload={
            "plan_id": plan.plan_id,
            "plan_version": plan.plan_version,
            "work_node_id": producer.work_node_id,
            "capability_id": producer.capability_id,
            "capability_version": producer.capability_version,
            "analysis_id": stage_payload["analysis_id"],
            "stage_manifest": stage_ref,
            "final_manifest": final_ref,
            "final_artifact_index": final_index_ref,
            "outcome": "APPROVED",
        },
    )

    producer_runtime = SimpleNamespace(
        completion_artifact=RuntimeArtifactReference.from_dict(completion_ref)
    )
    state = SimpleNamespace(node=lambda work_node_id: producer_runtime)
    history = SimpleNamespace(plan=plan, state=state, events=())
    snapshot = SimpleNamespace(
        current_plan=plan,
        current_plan_artifact=plan_artifact,
        lineage_plan_ids=(plan.plan_id,),
        current_history=history,
        histories=(history,),
    )
    registry = CapabilityRegistry()
    builder = WorkNodeInputBindingBuilder(root, capability_registry=registry)
    builder._plans = SimpleNamespace(  # type: ignore[attr-defined]
        load_with_artifact=lambda **_: (plan, plan_artifact)
    )
    return builder, snapshot, consumer, matrix_ref


def _bootstrapped_control(root: Path, *, task_id: str) -> ResearchTaskControlStore:
    control = ResearchTaskControlStore(root)
    control.start_session(task_id=task_id, raw_request="Synthetic binding question")
    actions = (
        ControlAction.DECOMPOSE,
        ControlAction.FOCUS_SELECT,
        ControlAction.COMPILE_FOCUSED_PLAN,
    )
    for index, action in enumerate(actions, start=1):
        artifact = _artifact(
            root,
            f"{task_id}/bootstrap/{index}.json",
            artifact_type="bootstrap_fixture",
            payload={"action": action.value},
        )
        options: dict[str, str] = {}
        if action is ControlAction.COMPILE_FOCUSED_PLAN:
            options["decision_recorded_at_utc"] = "2026-08-12T12:00:00Z"
        else:
            options["provider_config_identity_sha256"] = "9" * 64
        with control.transaction(task_id) as transaction:
            intent = transaction.append_action_intent(
                action_type=action,
                payload_sha256=str(index) * 64,
                **options,
            )
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type="bootstrap_fixture",
                child_result_id=f"bootstrap_{index}",
                child_artifact=artifact,
            )
    return control


def test_catalog_is_execution_free_and_does_not_register_verifier() -> None:
    registry = CapabilityRegistry()
    catalog = WorkNodeIOContractCatalog(registry)

    contract = catalog.for_consumer(
        "pca.survival.cox_lifelines_verifier",
        "0.1.1",
    )
    assert contract["terminal_protocol"] == "OPTIONAL_VERIFIER"
    assert "factory" not in repr(contract)
    with pytest.raises(AnalysisWorkflowRegistryError):
        AnalysisWorkflowRegistry(registry).by_capability(
            "pca.survival.cox_lifelines_verifier",
            "0.1.1",
        )


def _contract_payload() -> dict[str, Any]:
    path = (
        Path(__file__).resolve().parents[2]
        / "contracts"
        / "work_node_io"
        / "tp53_pfs_to_lifelines_v1_1.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _rehash_contract(payload: dict[str, Any]) -> dict[str, Any]:
    payload["io_contract_sha256"] = ""
    payload["io_contract_sha256"] = hashlib.sha256(_content(payload)).hexdigest()
    return payload


def _write_contract(root: Path, name: str, payload: dict[str, Any]) -> None:
    root.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_private(root / name, _content(payload))


@pytest.mark.parametrize("invalid_shape", ("external", "slot", "artifact"))
def test_catalog_rejects_unsupported_m4c_shapes(
    tmp_path: Path,
    invalid_shape: str,
) -> None:
    payload = _contract_payload()
    if invalid_shape == "external":
        payload["external_inputs_allowed"] = True
    elif invalid_shape == "slot":
        payload["source_bundle_slots"][0]["cardinality"] = 2
    else:
        payload["source_bundle_slots"][0]["artifact_specs"][0][
            "cardinality"
        ] = 2
    _write_contract(tmp_path, "invalid.json", _rehash_contract(payload))

    with pytest.raises(
        WorkNodeInputBindingError,
        match="supports",
    ) as caught:
        WorkNodeIOContractCatalog(
            CapabilityRegistry(),
            contract_root=tmp_path,
        )

    assert caught.value.code == "M4C_CONTRACT_NOT_SUPPORTED"


def test_catalog_rejects_conflicting_semantics_across_consumers(
    tmp_path: Path,
) -> None:
    registry = CapabilityRegistry()
    first = _contract_payload()
    second = deepcopy(first)
    alternate = next(
        descriptor
        for descriptor in registry.capabilities()
        if descriptor.capability_id
        not in {
            first["producer"]["capability_id"],
            first["consumer"]["capability_id"],
        }
    )
    second["io_contract_id"] = "pca.io.conflicting_semantics"
    second["consumer"] = {
        "capability_id": alternate.capability_id,
        "capability_version": alternate.version,
    }
    second["producer"]["output_contract"][0]["semantic_type"] = (
        "ConflictingPatientMatrix"
    )
    second["source_bundle_slots"][0]["artifact_specs"][0][
        "semantic_type"
    ] = "ConflictingPatientMatrix"
    _write_contract(tmp_path, "first.json", first)
    _write_contract(tmp_path, "second.json", _rehash_contract(second))

    with pytest.raises(WorkNodeInputBindingError) as caught:
        WorkNodeIOContractCatalog(registry, contract_root=tmp_path)

    assert caught.value.code == "M4C_CONTRACT_NOT_SUPPORTED"


def test_real_public_contract_binds_types_but_requires_dataset_passport(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)

    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )

    assert binding["binding_status"] == "PASS"
    assert binding["provenance"]["classification"] == "REGISTERED_PUBLIC"
    assert binding["dataset_passport_admission"]["status"] == (
        "REQUIRED_BUT_UNAVAILABLE"
    )
    assert [
        item["semantic_type"]
        for item in binding["source_bundle_bindings"][0]["selected_artifacts"]
    ] == ["PatientLevelSurvivalMatrix", "RSurvivalStatistics"]


def test_duplicate_artifact_and_analysis_unit_mismatch_block_without_guessing(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(
        tmp_path,
        analysis_unit="one specimen",
        duplicate_matrix=True,
    )

    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )

    assert binding["binding_status"] == "BLOCKED"
    assert set(binding["validation_receipt"]["blocker_codes"]) == {
        "ANALYSIS_UNIT_MISMATCH",
        "PRODUCER_ARTIFACT_SEMANTIC_MISMATCH",
        "REQUIRED_PRODUCER_ARTIFACT_CARDINALITY_MISMATCH",
    }


def test_missing_provenance_is_unknown_but_still_requires_passport(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path, resource_id=None)

    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )

    assert binding["binding_status"] == "PASS"
    assert binding["provenance"]["classification"] == "UNKNOWN"
    assert binding["dataset_passport_admission"]["status"] == (
        "REQUIRED_BUT_UNAVAILABLE"
    )


def test_conflicting_public_provenance_blocks_binding(tmp_path: Path) -> None:
    builder, snapshot, consumer, _ = _fixture(
        tmp_path,
        resource_id="public.dataset.not_declared.by.producer",
    )

    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )

    assert binding["binding_status"] == "BLOCKED"
    assert "PRODUCER_PROVENANCE_CONFLICT" in binding["validation_receipt"][
        "blocker_codes"
    ]


def test_multiple_direct_dependencies_block_without_plan_order_selection(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)
    changed_consumer = replace(
        consumer,
        dependencies=(consumer.dependencies[0], "work_3333333333333333"),
    )
    changed_plan = replace(
        snapshot.current_plan,
        nodes=(snapshot.current_plan.nodes[0], changed_consumer),
    )
    changed_snapshot = SimpleNamespace(
        current_plan=changed_plan,
        current_plan_artifact=snapshot.current_plan_artifact,
        lineage_plan_ids=snapshot.lineage_plan_ids,
        current_history=snapshot.current_history,
        histories=snapshot.histories,
    )

    binding = builder.build(
        snapshot=changed_snapshot,
        consumer_node=changed_consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )

    assert binding["binding_status"] == "BLOCKED"
    assert binding["source_bundle_bindings"] == []
    assert binding["validation_receipt"]["blocker_codes"] == [
        "DEPENDENCY_CARDINALITY_MISMATCH"
    ]


def test_descriptor_input_names_cannot_replace_a_typed_contract(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)
    producer = snapshot.current_plan.nodes[0]
    changed_consumer = replace(
        consumer,
        capability_id=producer.capability_id,
        capability_version=producer.capability_version,
        input_types=producer.output_types,
    )

    with pytest.raises(WorkNodeInputBindingError) as caught:
        builder.build(
            snapshot=snapshot,
            consumer_node=changed_consumer,
            scope_binding={"scope_item_id": "scope_1111111111111111"},
        )

    assert caught.value.code == "TYPED_INPUT_CONTRACT_REQUIRED"


def test_binding_store_is_idempotent_and_deep_verifies_selected_bytes(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, matrix_ref = _fixture(tmp_path)
    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )
    store = WorkNodeInputBindingStore(tmp_path)

    first = store.persist(binding)
    second = store.persist(binding)
    loaded, reference = store.load(
        task_id="task-binding",
        binding_id=binding["work_node_input_binding_id"],
    )

    assert first == second == reference
    assert loaded == binding
    matrix_path = tmp_path / matrix_ref["relative_path"]
    matrix_path.write_bytes(matrix_path.read_bytes() + b"P2,12,0\n")
    with pytest.raises(WorkNodeInputBindingError, match="changed"):
        store.load(
            task_id="task-binding",
            binding_id=binding["work_node_input_binding_id"],
        )


def test_binding_store_reconstructs_frozen_plan_relations_before_write(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)
    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )
    forged = deepcopy(binding)
    forged["source_bundle_bindings"][0]["producer_plan_registry_version"] = (
        "forged-registry-version"
    )
    forged["work_node_input_binding_id"] = ""
    forged["work_node_input_binding_id"] = (
        "input_binding_" + hashlib.sha256(_content(forged)).hexdigest()[:16]
    )

    with pytest.raises(WorkNodeInputBindingError) as caught:
        WorkNodeInputBindingStore(tmp_path).persist(forged)

    assert caught.value.code == "INPUT_BINDING_UNTRUSTED"


def test_binding_store_rejects_forged_selected_analysis_unit(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)
    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )
    forged = deepcopy(binding)
    forged["source_bundle_bindings"][0]["selected_artifacts"][0][
        "producer_analysis_unit"
    ] = "one specimen"
    forged["work_node_input_binding_id"] = ""
    forged["work_node_input_binding_id"] = (
        "input_binding_" + hashlib.sha256(_content(forged)).hexdigest()[:16]
    )

    with pytest.raises(WorkNodeInputBindingError) as caught:
        WorkNodeInputBindingStore(tmp_path).persist(forged)

    assert caught.value.code == "INPUT_BINDING_UNTRUSTED"


def test_binding_store_checks_provenance_when_blocked_source_is_absent(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)
    binding = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )
    forged = deepcopy(binding)
    forged["binding_status"] = "BLOCKED"
    forged["source_bundle_bindings"] = []
    forged["provenance"] = {
        "classification": "REGISTERED_PUBLIC",
        "resource_ids": ["forged.public.dataset"],
        "source": "IO_CONTRACT_AND_VERIFIED_STAGE",
    }
    forged["validation_receipt"]["blocker_codes"] = [
        "DEPENDENCY_COMPLETION_ABSENT"
    ]
    forged["work_node_input_binding_id"] = ""
    forged["work_node_input_binding_id"] = (
        "input_binding_" + hashlib.sha256(_content(forged)).hexdigest()[:16]
    )

    with pytest.raises(WorkNodeInputBindingError) as caught:
        WorkNodeInputBindingStore(tmp_path).persist(forged)

    assert caught.value.code == "INPUT_BINDING_UNTRUSTED"


def test_mismatched_orphan_recovery_preserves_bytes_and_writes_no_second_bundle(
    tmp_path: Path,
) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)
    candidate = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )
    binding_id = candidate["work_node_input_binding_id"]
    store_root = tmp_path / "task-binding" / "work_node_input_bindings"
    store_root.mkdir(mode=0o700)
    bundle_root = store_root / binding_id
    bundle_root.mkdir(mode=0o700)
    forged = deepcopy(candidate)
    forged["source_bundle_bindings"][0]["producer_plan_registry_version"] = (
        "forged-registry-version"
    )
    forged_bytes = _content(forged)
    write_private(bundle_root / "work_node_input_binding.json", forged_bytes)
    control = _bootstrapped_control(tmp_path, task_id="task-binding")
    store = WorkNodeInputBindingStore(tmp_path)
    coordinator = ResearchTaskCoordinator.__new__(ResearchTaskCoordinator)
    coordinator._control = control
    coordinator._execution_releases = SimpleNamespace(
        build_input_binding_candidate=lambda **_: candidate
    )
    coordinator._input_binding_store = store

    def project(state: Any) -> dict[str, Any]:
        pending = state.pending_action_intent is not None
        return {
            "next_action": ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS.value,
            "permissions": {
                "control_bind_dependent_work_node_inputs": not pending,
                "control_resume_interrupted_action": pending,
            },
            "next_action_context": {
                "plan_id": candidate["plan_id"],
                "work_node_id": candidate["consumer_work_node_id"],
            },
        }

    coordinator._project_state = project
    initial_revision = control.state("task-binding").control_revision
    for expected_revision in (initial_revision, initial_revision + 1):
        result = coordinator.advance(
            task_id="task-binding",
            expected_control_revision=expected_revision,
            action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
        )
        assert result["status"] == "RECOVERY_REQUIRED"
        assert result["blockers"][0]["code"] == (
            "INPUT_BINDING_IDENTITY_MISMATCH"
        )

    final_state = control.state("task-binding")
    assert final_state.control_revision == initial_revision + 1
    assert final_state.pending_action_intent is not None
    assert (bundle_root / "work_node_input_binding.json").read_bytes() == forged_bytes
    assert [path.name for path in bundle_root.parent.iterdir() if path.is_dir()] == [
        binding_id
    ]


def test_binding_identity_changes_with_plan_execution_head(tmp_path: Path) -> None:
    builder, snapshot, consumer, _ = _fixture(tmp_path)
    first = builder.build(
        snapshot=snapshot,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )
    event = SimpleNamespace(
        event_id="plan_event_1111111111111111",
        to_dict=lambda: {"event_id": "plan_event_1111111111111111"},
    )
    changed_history = SimpleNamespace(
        plan=snapshot.current_plan,
        state=snapshot.current_history.state,
        events=(event,),
    )
    changed = SimpleNamespace(
        current_plan=snapshot.current_plan,
        current_plan_artifact=snapshot.current_plan_artifact,
        lineage_plan_ids=snapshot.lineage_plan_ids,
        current_history=changed_history,
        histories=(changed_history,),
    )
    second = builder.build(
        snapshot=changed,
        consumer_node=consumer,
        scope_binding={"scope_item_id": "scope_1111111111111111"},
    )

    assert first["work_node_input_binding_id"] != second["work_node_input_binding_id"]
    assert second["plan_execution_event_head_sha256"] == hashlib.sha256(
        _content({"event_id": "plan_event_1111111111111111"})
    ).hexdigest()
