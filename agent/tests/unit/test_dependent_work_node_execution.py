from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from pca_research_agent.analysis.lifelines_verifier_v1_1 import (
    LifelinesCoxVerifierWorkflowV1_1,
    RuntimeExecutionV1_1,
)
from pca_research_agent.analysis.review import AnalysisReviewService
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.coordinator.dependent_invocation import (
    DependentInvocationError,
    DependentInvocationRegistration,
    DependentWorkNodeInvocationRegistry,
)
from pca_research_agent.coordinator.execution import (
    ExactCurrentPlanSnapshot,
    WorkNodeExecutionReleaseBuilder,
    WorkNodeExecutionReleaseStore,
)
from pca_research_agent.coordinator.input_binding import (
    WorkNodeInputBindingBuilder,
    WorkNodeInputBindingStore,
    WorkNodeIOContractCatalog,
)
from pca_research_agent.planning.dependent_protocol import DependentProtocolError
from pca_research_agent.planning.executor import (
    AnalysisPlanExecutionError,
    AnalysisPlanExecutor,
)
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanEdge,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    WorkNodeStatus,
)
from pca_research_agent.planning.runtime import (
    LockedPlanHistory,
    PlanExecutionError,
    PlanExecutionStore,
    WorkNodeEventType,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.planning.store import ResearchPlanStore
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    write_private,
)
from pca_research_agent.task_completion.adjudication import _work_node_evidence
from tests.unit.test_lifelines_optional_verifier import _create_approved_source
from tests.unit.test_lifelines_optional_verifier_v1_1 import _CountingFakeRuntimeV1_1
from tests.unit.test_plan_execution_runtime import _review_payload

PRODUCER_ID = "work_1111111111111111"
VERIFIER_ID = "work_2222222222222222"


class _CountingBlockedRuntimeV1_1(_CountingFakeRuntimeV1_1):
    def execute(
        self,
        *,
        input_path: Path,
        verifier_script: Path,
        workspace: Path,
    ) -> RuntimeExecutionV1_1:
        execution = super().execute(
            input_path=input_path,
            verifier_script=verifier_script,
            workspace=workspace,
        )
        observed = json.loads(execution.output_path.read_text(encoding="utf-8"))
        observed["primary_hazard_ratio"] = 9.0
        execution.output_path.write_text(
            json.dumps(observed),
            encoding="utf-8",
        )
        return execution


class _Capabilities:
    def __init__(self) -> None:
        production = CapabilityRegistry()
        producer = next(
            item
            for item in production.capabilities()
            if item.capability_id == "pca.survival.tp53_pfs"
            and item.version == "0.1.0"
        )
        verifier = next(
            item
            for item in production.capabilities()
            if item.capability_id == "pca.survival.cox_lifelines_verifier"
            and item.version == "0.1.1"
        )
        self._items = (
            replace(
                producer,
                capability_class="test_analysis",
                network_required=False,
                resource_ids=(),
            ),
            verifier,
        )
        self.registry_sha256 = hashlib.sha256(
            b"m4d-local-pilot-capability-registry"
        ).hexdigest()

    def capabilities(self) -> tuple[Any, ...]:
        return self._items


class _EmptyWorkflowRegistry:
    @staticmethod
    def cli_names() -> tuple[str, ...]:
        return ()


def _node(descriptor: Any, *, work_node_id: str, dependencies: tuple[str, ...]) -> WorkNode:
    return WorkNode(
        work_node_id=work_node_id,
        question_node_id=f"question_{work_node_id[-4:]}",
        question="Synthetic local M4d protocol pilot.",
        capability_class=descriptor.capability_class,
        capability_id=descriptor.capability_id,
        capability_version=descriptor.version,
        maturity=descriptor.maturity.value,
        execution_mode=descriptor.execution_mode.value,
        adapter=descriptor.adapter,
        workflow=descriptor.workflow,
        dependencies=dependencies,
        input_types=descriptor.input_types,
        output_types=descriptor.output_types,
        prerequisites=descriptor.prerequisites,
        validator_ids=descriptor.validator_ids,
        guardrail_ids=descriptor.guardrail_ids,
        network_required=descriptor.network_required,
        approval_status="APPROVED",
        status=WorkNodeStatus.READY,
    )


def _scope(root: Path) -> dict[str, Any]:
    def artifact(artifact_type: str, name: str) -> dict[str, Any]:
        path = root / f"optional-verifier-test/scope/{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        content = canonical_json_bytes(
            {"kind": name},
            error_type=AssertionError,
            error_message="scope fixture is not canonical",
        )
        write_private(path, content)
        return {
            **artifact_reference(
                artifact_type=artifact_type,
                relative_path=path.relative_to(root).as_posix(),
                content=content,
            ),
            "media_type": "application/json",
        }

    return {
        "schema_version": "1.0.0",
        "delivery_scope_contract_id": "delivery_scope_contract_1111111111111111",
        "delivery_scope_version": 1,
        "delivery_scope_contract_artifact": artifact(
            "research_task_delivery_scope_contract", "contract"
        ),
        "delivery_scope_approval_id": "delivery_scope_decision_1111111111111111",
        "delivery_scope_approval_artifact": artifact(
            "research_task_delivery_scope_approval_manifest", "approval"
        ),
        "scope_item_id": "scope_1111111111111111",
        "scope_item_sha256": "2" * 64,
        "required_delivery_item_digests": [],
    }


def _write_local_contract(
    root: Path,
    *,
    producer: Any,
    verifier: Any,
) -> tuple[Path, dict[str, Any]]:
    contract_root = root / "test-contracts"
    contract_root.mkdir(mode=0o700)
    unit = "one patient represented by one sequenced primary tumor sample"
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "io_contract_id": "pca.io.local_test_tp53_to_lifelines",
        "io_contract_version": "1.0.0",
        "io_contract_sha256": "",
        "producer": {
            "capability_id": producer.capability_id,
            "capability_version": producer.version,
            "output_contract": [
                {
                    "artifact_type": "survival_analysis_input_matrix",
                    "semantic_type": "PatientLevelSurvivalMatrix",
                    "media_type": "text/csv",
                    "analysis_unit": unit,
                },
                {
                    "artifact_type": "analysis_statistics",
                    "semantic_type": "RSurvivalStatistics",
                    "media_type": "text/csv",
                    "analysis_unit": unit,
                },
            ],
        },
        "consumer": {
            "capability_id": verifier.capability_id,
            "capability_version": verifier.version,
        },
        "terminal_protocol": "OPTIONAL_VERIFIER",
        "source_bundle_slots": [
            {
                "slot_name": "approved_source_analysis",
                "cardinality": 1,
                "allowed_producer": {
                    "capability_id": producer.capability_id,
                    "capability_version": producer.version,
                },
                "required_producer_terminal": "APPROVED",
                "analysis_unit": unit,
                "artifact_specs": [
                    {
                        "artifact_type": "survival_analysis_input_matrix",
                        "semantic_type": "PatientLevelSurvivalMatrix",
                        "media_type": "text/csv",
                        "cardinality": 1,
                    },
                    {
                        "artifact_type": "analysis_statistics",
                        "semantic_type": "RSurvivalStatistics",
                        "media_type": "text/csv",
                        "cardinality": 1,
                    },
                ],
                "adapter_projection": {
                    "analysis_id_from": "producer_completion.analysis_id"
                },
            }
        ],
        "external_inputs_allowed": False,
        "provenance_classification": "LOCAL_TEST",
    }
    payload["io_contract_sha256"] = hashlib.sha256(
        canonical_json_bytes(
            payload,
            error_type=AssertionError,
            error_message="test contract is not canonical",
        )
    ).hexdigest()
    write_private(
        contract_root / "local_test_tp53_to_lifelines.json",
        canonical_json_bytes(
            payload,
            error_type=AssertionError,
            error_message="test contract is not canonical",
        ),
    )
    return contract_root, payload


def _attach_approved_source_to_plan(
    root: Path,
    *,
    plan: ResearchPlanGraph,
) -> str:
    task_id, analysis_id, _ = _create_approved_source(root)
    assert task_id == plan.task_id
    execution = PlanExecutionStore(root)
    started, _ = execution.start_attempt(plan=plan, work_node_id=PRODUCER_ID)
    analysis_root = root / task_id / "analyses" / analysis_id
    workflow_path = analysis_root / "workflow" / "workflow.json"
    workflow_path.parent.mkdir(mode=0o700)
    workflow = {
        "workflow_id": "pca.survival.tp53_pfs",
        "version": "0.1.0",
    }
    workflow_bytes = canonical_json_bytes(
        workflow,
        error_type=AssertionError,
        error_message="workflow fixture is not canonical",
    )
    write_private(workflow_path, workflow_bytes)
    workflow_reference = {
        **artifact_reference(
            artifact_type="analysis_workflow_contract",
            relative_path=workflow_path.relative_to(root).as_posix(),
            content=workflow_bytes,
        ),
        "media_type": "application/json",
    }
    stage_path = analysis_root / "stage_manifest.json"
    stage = json.loads(stage_path.read_text(encoding="utf-8"))
    stage.update(
        {
            "status": "SCIENTIFIC_REVIEW_REQUIRED",
            "analysis_unit": (
                "one patient represented by one sequenced primary tumor sample"
            ),
            "resource_id": "local.synthetic_tp53_pfs",
            "plan_context": {
                "plan_id": plan.plan_id,
                "plan_version": str(plan.plan_version),
                "work_node_id": PRODUCER_ID,
                "question_node_id": plan.nodes[0].question_node_id,
                "capability_id": plan.nodes[0].capability_id,
                "capability_version": plan.nodes[0].capability_version,
            },
            "artifacts": [*stage["artifacts"], workflow_reference],
        }
    )
    stage_path.write_bytes(
        canonical_json_bytes(
            stage,
            error_type=AssertionError,
            error_message="stage fixture is not canonical",
        )
    )
    (analysis_root / "final_manifest.json").unlink()
    (analysis_root / "final_artifact_index.json").unlink()
    AnalysisReviewService().finalize(
        runs_root=root,
        task_id=task_id,
        analysis_id=analysis_id,
        review_payload=_review_payload(
            task_id=task_id,
            analysis_id=analysis_id,
            stage_sha256=hashlib.sha256(stage_path.read_bytes()).hexdigest(),
        ),
    )
    for path in sorted(analysis_root.rglob("*")):
        path.chmod(0o700 if path.is_dir() else 0o600)
    (root / task_id).chmod(0o700)
    execution.record_execution_succeeded(
        plan=plan,
        work_node_id=PRODUCER_ID,
        attempt_id=started.attempt_id,
        stage_manifest=stage,
    )
    completed = execution.reconcile_analysis_review(
        task_id=task_id,
        analysis_id=analysis_id,
    )
    assert completed.status is WorkNodeRuntimeStatus.COMPLETED
    return analysis_id


@pytest.mark.parametrize(
    (
        "native_status",
        "runtime_type",
        "runtime_status",
        "event_type",
        "trust_failure",
        "pending_recovery",
        "post_terminal_tamper",
        "context_failure",
    ),
    [
        (
            "PASS",
            _CountingFakeRuntimeV1_1,
            WorkNodeRuntimeStatus.COMPLETED,
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            False,
            False,
            False,
            False,
        ),
        (
            "BLOCKED",
            _CountingBlockedRuntimeV1_1,
            WorkNodeRuntimeStatus.BLOCKED,
            WorkNodeEventType.TERMINAL_PROTOCOL_BLOCKED,
            False,
            False,
            False,
            False,
        ),
        (
            "PASS",
            _CountingFakeRuntimeV1_1,
            WorkNodeRuntimeStatus.COMPLETED,
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            False,
            True,
            False,
            False,
        ),
        (
            "PASS",
            _CountingFakeRuntimeV1_1,
            WorkNodeRuntimeStatus.COMPLETED,
            WorkNodeEventType.TERMINAL_PROTOCOL_COMPLETED,
            False,
            False,
            True,
            False,
        ),
        (
            None,
            _CountingFakeRuntimeV1_1,
            WorkNodeRuntimeStatus.RUNNING,
            None,
            True,
            False,
            False,
            False,
        ),
        (
            None,
            _CountingFakeRuntimeV1_1,
            WorkNodeRuntimeStatus.FAILED_RETRYABLE,
            WorkNodeEventType.EXECUTION_FAILED,
            False,
            False,
            False,
            True,
        ),
    ],
)
def test_local_dependent_verifier_crosses_v3_and_is_idempotent(
    tmp_path: Path,
    native_status: str | None,
    runtime_type: type[_CountingFakeRuntimeV1_1],
    runtime_status: WorkNodeRuntimeStatus,
    event_type: WorkNodeEventType | None,
    trust_failure: bool,
    pending_recovery: bool,
    post_terminal_tamper: bool,
    context_failure: bool,
) -> None:
    capabilities = _Capabilities()
    producer_descriptor, verifier_descriptor = capabilities.capabilities()
    producer = _node(producer_descriptor, work_node_id=PRODUCER_ID, dependencies=())
    verifier = _node(
        verifier_descriptor,
        work_node_id=VERIFIER_ID,
        dependencies=(PRODUCER_ID,),
    )
    plan = ResearchPlanGraph(
        schema_version="1.0.0",
        task_id="optional-verifier-test",
        plan_id="plan_1111111111111111",
        plan_version=1,
        graph_id="graph_m4d_local_pilot",
        review_id="review_m4d_local_pilot",
        retrieval_id="retrieval_m4d_local_pilot",
        registry_version="m4d-local-pilot",
        status=PlanStatus.READY,
        next_stage="EXECUTION",
        nodes=(producer, verifier),
        edges=(PlanEdge(source=PRODUCER_ID, target=VERIFIER_ID),),
        global_stop_conditions=("Stop on any identity mismatch.",),
        coverage_budget=CoverageBudget(2, 2, 2, 2),
        warnings=(),
        can_execute=True,
    )
    plan_store = ResearchPlanStore(tmp_path)
    plan_artifact = plan_store.persist(plan)["artifact"]
    analysis_id = _attach_approved_source_to_plan(tmp_path, plan=plan)
    contract_root, contract = _write_local_contract(
        tmp_path,
        producer=producer_descriptor,
        verifier=verifier_descriptor,
    )
    catalog = WorkNodeIOContractCatalog(
        capabilities,  # type: ignore[arg-type]
        contract_root=contract_root,
    )
    execution = PlanExecutionStore(tmp_path)
    history = LockedPlanHistory(
        plan=plan,
        state=execution.state(task_id=plan.task_id, plan_id=plan.plan_id),
        events=execution.events(task_id=plan.task_id, plan_id=plan.plan_id),
    )
    snapshot = ExactCurrentPlanSnapshot(
        delegated_state={},
        approved_scope=SimpleNamespace(),  # type: ignore[arg-type]
        root_plan=plan,
        root_plan_artifact=plan_artifact,
        current_plan=plan,
        current_plan_artifact=plan_artifact,
        lineage_plan_ids=(plan.plan_id,),
        histories=(history,),
    )
    scope = _scope(tmp_path)
    binding_builder = WorkNodeInputBindingBuilder(
        tmp_path,
        capability_registry=capabilities,  # type: ignore[arg-type]
        io_catalog=catalog,
    )
    binding = binding_builder.build(
        snapshot=snapshot,
        consumer_node=verifier,
        scope_binding=scope,
    )
    assert binding["provenance"]["classification"] == "LOCAL_TEST"
    assert binding["dataset_passport_admission"]["status"] == "NOT_REQUIRED"
    binding_store = WorkNodeInputBindingStore(
        tmp_path,
        contract_root=contract_root,
    )
    binding_artifact = binding_store.persist(binding)

    runtime = runtime_type()
    registration = DependentInvocationRegistration(
        capability_id=verifier.capability_id,
        capability_version=verifier.capability_version,
        adapter=str(verifier.adapter),
        io_contract_id=contract["io_contract_id"],
        io_contract_version=contract["io_contract_version"],
        io_contract_sha256=contract["io_contract_sha256"],
        terminal_protocol="OPTIONAL_VERIFIER",
        invocation_kind="SOURCE_ANALYSIS_ID",
        result_artifact_type="optional_cox_verifier_manifest",
        result_schema_version="1.1.0",
        requires_leaf=True,
        factory=lambda: LifelinesCoxVerifierWorkflowV1_1(runtime=runtime),
    )
    invocations = DependentWorkNodeInvocationRegistry((registration,))
    release_builder = WorkNodeExecutionReleaseBuilder(
        tmp_path,
        capability_registry=capabilities,  # type: ignore[arg-type]
        workflow_registry=_EmptyWorkflowRegistry(),  # type: ignore[arg-type]
        io_contract_catalog=catalog,
        input_binding_builder=binding_builder,
        input_binding_store=binding_store,
        dependent_invocation_registry=invocations,
    )
    release_builder.resolve = lambda **_: snapshot  # type: ignore[method-assign]
    release_builder._latest_bound_input_binding = (  # type: ignore[method-assign]
        lambda **_: (binding, binding_artifact)
    )
    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=scope,
    ):
        release = release_builder.build(
            state=SimpleNamespace(
                session=SimpleNamespace(task_id=plan.task_id),
                events=(),
            ),
            work_node_id=VERIFIER_ID,
        )
    assert (release["schema_version"], release["status"]) == (
        "3.0.0",
        "READY_FOR_DEPENDENT_EXECUTION",
    )
    release_artifact = WorkNodeExecutionReleaseStore(tmp_path).persist(release)
    control_state = SimpleNamespace(
        session=SimpleNamespace(task_id=plan.task_id),
        events=(),
    )
    executor = AnalysisPlanExecutor(
        workflow_registry=_EmptyWorkflowRegistry(),  # type: ignore[arg-type]
        capability_registry=capabilities,  # type: ignore[arg-type]
        dependent_invocation_registry=invocations,
        dependent_release_builder_factory=lambda _: release_builder,
    )
    with (
        patch(
            "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
            return_value=scope,
        ),
        patch(
            "pca_research_agent.planning.scope_binding.validate_work_node_scope_binding",
            return_value=SimpleNamespace(),
        ),
        patch(
            "pca_research_agent.planning.scope_binding.load_approved_delivery_scope",
            return_value=SimpleNamespace(),
        ),
        patch(
            "pca_research_agent.planning.scope_binding.build_work_node_scope_binding",
            return_value=scope,
        ),
        patch(
            "pca_research_agent.coordinator.input_binding.WorkNodeInputBindingStore",
            return_value=binding_store,
        ),
        (
            patch(
                "pca_research_agent.coordinator.dependent_invocation.invoke_source_analysis_verifier",
                side_effect=RuntimeError("simulated post-target failure"),
            )
            if trust_failure
            else nullcontext()
        ),
        (
            patch(
                "pca_research_agent.coordinator.dependent_invocation.adopt_source_analysis_verifier",
                side_effect=DependentInvocationError(
                    "DEPENDENT_TERMINAL_TRUST_FAILURE"
                ),
            )
            if trust_failure
            else nullcontext()
        ),
        (
            patch(
                "pca_research_agent.planning.executor."
                "DependentProtocolStore.persist_context",
                side_effect=DependentProtocolError(
                    "DEPENDENT_PROTOCOL_ARTIFACT_UNAVAILABLE"
                ),
            )
            if context_failure
            else nullcontext()
        ),
    ):
        if context_failure or trust_failure:
            with pytest.raises(AnalysisPlanExecutionError) as caught:
                executor.execute_dependent_released(
                    runs_root=tmp_path,
                    control_state=control_state,  # type: ignore[arg-type]
                    execution_release_id=str(release["execution_release_id"]),
                    execution_release_artifact=release_artifact,
                )
            first = second = None
        elif pending_recovery:
            with (
                patch.object(
                    executor,
                    "_finalize_dependent_terminal",
                    side_effect=RuntimeError("simulated crash after target rename"),
                ),
                pytest.raises(AnalysisPlanExecutionError) as interrupted_error,
            ):
                executor.execute_dependent_released(
                    runs_root=tmp_path,
                    control_state=control_state,  # type: ignore[arg-type]
                    execution_release_id=str(release["execution_release_id"]),
                    execution_release_artifact=release_artifact,
                )
            assert interrupted_error.value.code == (
                "DEPENDENT_TERMINAL_FINALIZATION_FAILED"
            )
            interrupted_state = execution.state(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            interrupted_events = execution.events(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            probed = executor.inspect_dependent_terminal(
                runs_root=tmp_path,
                control_state=control_state,  # type: ignore[arg-type]
                execution_release_id=str(release["execution_release_id"]),
                execution_release_artifact=release_artifact,
            )
            assert probed["status"] == "PASS"
            first = executor.execute_dependent_released(
                runs_root=tmp_path,
                control_state=control_state,  # type: ignore[arg-type]
                execution_release_id=str(release["execution_release_id"]),
                execution_release_artifact=release_artifact,
            )
            second = executor.execute_dependent_released(
                runs_root=tmp_path,
                control_state=control_state,  # type: ignore[arg-type]
                execution_release_id=str(release["execution_release_id"]),
                execution_release_artifact=release_artifact,
            )
        else:
            first = executor.execute_dependent_released(
                runs_root=tmp_path,
                control_state=control_state,  # type: ignore[arg-type]
                execution_release_id=str(release["execution_release_id"]),
                execution_release_artifact=release_artifact,
            )
            second = executor.execute_dependent_released(
                runs_root=tmp_path,
                control_state=control_state,  # type: ignore[arg-type]
                execution_release_id=str(release["execution_release_id"]),
                execution_release_artifact=release_artifact,
            )
        if post_terminal_tamper:
            assert first is not None
            manifest_path = (
                tmp_path
                / plan.task_id
                / "analyses"
                / analysis_id
                / "optional_verifiers"
                / "lifelines"
                / str(first["verification_id"])
                / "optional_verifier_manifest.json"
            )
            manifest_path.write_bytes(
                manifest_path.read_bytes().replace(
                    b'"status":"PASS"',
                    b'"status":"BLOCKED"',
                )
            )
            with pytest.raises(PlanExecutionError):
                execution.state(task_id=plan.task_id, plan_id=plan.plan_id)
            terminal_state = None
            events = ()
        else:
            terminal_state = execution.state(
                task_id=plan.task_id,
                plan_id=plan.plan_id,
            )
            events = execution.events(task_id=plan.task_id, plan_id=plan.plan_id)

    if context_failure:
        assert caught.value.code == "DEPENDENT_PROTOCOL_ARTIFACT_UNAVAILABLE"
        assert runtime.calls == 0
        assert terminal_state.node(VERIFIER_ID).status is (
            WorkNodeRuntimeStatus.FAILED_RETRYABLE
        )
        assert [item.event_type for item in events] == [
            WorkNodeEventType.EXECUTION_STARTED,
            WorkNodeEventType.EXECUTION_SUCCEEDED,
            WorkNodeEventType.REVIEW_APPROVED,
            WorkNodeEventType.EXECUTION_STARTED,
            WorkNodeEventType.EXECUTION_FAILED,
        ]
        return

    if trust_failure:
        assert caught.value.code == "DEPENDENT_TERMINAL_TRUST_FAILURE"
        assert runtime.calls == 0
        assert terminal_state.node(VERIFIER_ID).status is WorkNodeRuntimeStatus.RUNNING
        assert [item.event_type for item in events] == [
            WorkNodeEventType.EXECUTION_STARTED,
            WorkNodeEventType.EXECUTION_SUCCEEDED,
            WorkNodeEventType.REVIEW_APPROVED,
            WorkNodeEventType.EXECUTION_STARTED,
        ]
        return

    if pending_recovery:
        assert terminal_state is not None
        assert interrupted_state.node(VERIFIER_ID).status is (
            WorkNodeRuntimeStatus.RUNNING
        )
        assert [item.event_type for item in interrupted_events] == [
            WorkNodeEventType.EXECUTION_STARTED,
            WorkNodeEventType.EXECUTION_SUCCEEDED,
            WorkNodeEventType.REVIEW_APPROVED,
            WorkNodeEventType.EXECUTION_STARTED,
        ]

    if post_terminal_tamper:
        assert runtime.calls == 1
        return

    assert first is not None and second is not None
    assert terminal_state is not None
    assert first == second
    assert first["status"] == native_status
    assert runtime.calls == 1
    assert terminal_state.node(VERIFIER_ID).status is runtime_status
    assert terminal_state.node(VERIFIER_ID).completion_artifact is None
    assert [item.event_type for item in events] == [
        WorkNodeEventType.EXECUTION_STARTED,
        WorkNodeEventType.EXECUTION_SUCCEEDED,
        WorkNodeEventType.REVIEW_APPROVED,
        WorkNodeEventType.EXECUTION_STARTED,
        event_type,
    ]
    assert str(first["analysis_id"]) == analysis_id
    coverage = _work_node_evidence(
        tmp_path,
        scope={
            "question_node_id": verifier.question_node_id,
            "scope_item_id": scope["scope_item_id"],
            "required_capability_classes": [verifier.capability_class],
        },
        head=plan,
        head_row={
            "work_nodes": [
                {
                    "work_node_id": VERIFIER_ID,
                    "runtime_status": runtime_status.value,
                    "completion_artifact": None,
                    "completion_source_plan_id": None,
                    "inherited_completion": False,
                }
            ]
        },
        plans={plan.plan_id: plan},
        lineage_rows=({"plan_id": plan.plan_id},),
    )
    assert coverage[0]["judgement"] == "UNSATISFIED"
    assert coverage[0]["reason_codes"] == [
        (
            "APPROVED_ANALYSIS_COMPLETION_MISSING"
            if runtime_status is WorkNodeRuntimeStatus.COMPLETED
            else "WORK_NODE_NOT_COMPLETED"
        )
    ]
