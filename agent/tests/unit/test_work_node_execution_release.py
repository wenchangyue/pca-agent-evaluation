from __future__ import annotations

import hashlib
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.coordinator.dependent_invocation import (
    DependentInvocationRegistration,
    DependentWorkNodeInvocationRegistry,
)
from pca_research_agent.coordinator.execution import (
    CoordinatorExecutionError,
    WorkNodeExecutionReleaseBuilder,
    WorkNodeExecutionReleaseStore,
    validate_execution_release_identity,
)
from pca_research_agent.coordinator.input_binding import (
    WorkNodeInputBindingError,
    WorkNodeIOContractCatalog,
)
from pca_research_agent.coordinator.models import (
    ControlAction,
    ControlEventKind,
)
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
    derive_root_plan_series_id,
    work_node_sha256,
)
from pca_research_agent.planning.runtime import (
    PlanExecutionStore,
    WorkNodeEventType,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def _artifact(artifact_type: str, filename: str) -> dict[str, object]:
    return {
        "artifact_type": artifact_type,
        "relative_path": f"task-1/{filename}",
        "sha256": "1" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }


def _release() -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "1.0.0",
        "execution_release_id": "",
        "status": "READY_FOR_ROOT_EXECUTION",
        "blocker_codes": [],
        "task_id": "task-1",
        "plan_id": "plan_0123456789abcdef",
        "plan_version": 1,
        "plan_artifact": _artifact(
            "research_plan_graph",
            "plans/plan_0123456789abcdef/research_plan_graph.json",
        ),
        "lineage_plan_ids": ["plan_0123456789abcdef"],
        "execution_event_count": 0,
        "execution_event_head_id": None,
        "execution_event_head_sha256": None,
        "work_node_id": "work_0123456789abcdef",
        "work_node_sha256": "2" * 64,
        "capability_id": "pca.test.synthetic",
        "capability_version": "0.1.0",
        "adapter": "tests.SyntheticWorkflow",
        "capability_registry_sha256": "3" * 64,
        "analysis_workflow_registry_sha256": "4" * 64,
        "scope_binding": {
            "schema_version": "1.0.0",
            "delivery_scope_contract_id": (
                "delivery_scope_contract_0123456789abcdef"
            ),
            "delivery_scope_version": 1,
            "delivery_scope_contract_artifact": _artifact(
                "research_task_delivery_scope_contract",
                "delivery_scope/contract.json",
            ),
            "delivery_scope_approval_id": (
                "delivery_scope_decision_0123456789abcdef"
            ),
            "delivery_scope_approval_artifact": _artifact(
                "research_task_delivery_scope_approval_manifest",
                "delivery_scope/approval.json",
            ),
            "scope_item_id": "scope_0123456789abcdef",
            "scope_item_sha256": "5" * 64,
            "required_delivery_item_digests": [],
        },
        "attempt_number_to_claim": 1,
        "dependency_completion_artifacts": [],
        "input_types": ["research_question"],
        "output_types": ["analysis_stage"],
        "execution_constraints": [],
        "dataset_passport_admission": {
            "status": "NOT_REQUIRED",
            "intended_use": None,
            "dataset_passport_artifact": None,
        },
        "input_disposition": {
            "input_disposition_id": "input_disposition_0123456789abcdef",
            "status": "ROOT_EXTERNAL_INPUTS",
            "completed_dependency_work_node_ids": [],
        },
        "retry_authorization": None,
    }
    digest = hashlib.sha256(
        canonical_json_bytes(
            payload,
            error_type=AssertionError,
            error_message="fixture failed",
        )
    ).hexdigest()
    payload["execution_release_id"] = f"execution_release_{digest[:16]}"
    return payload


def _root_plan() -> ResearchPlanGraph:
    node = WorkNode(
        work_node_id="work_0123456789abcdef",
        question_node_id="question_1",
        question="Synthetic local analysis",
        capability_class="test_analysis",
        capability_id="pca.test.synthetic",
        capability_version="0.1.0",
        maturity="EXPERIMENTAL",
        execution_mode="LOCAL_PYTHON",
        adapter="tests.SyntheticWorkflow",
        workflow="pca.test.synthetic",
        dependencies=(),
        input_types=("research_question",),
        output_types=("analysis_stage",),
        prerequisites=(),
        validator_ids=("test-validator",),
        guardrail_ids=("test-guardrail",),
        network_required=False,
        approval_status="APPROVED",
        status=WorkNodeStatus.READY,
    )
    return ResearchPlanGraph(
        schema_version="1.0.0",
        task_id="task-1",
        plan_id="plan_0123456789abcdef",
        plan_version=1,
        graph_id="graph_test",
        review_id="review_test",
        retrieval_id="retrieval_test",
        registry_version="test",
        status=PlanStatus.READY,
        next_stage="EXECUTION",
        nodes=(node,),
        edges=(),
        global_stop_conditions=("Stop on failed validation.",),
        coverage_budget=CoverageBudget(1, 1, 1, 1),
        warnings=(),
        can_execute=True,
    )


class _FakePlanStore:
    def __init__(self, plans: tuple[ResearchPlanGraph, ...]) -> None:
        self._plans = plans

    def lineage_read_lock(self, *, task_id: str) -> nullcontext[None]:
        assert task_id == "task-1"
        return nullcontext()

    def plans(self, *, task_id: str) -> tuple[ResearchPlanGraph, ...]:
        assert task_id == "task-1"
        return self._plans

    def is_superseded(self, *, task_id: str, plan_id: str) -> bool:
        assert task_id == "task-1"
        return any(plan.parent_plan_id == plan_id for plan in self._plans)


def test_release_schema_and_content_identity_are_closed() -> None:
    payload = _release()
    builder = WorkNodeExecutionReleaseBuilder.__new__(
        WorkNodeExecutionReleaseBuilder
    )
    builder._schema_path = (  # type: ignore[attr-defined]
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "work_node_execution_release.schema.json"
    )

    builder._validate_release(payload)  # type: ignore[attr-defined]
    validate_execution_release_identity(payload)

    changed = dict(payload)
    changed["attempt_number_to_claim"] = 2
    with pytest.raises(
        CoordinatorExecutionError,
        match="deterministic replay",
    ):
        validate_execution_release_identity(changed)


def test_release_builder_does_not_load_io_catalog_at_construction(
    tmp_path: Path,
) -> None:
    with patch(
        "pca_research_agent.coordinator.execution.WorkNodeIOContractCatalog",
        side_effect=AssertionError("Catalog must be lazy"),
    ) as catalog:
        builder = WorkNodeExecutionReleaseBuilder(tmp_path)

    assert builder._io_contracts is None  # type: ignore[attr-defined]
    catalog.assert_not_called()


def test_release_v1_rejects_v2_only_status_and_fields() -> None:
    builder = WorkNodeExecutionReleaseBuilder.__new__(
        WorkNodeExecutionReleaseBuilder
    )
    builder._schema_path = (  # type: ignore[attr-defined]
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "work_node_execution_release.schema.json"
    )
    with_v2_field = _release()
    with_v2_field["dependent_execution_enabled"] = False
    with pytest.raises(CoordinatorExecutionError):
        builder._validate_release(with_v2_field)  # type: ignore[attr-defined]

    with_v2_status = _release()
    with_v2_status["status"] = "DEPENDENCY_INPUTS_BOUND"
    with pytest.raises(CoordinatorExecutionError):
        builder._validate_release(with_v2_status)  # type: ignore[attr-defined]


def test_dependent_release_v2_is_a_non_executable_preview() -> None:
    payload = _release()
    payload.update(
        {
            "schema_version": "2.0.0",
            "status": "DEPENDENCY_INPUTS_BOUND",
            "dependency_completion_artifacts": [
                _artifact("work_node_completion", "completion.json")
            ],
            "input_disposition": {
                "input_disposition_id": "input_disposition_0123456789abcdef",
                "status": "DEPENDENCY_INPUTS_BOUND",
                "completed_dependency_work_node_ids": [
                    "work_1111111111111111"
                ],
            },
            "work_node_input_binding_id": "input_binding_0123456789abcdef",
            "work_node_input_binding_artifact": _artifact(
                "work_node_input_binding",
                "binding.json",
            ),
            "io_contract_id": "pca.io.synthetic",
            "io_contract_version": "1.0.0",
            "io_contract_sha256": "6" * 64,
            "terminal_protocol": "OPTIONAL_VERIFIER",
            "dependent_execution_enabled": False,
        }
    )
    payload["execution_release_id"] = ""
    digest = hashlib.sha256(
        canonical_json_bytes(
            payload,
            error_type=AssertionError,
            error_message="fixture failed",
        )
    ).hexdigest()
    payload["execution_release_id"] = f"execution_release_{digest[:16]}"
    builder = WorkNodeExecutionReleaseBuilder.__new__(
        WorkNodeExecutionReleaseBuilder
    )
    builder._schema_path = (  # type: ignore[attr-defined]
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "work_node_execution_release.schema.json"
    )

    builder._validate_release(payload)  # type: ignore[attr-defined]
    validate_execution_release_identity(payload)
    assert payload["dependent_execution_enabled"] is False
    assert payload["status"] != "READY_FOR_ROOT_EXECUTION"


def _dependent_release_builder(
    *,
    passport_status: str,
    registered: bool = False,
) -> tuple[WorkNodeExecutionReleaseBuilder, object, str]:
    producer_id = "work_1111111111111111"
    consumer_id = "work_2222222222222222"
    producer = replace(
        _root_plan().nodes[0],
        work_node_id=producer_id,
        capability_id="pca.test.local_producer",
        adapter="tests.LocalProducer",
        output_types=("LocalMatrix",),
    )
    consumer = replace(
        _root_plan().nodes[0],
        work_node_id=consumer_id,
        capability_class="local_verification",
        capability_id="pca.test.local_consumer",
        adapter="tests.LocalConsumer",
        dependencies=(producer_id,),
        input_types=("LocalMatrix",),
        output_types=("LocalVerification",),
        requires_experimental_approval=True,
    )
    plan = replace(
        _root_plan(),
        nodes=(producer, consumer),
        edges=(PlanEdge(source=producer_id, target=consumer_id),),
        coverage_budget=CoverageBudget(2, 2, 2, 2),
    )
    completion_artifact = _artifact(
        "work_node_completion",
        "completion.json",
    )
    producer_runtime = SimpleNamespace(
        status=WorkNodeRuntimeStatus.COMPLETED,
        completion_artifact=SimpleNamespace(to_dict=lambda: completion_artifact),
    )
    consumer_runtime = SimpleNamespace(
        status=WorkNodeRuntimeStatus.READY,
        can_execute=True,
        attempt_count=0,
        completed_dependencies=(producer_id,),
    )
    runtime_state = SimpleNamespace(
        node=lambda node_id: (
            producer_runtime if node_id == producer_id else consumer_runtime
        )
    )
    history = SimpleNamespace(state=runtime_state, events=())
    snapshot = SimpleNamespace(
        current_plan=plan,
        current_plan_artifact=_artifact(
            "research_plan_graph",
            "plans/plan_0123456789abcdef/research_plan_graph.json",
        ),
        lineage_plan_ids=(plan.plan_id,),
        current_history=history,
        approved_scope=object(),
    )
    descriptor = SimpleNamespace(
        capability_id=consumer.capability_id,
        version=consumer.capability_version,
        adapter=consumer.adapter,
        capability_class=consumer.capability_class,
        network_required=False,
        resource_ids=(),
        maturity=SimpleNamespace(value=consumer.maturity),
        execution_mode=SimpleNamespace(value=consumer.execution_mode),
        workflow=consumer.workflow,
        input_types=consumer.input_types,
        output_types=consumer.output_types,
        prerequisites=consumer.prerequisites,
        validator_ids=consumer.validator_ids,
        guardrail_ids=consumer.guardrail_ids,
    )
    capabilities = SimpleNamespace(
        capabilities=lambda: (descriptor,),
        registry_sha256="3" * 64,
    )
    io_contract = {
        "io_contract_id": "pca.io.local_test",
        "io_contract_version": "1.0.0",
        "io_contract_sha256": "6" * 64,
        "terminal_protocol": "OPTIONAL_VERIFIER",
    }
    candidate = {
        "work_node_input_binding_id": "input_binding_0123456789abcdef",
        "binding_status": "PASS",
        "provenance": {
            "classification": "LOCAL_TEST",
            "resource_ids": ["local.synthetic"],
            "source": "IO_CONTRACT_AND_VERIFIED_STAGE",
        },
        "dataset_passport_admission": {
            "status": passport_status,
            "intended_use": None,
            "dataset_passport_artifact": None,
        },
        "validation_receipt": {"blocker_codes": []},
    }
    binding_artifact = _artifact("work_node_input_binding", "binding.json")
    builder = WorkNodeExecutionReleaseBuilder.__new__(
        WorkNodeExecutionReleaseBuilder
    )
    builder.resolve = lambda **_: snapshot  # type: ignore[method-assign]
    builder._capabilities = capabilities  # type: ignore[attr-defined]
    builder._workflows = SimpleNamespace(cli_names=lambda: ())  # type: ignore[attr-defined]
    builder._io_contracts = SimpleNamespace(  # type: ignore[attr-defined]
        for_consumer=lambda *_: io_contract
    )
    builder._input_bindings = SimpleNamespace(  # type: ignore[attr-defined]
        build=lambda **_: candidate
    )
    builder._input_binding_store = SimpleNamespace(  # type: ignore[attr-defined]
        load=lambda **_: (candidate, binding_artifact)
    )
    registration = DependentInvocationRegistration(
        capability_id=consumer.capability_id,
        capability_version=consumer.capability_version,
        adapter=str(consumer.adapter),
        io_contract_id=io_contract["io_contract_id"],
        io_contract_version=io_contract["io_contract_version"],
        io_contract_sha256=io_contract["io_contract_sha256"],
        terminal_protocol="OPTIONAL_VERIFIER",
        invocation_kind="SOURCE_ANALYSIS_ID",
        result_artifact_type="local_verifier_manifest",
        result_schema_version="1.0.0",
        requires_leaf=True,
        factory=lambda: SimpleNamespace(),
    )
    builder._dependent_invocations = DependentWorkNodeInvocationRegistry(  # type: ignore[attr-defined]
        (registration,) if registered else ()
    )
    builder._schema_path = (  # type: ignore[attr-defined]
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "work_node_execution_release.schema.json"
    )
    intent = SimpleNamespace(
        event_id="control_event_1111111111111111",
        event_kind=ControlEventKind.ACTION_INTENT,
        action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
        work_node_id=consumer_id,
    )
    binding = SimpleNamespace(
        event_id="control_event_2222222222222222",
        event_kind=ControlEventKind.ACTION_BINDING,
        child_result_type="work_node_input_binding",
        source_action_intent_event_id=intent.event_id,
        child_result_id=candidate["work_node_input_binding_id"],
        child_artifact=binding_artifact,
    )
    state = SimpleNamespace(
        session=SimpleNamespace(task_id=plan.task_id),
        events=(intent, binding),
    )
    return builder, state, consumer_id


@pytest.mark.parametrize(
    ("passport_status", "expected_status", "expected_blocker"),
    (
        (
            "NOT_REQUIRED",
            "BLOCKED",
            "DEPENDENT_INVOCATION_NOT_REGISTERED",
        ),
        (
            "REQUIRED_BUT_UNAVAILABLE",
            "BLOCKED",
            "DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED",
        ),
    ),
)
def test_dependent_builder_uses_binding_without_executable_workflow_registration(
    passport_status: str,
    expected_status: str,
    expected_blocker: str | None,
) -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status=passport_status
    )

    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)

    assert release["schema_version"] == "2.0.0"
    assert release["status"] == expected_status
    assert release["dependent_execution_enabled"] is False
    assert release["work_node_input_binding_id"] == "input_binding_0123456789abcdef"
    if expected_blocker is None:
        assert release["blocker_codes"] == []
    else:
        assert expected_blocker in release["blocker_codes"]


def test_exact_local_registration_produces_dependent_release_v3() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED",
        registered=True,
    )

    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)

    assert release["schema_version"] == "3.0.0"
    assert release["status"] == "READY_FOR_DEPENDENT_EXECUTION"
    assert release["dependent_execution_enabled"] is True
    assert release["blocker_codes"] == []
    assert release["terminal_protocol"] == "OPTIONAL_VERIFIER"
    assert release["invocation_kind"] == "SOURCE_ANALYSIS_ID"
    validate_execution_release_identity(release)


def test_dependent_retry_requires_exact_existing_authorization() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED",
        registered=True,
    )
    snapshot = builder.resolve()
    plan = snapshot.current_plan
    node = next(item for item in plan.nodes if item.work_node_id == consumer_id)
    runtime = snapshot.current_history.state.node(consumer_id)
    runtime.status = WorkNodeRuntimeStatus.FAILED_RETRYABLE
    runtime.attempt_count = 1
    failed_payload = {
        "event_id": "plan_event_aaaaaaaaaaaaaaaa",
        "event_type": "EXECUTION_FAILED",
        "plan_id": plan.plan_id,
        "work_node_id": consumer_id,
        "attempt_number": 1,
    }
    failed_event = SimpleNamespace(
        event_id=failed_payload["event_id"],
        event_type=WorkNodeEventType.EXECUTION_FAILED,
        to_dict=lambda: failed_payload,
    )
    snapshot.current_history.events = (failed_event,)
    scope_binding = _release()["scope_binding"]
    input_identity = {
        "completed_dependency_work_node_ids": ["work_1111111111111111"],
        "status": "DEPENDENCY_INPUTS_BOUND",
    }
    input_disposition_id = "input_disposition_" + hashlib.sha256(
        canonical_json_bytes(
            input_identity,
            error_type=AssertionError,
            error_message="fixture failed",
        )
    ).hexdigest()[:16]
    failed_sha256 = hashlib.sha256(
        canonical_json_bytes(
            failed_payload,
            error_type=AssertionError,
            error_message="fixture failed",
        )
    ).hexdigest()
    outcome_artifact = _artifact("research_task_action_outcome", "retry.json")
    decision_artifact = _artifact("work_node_retry_decision", "decision.json")
    retry_decision_id = "retry_decision_1111111111111111"
    failed_outcome_id = "action_outcome_2222222222222222"
    retry_outcome_id = "action_outcome_1111111111111111"
    decision = {
        "retry_decision_id": retry_decision_id,
        "decision": "RETRY_UNCHANGED_WORK_NODE",
        "failed_action_outcome_id": failed_outcome_id,
        "task_id": plan.task_id,
        "plan_id": plan.plan_id,
        "work_node_id": consumer_id,
        "failed_attempt_number": 1,
        "retry_attempt_number": 2,
        "source_work_node_sha256": work_node_sha256(
            node,
            plan_schema_version=plan.schema_version,
        ),
        "source_capability_id": node.capability_id,
        "source_capability_version": node.capability_version,
        "source_scope_binding": scope_binding,
        "source_input_disposition_id": input_disposition_id,
        "failed_work_node_event_id": failed_event.event_id,
        "failed_work_node_event_sha256": failed_sha256,
    }
    outcome = {
        "action_outcome_id": retry_outcome_id,
        "outcome_class": "RETRY_AUTHORIZED",
        "plan_id": plan.plan_id,
        "work_node_id": consumer_id,
        "attempt_number": 1,
        "source_work_node_event_id": failed_event.event_id,
        "source_work_node_event_sha256": failed_sha256,
        "retry_decision_id": retry_decision_id,
        "retry_decision_artifact": decision_artifact,
        "prior_outcome_id": failed_outcome_id,
    }
    retry_binding = SimpleNamespace(
        event_id="control_event_3333333333333333",
        event_kind=ControlEventKind.ACTION_BINDING,
        child_result_type="research_task_action_outcome",
        child_result_id=retry_outcome_id,
        child_artifact=outcome_artifact,
    )
    state.events = (*state.events, retry_binding)
    builder._control = SimpleNamespace(  # type: ignore[attr-defined]
        verify_child_artifact=lambda **kwargs: (
            outcome
            if kwargs["artifact"] == outcome_artifact
            else decision
            if kwargs["artifact"] == decision_artifact
            else (_ for _ in ()).throw(AssertionError("unexpected Artifact"))
        )
    )
    authorization = {
        "prior_outcome_id": retry_outcome_id,
        "prior_outcome_artifact": outcome_artifact,
        "retry_decision_id": retry_decision_id,
        "retry_decision_artifact": decision_artifact,
        "failed_work_node_event_id": failed_event.event_id,
        "failed_work_node_event_sha256": failed_sha256,
    }

    with (
        patch(
            "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
            return_value=scope_binding,
        ),
        pytest.raises(CoordinatorExecutionError) as absent,
    ):
        builder.build(state=state, work_node_id=consumer_id)
    assert absent.value.code == "WORK_NODE_NOT_READY"

    wrong = dict(authorization)
    wrong_decision = dict(decision)
    wrong_decision["source_input_disposition_id"] = (
        "input_disposition_ffffffffffffffff"
    )
    builder._control = SimpleNamespace(  # type: ignore[attr-defined]
        verify_child_artifact=lambda **kwargs: (
            outcome if kwargs["artifact"] == outcome_artifact else wrong_decision
        )
    )
    with (
        patch(
            "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
            return_value=scope_binding,
        ),
        pytest.raises(CoordinatorExecutionError) as mismatched,
    ):
        builder.build(
            state=state,
            work_node_id=consumer_id,
            retry_authorization=wrong,
        )
    assert mismatched.value.code == "RETRY_AUTHORIZATION_UNTRUSTED"

    builder._control = SimpleNamespace(  # type: ignore[attr-defined]
        verify_child_artifact=lambda **kwargs: (
            outcome
            if kwargs["artifact"] == outcome_artifact
            else decision
        )
    )
    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=scope_binding,
    ):
        release = builder.build(
            state=state,
            work_node_id=consumer_id,
            retry_authorization=authorization,
        )
    assert release["status"] == "READY_FOR_DEPENDENT_EXECUTION"
    assert release["attempt_number_to_claim"] == 2
    assert release["retry_authorization"] == authorization
    validate_execution_release_identity(release)


@pytest.mark.parametrize(
    "consumer_change",
    (
        {"approval_status": "EXPERIMENTAL_APPROVAL_REQUIRED"},
        {"requires_experimental_approval": False},
    ),
)
def test_dependent_release_rejects_untrusted_experimental_approval(
    consumer_change: dict[str, object],
) -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED",
        registered=True,
    )
    snapshot = builder.resolve()
    plan = snapshot.current_plan
    changed_nodes = tuple(
        replace(node, **consumer_change)
        if node.work_node_id == consumer_id
        else node
        for node in plan.nodes
    )
    snapshot.current_plan = replace(plan, nodes=changed_nodes)
    with (
        patch(
            "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
            return_value=_release()["scope_binding"],
        ),
        pytest.raises(CoordinatorExecutionError) as caught,
    ):
        builder.build(state=state, work_node_id=consumer_id)
    assert caught.value.code == "DEPENDENT_WORK_NODE_APPROVAL_UNTRUSTED"


def test_local_binding_does_not_override_consumer_resource_ids() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED",
        registered=True,
    )
    descriptor = builder._capabilities.capabilities()[0]  # type: ignore[attr-defined]
    descriptor.resource_ids = ("registered.public.resource",)
    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)
    assert release["schema_version"] == "2.0.0"
    assert release["status"] == "BLOCKED"
    assert release["dependent_execution_enabled"] is False


def test_optional_verifier_must_be_a_leaf() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED",
        registered=True,
    )
    snapshot = builder.resolve()
    plan = snapshot.current_plan
    consumer = next(node for node in plan.nodes if node.work_node_id == consumer_id)
    downstream = replace(
        consumer,
        work_node_id="work_3333333333333333",
        dependencies=(consumer_id,),
    )
    snapshot.current_plan = replace(
        plan,
        nodes=(*plan.nodes, downstream),
        edges=(*plan.edges, PlanEdge(source=consumer_id, target=downstream.work_node_id)),
        coverage_budget=CoverageBudget(3, 3, 3, 3),
    )
    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)
    assert release["schema_version"] == "2.0.0"
    assert release["status"] == "BLOCKED"
    assert release["blocker_codes"] == ["DEPENDENT_VERIFIER_MUST_BE_LEAF"]


def test_production_registration_cannot_bypass_public_dataset_admission(
    tmp_path: Path,
) -> None:
    capabilities = CapabilityRegistry()
    producer_descriptor = next(
        item
        for item in capabilities.capabilities()
        if item.capability_id == "pca.survival.tp53_pfs"
        and item.version == "0.1.0"
    )
    consumer_descriptor = next(
        item
        for item in capabilities.capabilities()
        if item.capability_id == "pca.survival.cox_lifelines_verifier"
        and item.version == "0.1.1"
    )

    def node(descriptor: object, *, work_node_id: str, dependencies: tuple[str, ...]):
        return replace(
            _root_plan().nodes[0],
            work_node_id=work_node_id,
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
        )

    producer_id = "work_1111111111111111"
    consumer_id = "work_2222222222222222"
    producer = node(producer_descriptor, work_node_id=producer_id, dependencies=())
    consumer = node(
        consumer_descriptor,
        work_node_id=consumer_id,
        dependencies=(producer_id,),
    )
    plan = replace(
        _root_plan(),
        nodes=(producer, consumer),
        edges=(PlanEdge(source=producer_id, target=consumer_id),),
        coverage_budget=CoverageBudget(2, 2, 2, 2),
    )
    completion_artifact = _artifact("work_node_completion", "completion.json")
    producer_runtime = SimpleNamespace(
        status=WorkNodeRuntimeStatus.COMPLETED,
        completion_artifact=SimpleNamespace(to_dict=lambda: completion_artifact),
    )
    consumer_runtime = SimpleNamespace(
        status=WorkNodeRuntimeStatus.READY,
        can_execute=True,
        attempt_count=0,
        completed_dependencies=(producer_id,),
    )
    history = SimpleNamespace(
        state=SimpleNamespace(
            node=lambda node_id: (
                producer_runtime if node_id == producer_id else consumer_runtime
            )
        ),
        events=(),
    )
    snapshot = SimpleNamespace(
        current_plan=plan,
        current_plan_artifact=_artifact(
            "research_plan_graph",
            f"plans/{plan.plan_id}/research_plan_graph.json",
        ),
        lineage_plan_ids=(plan.plan_id,),
        current_history=history,
        approved_scope=object(),
    )
    contract = WorkNodeIOContractCatalog(capabilities).for_consumer(
        consumer.capability_id,
        consumer.capability_version,
    )
    factory_called = False

    def forbidden_factory():
        nonlocal factory_called
        factory_called = True
        raise AssertionError("Public-data blocker must precede factory construction")

    production_registration = DependentWorkNodeInvocationRegistry().resolve(
        capability_id=consumer.capability_id,
        capability_version=consumer.capability_version,
        adapter=str(consumer.adapter),
        io_contract=contract,
        terminal_protocol=str(contract["terminal_protocol"]),
    )
    registration = replace(production_registration, factory=forbidden_factory)
    invocations = DependentWorkNodeInvocationRegistry((registration,))
    assert registration.io_contract_sha256 == contract["io_contract_sha256"]

    binding = {
        "work_node_input_binding_id": "input_binding_0123456789abcdef",
        "binding_status": "PASS",
        "provenance": {
            "classification": "REGISTERED_PUBLIC",
            "resource_ids": ["cbioportal.prad_tcga_pan_can_atlas_2018"],
            "source": "IO_CONTRACT_AND_VERIFIED_STAGE",
        },
        "dataset_passport_admission": {
            "status": "REQUIRED_BUT_UNAVAILABLE",
            "intended_use": "survival_analysis",
            "dataset_passport_artifact": None,
        },
        "validation_receipt": {"blocker_codes": []},
    }
    binding_artifact = _artifact("work_node_input_binding", "binding.json")
    builder = WorkNodeExecutionReleaseBuilder.__new__(
        WorkNodeExecutionReleaseBuilder
    )
    builder.resolve = lambda **_: snapshot  # type: ignore[method-assign]
    builder._capabilities = capabilities  # type: ignore[attr-defined]
    builder._workflows = SimpleNamespace(cli_names=lambda: ())  # type: ignore[attr-defined]
    builder._io_contracts = SimpleNamespace(  # type: ignore[attr-defined]
        for_consumer=lambda *_: contract
    )
    builder._input_bindings = SimpleNamespace(  # type: ignore[attr-defined]
        build=lambda **_: binding
    )
    builder._input_binding_store = SimpleNamespace(  # type: ignore[attr-defined]
        load=lambda **_: (binding, binding_artifact)
    )
    builder._dependent_invocations = invocations  # type: ignore[attr-defined]
    builder._schema_path = (  # type: ignore[attr-defined]
        Path(__file__).resolve().parents[2]
        / "schemas"
        / "work_node_execution_release.schema.json"
    )
    intent = SimpleNamespace(
        event_id="control_event_1111111111111111",
        event_kind=ControlEventKind.ACTION_INTENT,
        action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
        work_node_id=consumer_id,
    )
    bound = SimpleNamespace(
        event_id="control_event_2222222222222222",
        event_kind=ControlEventKind.ACTION_BINDING,
        child_result_type="work_node_input_binding",
        source_action_intent_event_id=intent.event_id,
        child_result_id=binding["work_node_input_binding_id"],
        child_artifact=binding_artifact,
    )
    state = SimpleNamespace(
        session=SimpleNamespace(task_id=plan.task_id),
        events=(intent, bound),
    )
    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)

    assert release["schema_version"] == "2.0.0"
    assert release["status"] == "BLOCKED"
    assert "DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED" in release[
        "blocker_codes"
    ]
    task_root = tmp_path / plan.task_id
    task_root.mkdir(mode=0o700)
    release_artifact = WorkNodeExecutionReleaseStore(tmp_path).persist(release)
    executor = AnalysisPlanExecutor(dependent_invocation_registry=invocations)
    with (
        patch.object(
            PlanExecutionStore,
            "start_attempt",
            side_effect=AssertionError("Blocked release must not start"),
        ),
        pytest.raises(AnalysisPlanExecutionError),
    ):
        executor.execute_dependent_released(
            runs_root=tmp_path,
            control_state=state,  # type: ignore[arg-type]
            execution_release_id=str(release["execution_release_id"]),
            execution_release_artifact=release_artifact,
        )
    assert factory_called is False


def test_dependent_builder_marks_an_intact_historical_binding_stale() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED"
    )
    historical = builder._input_bindings.build()  # type: ignore[attr-defined]
    current = dict(historical)
    current["work_node_input_binding_id"] = "input_binding_ffffffffffffffff"
    builder._input_bindings = SimpleNamespace(  # type: ignore[attr-defined]
        build=lambda **_: current
    )

    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)

    assert release["schema_version"] == "1.0.0"
    assert release["status"] == "TYPED_ARTIFACT_BINDING_REQUIRED"
    assert release["blocker_codes"] == [
        "TYPED_ARTIFACT_BINDING_REQUIRED",
        "WORK_NODE_INPUT_BINDING_STALE",
    ]
    assert "work_node_input_binding_id" not in release


def test_dependent_currentness_compares_full_canonical_binding() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED"
    )
    historical = builder._input_bindings.build()  # type: ignore[attr-defined]
    changed = dict(historical)
    changed["binding_status"] = "BLOCKED"
    builder._input_bindings = SimpleNamespace(  # type: ignore[attr-defined]
        build=lambda **_: changed
    )

    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)

    assert changed["work_node_input_binding_id"] == historical[
        "work_node_input_binding_id"
    ]
    assert release["status"] == "TYPED_ARTIFACT_BINDING_REQUIRED"
    assert "WORK_NODE_INPUT_BINDING_STALE" in release["blocker_codes"]


def test_prebinding_release_propagates_producer_passport_requirement() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="REQUIRED_BUT_UNAVAILABLE"
    )
    state = SimpleNamespace(session=state.session, events=())

    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)

    assert release["schema_version"] == "1.0.0"
    assert release["status"] == "TYPED_ARTIFACT_BINDING_REQUIRED"
    assert release["dataset_passport_admission"]["status"] == (
        "REQUIRED_BUT_UNAVAILABLE"
    )


def test_corrupt_historical_binding_is_a_trust_failure_not_stale() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="NOT_REQUIRED"
    )
    builder._input_binding_store = SimpleNamespace(  # type: ignore[attr-defined]
        load=lambda **_: (_ for _ in ()).throw(
            WorkNodeInputBindingError(
                "INPUT_BINDING_UNTRUSTED",
                "corrupt historical binding",
            )
        )
    )

    with (
        patch(
            "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
            return_value=_release()["scope_binding"],
        ),
        pytest.raises(CoordinatorExecutionError) as caught,
    ):
        builder.build(state=state, work_node_id=consumer_id)

    assert caught.value.code == "INPUT_BINDING_UNTRUSTED"


def test_blocked_binding_preserves_independent_admission_blockers() -> None:
    builder, state, consumer_id = _dependent_release_builder(
        passport_status="REQUIRED_BUT_UNAVAILABLE"
    )
    candidate = builder._input_bindings.build()  # type: ignore[attr-defined]
    candidate["binding_status"] = "BLOCKED"
    candidate["validation_receipt"]["blocker_codes"] = [
        "PRODUCER_PROVENANCE_CONFLICT"
    ]

    with patch(
        "pca_research_agent.coordinator.execution.build_work_node_scope_binding",
        return_value=_release()["scope_binding"],
    ):
        release = builder.build(state=state, work_node_id=consumer_id)

    assert release["status"] == "BLOCKED"
    assert release["blocker_codes"] == [
        "PRODUCER_PROVENANCE_CONFLICT",
        "DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED",
    ]


def test_release_store_is_private_idempotent_and_tamper_evident(
    tmp_path: Path,
) -> None:
    task_root = tmp_path / "task-1"
    task_root.mkdir(mode=0o700)
    store = WorkNodeExecutionReleaseStore(tmp_path)
    payload = _release()

    first = store.persist(payload)
    second = store.persist(payload)
    loaded, loaded_reference = store.load(
        task_id="task-1",
        execution_release_id=str(payload["execution_release_id"]),
    )

    assert first == second == loaded_reference
    assert loaded == payload
    release_path = tmp_path / str(first["relative_path"])
    release_path.write_bytes(release_path.read_bytes().replace(b"0.1.0", b"0.2.0"))
    with pytest.raises(CoordinatorExecutionError):
        store.load(
            task_id="task-1",
            execution_release_id=str(payload["execution_release_id"]),
        )


def test_release_store_rejects_existing_unsafe_root(tmp_path: Path) -> None:
    task_root = tmp_path / "task-1"
    task_root.mkdir(mode=0o700)
    releases_root = task_root / "execution_releases"
    releases_root.mkdir(mode=0o755)
    releases_root.chmod(0o755)

    with pytest.raises(
        CoordinatorExecutionError,
        match="not a private directory",
    ):
        WorkNodeExecutionReleaseStore(tmp_path).persist(_release())

    assert releases_root.stat().st_mode & 0o077


def test_unique_plan_head_accepts_one_unbranched_path() -> None:
    root = _root_plan()
    series_id = derive_root_plan_series_id(
        task_id=root.task_id,
        root_plan_id=root.plan_id,
    )
    child = replace(
        root,
        schema_version="2.0.0",
        plan_id="plan_1111111111111111",
        plan_version=2,
        plan_series_id=series_id,
        parent_plan_id=root.plan_id,
        parent_plan_version=root.plan_version,
    )
    builder = WorkNodeExecutionReleaseBuilder.__new__(
        WorkNodeExecutionReleaseBuilder
    )
    builder._plans = _FakePlanStore((root, child))  # type: ignore[attr-defined]

    lineage = builder._resolve_unique_lineage(  # type: ignore[attr-defined]
        task_id=root.task_id,
        root_plan_id=root.plan_id,
        expected_series_id=series_id,
    )

    assert [plan.plan_id for plan in lineage] == [root.plan_id, child.plan_id]


def test_unique_plan_head_rejects_a_branch() -> None:
    root = _root_plan()
    series_id = derive_root_plan_series_id(
        task_id=root.task_id,
        root_plan_id=root.plan_id,
    )
    child = replace(
        root,
        schema_version="2.0.0",
        plan_id="plan_1111111111111111",
        plan_version=2,
        plan_series_id=series_id,
        parent_plan_id=root.plan_id,
        parent_plan_version=root.plan_version,
    )
    sibling = replace(child, plan_id="plan_2222222222222222")
    builder = WorkNodeExecutionReleaseBuilder.__new__(
        WorkNodeExecutionReleaseBuilder
    )
    builder._plans = _FakePlanStore(  # type: ignore[attr-defined]
        (root, child, sibling)
    )

    with pytest.raises(
        CoordinatorExecutionError,
        match="branched or cyclic",
    ):
        builder._resolve_unique_lineage(  # type: ignore[attr-defined]
            task_id=root.task_id,
            root_plan_id=root.plan_id,
            expected_series_id=series_id,
        )
