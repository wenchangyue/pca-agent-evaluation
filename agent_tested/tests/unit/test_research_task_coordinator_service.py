from __future__ import annotations

import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pca_research_agent.analysis.registry import AnalysisWorkflowRegistry
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.decomposition.store import TaskDecompositionBundleStoreError
from pca_research_agent.planning.runtime import (
    RuntimeArtifactReference,
    WorkNodeEvent,
    WorkNodeEventType,
    WorkNodeRuntimeStatus,
)
from pca_research_agent.providers import OpenAIProviderConfig
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    write_private,
)

NOW = datetime(2026, 8, 12, 12, 0, tzinfo=UTC)
PROVIDER_SHA = "1" * 64
REQUEST_TEXT = "全面研究 AR 在前列腺癌中的机制并分析数据"


def _control(root: Path) -> ResearchTaskControlStore:
    return ResearchTaskControlStore(root, now=lambda: NOW)


def _start(
    root: Path,
    *,
    coordinator_contract_version: str = "m4a-0.1.0",
) -> ResearchTaskControlStore:
    control = _control(root)
    control.start_session(
        task_id="task-1",
        raw_request=REQUEST_TEXT,
        coordinator_contract_version=coordinator_contract_version,
    )
    return control


def _artifact(
    root: Path,
    *,
    filename: str,
    artifact_type: str,
    payload: dict[str, object],
) -> dict[str, Any]:
    path = root / "task-1" / "fixtures" / filename
    path.parent.mkdir(mode=0o700, exist_ok=True)
    content = canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="fixture serialization failed",
    )
    write_private(path, content)
    return artifact_reference(
        artifact_type=artifact_type,
        relative_path=path.relative_to(root).as_posix(),
        content=content,
    )


def _bind(
    control: ResearchTaskControlStore,
    *,
    action: ControlAction,
    child_result_type: str,
    child_result_id: str,
    child_artifact: dict[str, Any],
    payload_digit: str,
) -> None:
    options: dict[str, str] = {}
    if action is ControlAction.COMPILE_FOCUSED_PLAN:
        options["decision_recorded_at_utc"] = "2026-08-12T12:00:00Z"
    else:
        options["provider_config_identity_sha256"] = PROVIDER_SHA
    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=payload_digit * 64,
            **options,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=child_artifact,
        )


def test_initial_scientific_request_is_ready_for_decomposition(tmp_path: Path) -> None:
    control = _start(tmp_path)

    snapshot = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
    ).inspect(task_id="task-1")

    assert snapshot["status"] == "READY_FOR_DECOMPOSITION"
    assert snapshot["next_action"] == "DECOMPOSE"
    assert snapshot["action_owner"] == "MODEL"
    assert {permission for permission, allowed in snapshot["permissions"].items() if allowed} == {
        "control_advance_decompose"
    }


def test_m4b_scheduler_releases_only_first_ready_node_without_looping(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    state = control.state("task-1")
    runtime_nodes = (
        SimpleNamespace(
            work_node_id="work_1111111111111111",
            status=WorkNodeRuntimeStatus.READY,
            attempt_count=0,
            last_event_id=None,
        ),
        SimpleNamespace(
            work_node_id="work_2222222222222222",
            status=WorkNodeRuntimeStatus.READY,
            attempt_count=0,
            last_event_id=None,
        ),
    )
    release = {
        "schema_version": "1.0.0",
        "execution_release_id": "execution_release_1111111111111111",
        "status": "READY_FOR_ROOT_EXECUTION",
        "blocker_codes": [],
        "plan_id": "plan_1111111111111111",
        "work_node_id": "work_1111111111111111",
        "attempt_number_to_claim": 1,
    }

    class Builder:
        def __init__(self) -> None:
            self.build_calls: list[str] = []

        def resolve(self, **_: Any) -> Any:
            return SimpleNamespace(
                current_history=SimpleNamespace(state=SimpleNamespace(nodes=runtime_nodes)),
                current_plan=SimpleNamespace(
                    plan_id="plan_1111111111111111",
                    nodes=(
                        SimpleNamespace(work_node_id="work_1111111111111111"),
                        SimpleNamespace(work_node_id="work_2222222222222222"),
                    ),
                ),
            )

        def build(self, *, work_node_id: str, **_: Any) -> dict[str, Any]:
            self.build_calls.append(work_node_id)
            return release

    builder = Builder()
    release_artifact = {
        "artifact_type": "work_node_execution_release",
        "relative_path": "task-1/execution_releases/release.json",
        "sha256": "1" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }
    delegated = {
        "status": "COVERAGE_EPOCH_REQUIRED",
        "next_action": "CAPTURE_EXECUTION_COVERAGE_EPOCH",
        "permissions": {"can_capture_coverage_epoch": True},
        "instructions": "Capture coverage.",
    }
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        execution_release_builder=builder,  # type: ignore[arg-type]
        execution_release_store=SimpleNamespace(  # type: ignore[arg-type]
            persist=lambda _: release_artifact
        ),
    )

    snapshot = coordinator._project_m4b_execution(state, delegated)

    assert snapshot["next_action"] == "EXECUTE_NEXT_WORK_NODE"
    assert snapshot["automatic_action_allowed"] is False
    assert snapshot["permissions"]["control_execute_next_work_node"] is True
    assert snapshot["permissions"].get("can_capture_coverage_epoch") is None
    assert snapshot["delegated_state"] == delegated
    assert snapshot["next_action_context"]["work_node_id"] == ("work_1111111111111111")
    assert builder.build_calls == ["work_1111111111111111"]


def test_existing_e2o_epoch_blocks_an_actionable_plan_frontier(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    state = control.state("task-1")

    class Builder:
        def resolve(self, **kwargs: Any) -> Any:
            assert kwargs["allow_existing_coverage_epoch"] is True
            return SimpleNamespace(
                current_history=SimpleNamespace(
                    state=SimpleNamespace(
                        nodes=(
                            SimpleNamespace(
                                work_node_id="work_1111111111111111",
                                status=WorkNodeRuntimeStatus.READY,
                            ),
                        )
                    )
                )
            )

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        execution_release_builder=Builder(),  # type: ignore[arg-type]
    )

    snapshot = coordinator._project_existing_epoch_guard(
        state,
        {
            "status": "COVERAGE_ADJUDICATION_REQUIRED",
            "next_action": "ADJUDICATE_EXECUTION_COVERAGE",
        },
    )

    assert snapshot is not None
    assert snapshot["status"] == "BLOCKED"
    assert snapshot["blockers"][0]["code"] == (
        "COVERAGE_CAPTURED_BEFORE_EXECUTION_FRONTIER_SETTLED"
    )
    assert not any(snapshot["permissions"].values())


def test_m4b_execute_binds_one_outcome_and_stops_after_one_node(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    for action, result_type, result_id, filename, artifact_type, digit in (
        (
            ControlAction.DECOMPOSE,
            "task_decomposition_bundle",
            "decomposition_1111111111111111",
            "m4b-decomposition.json",
            "task_decomposition_bundle_artifact_index",
            "2",
        ),
        (
            ControlAction.FOCUS_SELECT,
            "focused_plan_review_bundle",
            "focused_review_1111111111111111",
            "m4b-review.json",
            "focused_plan_review_artifact_index",
            "3",
        ),
        (
            ControlAction.COMPILE_FOCUSED_PLAN,
            "focused_plan_compilation_bundle",
            "focused_compilation_1111111111111111",
            "m4b-compilation.json",
            "focused_plan_compilation_artifact_index",
            "4",
        ),
    ):
        child = _artifact(
            tmp_path,
            filename=filename,
            artifact_type=artifact_type,
            payload={"result_id": result_id},
        )
        _bind(
            control,
            action=action,
            child_result_type=result_type,
            child_result_id=result_id,
            child_artifact=child,
            payload_digit=digit,
        )

    release = {
        "schema_version": "1.0.0",
        "execution_release_id": "execution_release_1111111111111111",
        "status": "READY_FOR_ROOT_EXECUTION",
        "plan_id": "plan_1111111111111111",
        "work_node_id": "work_1111111111111111",
        "attempt_number_to_claim": 1,
    }
    release_artifact = {
        "artifact_type": "work_node_execution_release",
        "relative_path": (
            "task-1/execution_releases/execution_release_1111111111111111/"
            "work_node_execution_release.json"
        ),
        "sha256": "5" * 64,
        "byte_size": 1,
        "media_type": "application/json",
    }
    stage_artifact = RuntimeArtifactReference(
        artifact_type="analysis_stage_manifest",
        relative_path="task-1/analysis/stage.json",
        sha256="6" * 64,
        byte_size=1,
        media_type="application/json",
    )
    succeeded = WorkNodeEvent(
        schema_version="2.0.0",
        event_id="plan_event_1111111111111111",
        task_id="task-1",
        plan_id="plan_1111111111111111",
        plan_version=1,
        work_node_id="work_1111111111111111",
        sequence=2,
        event_type=WorkNodeEventType.EXECUTION_SUCCEEDED,
        attempt_id="attempt_1111111111111111",
        attempt_number=1,
        max_attempts=3,
        idempotency_key="success:test",
        artifact=stage_artifact,
        error_code=None,
        error_message=None,
        previous_event_id="plan_event_0000000000000000",
        occurred_at_utc="2026-08-12T12:00:00Z",
        scope_binding={"delivery_scope_contract_id": "scope-test"},
    )
    calls = 0

    class Executor:
        def execute_released(self, **_: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {"status": "SCIENTIFIC_REVIEW_REQUIRED"}

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        execution_release_store=SimpleNamespace(load=lambda **_: (release, release_artifact)),  # type: ignore[arg-type]
        plan_executor=Executor(),  # type: ignore[arg-type]
    )
    coordinator._m4b_attempt_event = lambda **_: succeeded  # type: ignore[method-assign]
    coordinator._project_state = lambda state: {  # type: ignore[method-assign]
        "control_revision": state.control_revision,
        "status": "WORK_NODE_REVIEW_REQUIRED",
        "next_action": "FINALIZE_WORK_NODE_REVIEW",
    }
    state = control.state("task-1")
    snapshot = {
        "next_action_context": {
            "execution_release_id": release["execution_release_id"],
            "execution_release_artifact": release_artifact,
            "plan_id": release["plan_id"],
            "work_node_id": release["work_node_id"],
            "attempt_number": 1,
        }
    }

    with control.transaction("task-1") as transaction:
        result = coordinator._advance_m4b(
            transaction=transaction,
            state=state,
            snapshot=snapshot,
            action=ControlAction.EXECUTE_NEXT_WORK_NODE,
            operator_reason=None,
            retry_decision=None,
            review_payload=None,
            expected_action_key_sha256=None,
        )

    final_state = control.state("task-1")
    assert calls == 1
    assert result["status"] == "WORK_NODE_REVIEW_REQUIRED"
    assert final_state.control_revision == state.control_revision + 2
    assert final_state.pending_action_intent is None
    assert final_state.latest_binding is not None
    assert final_state.latest_binding.child_result_type == ("research_task_action_outcome")
    outcome, _ = coordinator._action_outcomes.load(
        task_id="task-1",
        action_outcome_id=str(final_state.latest_binding.child_result_id),
    )
    assert outcome["outcome_class"] == "EXECUTION_REVIEW_REQUIRED"
    assert outcome["source_work_node_event_id"] == succeeded.event_id


def test_custom_playbook_registry_requires_capability_registry_content_match(
    tmp_path: Path,
) -> None:
    source_registry = Path(__file__).resolve().parents[2] / "registry" / "research_playbooks"
    copied_registry = tmp_path / "copied-playbooks"
    shutil.copytree(source_registry, copied_registry)
    capability_registry = CapabilityRegistry()

    ResearchTaskCoordinator(
        tmp_path / "matching",
        capability_registry=capability_registry,
        registry_path=copied_registry,
    )
    source = min(copied_registry.glob("*.json"))
    source.write_bytes(source.read_bytes() + b"\n")

    with pytest.raises(ResearchTaskCoordinatorActionError, match="same Playbook Registry"):
        ResearchTaskCoordinator(
            tmp_path / "drifted",
            capability_registry=capability_registry,
            registry_path=copied_registry,
        )


def test_custom_workflow_registry_requires_its_capability_registry(
    tmp_path: Path,
) -> None:
    workflow_registry = AnalysisWorkflowRegistry(CapabilityRegistry())

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="requires its CapabilityRegistry",
    ):
        ResearchTaskCoordinator(
            tmp_path,
            workflow_registry=workflow_registry,
        )


def test_pending_intent_releases_only_recovery_permission(tmp_path: Path) -> None:
    control = _start(tmp_path)
    with control.transaction("task-1") as transaction:
        transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )

    snapshot = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
    ).inspect(task_id="task-1")

    assert snapshot["status"] == "RECOVERY_REQUIRED"
    assert snapshot["next_action"] == "DECOMPOSE"
    assert snapshot["action_owner"] == "RUNTIME"
    assert [key for key, value in snapshot["permissions"].items() if value] == [
        "control_resume_interrupted_action"
    ]


def test_tampered_bound_child_maps_to_blocked_not_control_trust_error(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    child = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=child,
        payload_digit="2",
    )
    path = tmp_path / child["relative_path"]
    path.write_text('{"tampered":true}\n', encoding="utf-8")
    os.chmod(path, 0o600)

    snapshot = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
    ).inspect(task_id="task-1")

    assert snapshot["status"] == "BLOCKED"
    assert snapshot["blockers"][0]["code"] == "CHILD_ARTIFACT_VERIFICATION_FAILED"
    assert not any(snapshot["permissions"].values())


def test_known_child_store_failure_maps_to_named_blocker(tmp_path: Path) -> None:
    control = _start(tmp_path)
    child = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=child,
        payload_digit="2",
    )

    class BrokenDecompositionStore:
        def load(self, **_: Any) -> Any:
            raise TaskDecompositionBundleStoreError("source bundle failed")

    snapshot = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=BrokenDecompositionStore(),
    ).inspect(task_id="task-1")

    assert snapshot["status"] == "BLOCKED"
    assert snapshot["blockers"][0]["source"] == "TaskDecompositionBundleStore"
    assert snapshot["blockers"][0]["code"] == "DECOMPOSITION_BUNDLE_UNTRUSTED"


def test_verified_decomposition_enforces_execution_constraints_before_focus(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    child = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=child,
        payload_digit="2",
    )
    bundle = SimpleNamespace(
        artifact_index_artifact=child,
        intent={"raw_text": REQUEST_TEXT},
    )
    decomposition_store = SimpleNamespace(load=lambda **_: bundle)

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=decomposition_store,
        focus_readiness=lambda _: {
            "runtime_eligible": False,
            "evidence_runtime_eligible": True,
            "evidence_runtime_eligible_count": 2,
            "execution_constraints": ["DATASET_PASSPORT_REQUIRED_BEFORE_PUBLIC_DATA_ANALYSIS"],
        },
    )
    snapshot = coordinator.inspect(task_id="task-1")

    assert snapshot["status"] == "BLOCKED"
    assert snapshot["blockers"][0]["code"] == ("DATASET_PASSPORT_VERIFICATION_NOT_IMPLEMENTED")
    assert snapshot["phase"] == "FOCUS_SELECTION"
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="does not authorize this Host model action",
    ):
        coordinator.prepare_research_task_model_action(
            task_id="task-1",
            expected_control_revision=snapshot["control_revision"],
            action_type=ControlAction.FOCUS_SELECT,
            executor_assertion={
                "model_provider_label": "OpenAI",
                "model_name_label": "gpt-5.6-sol",
                "host_client_label": "Codex",
            },
        )
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="does not authorize Evidence-entry authoring",
    ):
        coordinator.prepare_research_task_evidence_entry(
            task_id="task-1",
            expected_control_revision=snapshot["control_revision"],
            executor_assertion={
                "model_provider_label": "OpenAI",
                "model_name_label": "gpt-5.6-sol",
                "host_client_label": "Codex",
            },
        )


def test_verified_decomposition_can_enter_focus_selection(tmp_path: Path) -> None:
    control = _start(tmp_path)
    child = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=child,
        payload_digit="2",
    )
    bundle = SimpleNamespace(
        artifact_index_artifact=child,
        intent={"raw_text": REQUEST_TEXT},
    )

    snapshot = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: bundle),
        focus_readiness=lambda _: {
            "runtime_eligible": True,
            "execution_constraints": [],
        },
    ).inspect(task_id="task-1")

    assert snapshot["status"] == "READY_FOR_FOCUS_SELECTION"
    assert snapshot["next_action"] == "FOCUS_SELECT"
    assert snapshot["permissions"]["control_advance_focus_select"] is True


def test_bound_focused_review_requires_researcher_decision(tmp_path: Path) -> None:
    control = _start(tmp_path)
    decomposition_artifact = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=decomposition_artifact,
        payload_digit="2",
    )
    review_artifact = _artifact(
        tmp_path,
        filename="review-index.json",
        artifact_type="focused_plan_review_artifact_index",
        payload={
            "focused_plan_candidate_id": "focused_candidate_1111111111111111",
            "focused_plan_review_receipt_id": "focused_review_1111111111111111",
        },
    )
    _bind(
        control,
        action=ControlAction.FOCUS_SELECT,
        child_result_type="focused_plan_review_bundle",
        child_result_id="focused_review_1111111111111111",
        child_artifact=review_artifact,
        payload_digit="3",
    )
    decomposition = SimpleNamespace(
        artifact_index_artifact=decomposition_artifact,
        intent={"raw_text": REQUEST_TEXT},
    )
    review = SimpleNamespace(
        artifact_index_artifact=review_artifact,
        focused_plan_candidate_id="focused_candidate_1111111111111111",
        focused_plan_review_receipt_id="focused_review_1111111111111111",
    )

    snapshot = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: decomposition),
        focused_entry_store=SimpleNamespace(load_review=lambda **_: review),
    ).inspect(task_id="task-1")

    assert snapshot["status"] == "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
    assert snapshot["action_owner"] == "RESEARCHER"
    assert snapshot["automatic_action_allowed"] is False
    assert snapshot["permissions"]["control_compile_focused_plan"] is True


@pytest.mark.parametrize("coordinator_contract_version", ["m4a-0.1.0", "m5-0.1.0"])
def test_bound_compilation_projects_only_version_authorized_completion_frontier(
    tmp_path: Path,
    coordinator_contract_version: str,
) -> None:
    control = _start(
        tmp_path,
        coordinator_contract_version=coordinator_contract_version,
    )
    decomposition_artifact = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=decomposition_artifact,
        payload_digit="2",
    )
    review_artifact = _artifact(
        tmp_path,
        filename="review-index.json",
        artifact_type="focused_plan_review_artifact_index",
        payload={
            "focused_plan_candidate_id": "focused_candidate_1111111111111111",
            "focused_plan_review_receipt_id": "focused_review_1111111111111111",
        },
    )
    _bind(
        control,
        action=ControlAction.FOCUS_SELECT,
        child_result_type="focused_plan_review_bundle",
        child_result_id="focused_review_1111111111111111",
        child_artifact=review_artifact,
        payload_digit="3",
    )
    compilation_artifact = _artifact(
        tmp_path,
        filename="compilation-index.json",
        artifact_type="focused_plan_compilation_artifact_index",
        payload={"focused_plan_compilation_id": "focused_compilation_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.COMPILE_FOCUSED_PLAN,
        child_result_type="focused_plan_compilation_bundle",
        child_result_id="focused_compilation_1111111111111111",
        child_artifact=compilation_artifact,
        payload_digit="4",
    )
    decomposition = SimpleNamespace(
        artifact_index_artifact=decomposition_artifact,
        intent={"raw_text": REQUEST_TEXT},
    )
    review = SimpleNamespace(
        artifact_index_artifact=review_artifact,
        focused_plan_candidate_id="focused_candidate_1111111111111111",
        focused_plan_review_receipt_id="focused_review_1111111111111111",
    )
    result = SimpleNamespace(
        candidate=SimpleNamespace(focused_plan_candidate_id="focused_candidate_1111111111111111"),
        review_receipt=SimpleNamespace(
            focused_plan_review_receipt_id="focused_review_1111111111111111"
        ),
    )
    compilation = SimpleNamespace(
        artifact_index_artifact=compilation_artifact,
        result=result,
    )
    delegated = {
        "status": "NOT_STARTED",
        "next_action": "PROPOSE_INITIAL_DELIVERY_SCOPE",
        "permissions": {"can_capture_coverage_epoch": False},
        "instructions": "Propose the initial scope.",
    }

    snapshot = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: decomposition),
        focused_entry_store=SimpleNamespace(load_review=lambda **_: review),
        focused_compilation_store=SimpleNamespace(
            load=lambda **_: compilation,
            verify_current=lambda bundle: bundle,
        ),
        completion_resolver=SimpleNamespace(discover=lambda **_: delegated),
    ).inspect(task_id="task-1")

    if coordinator_contract_version == "m4a-0.1.0":
        assert snapshot["status"] == "BLOCKED"
        assert snapshot["next_action"] == "NONE"
        assert all(not allowed for allowed in snapshot["permissions"].values())
        assert snapshot["blockers"][0]["code"] == "M5_SUCCESSOR_SESSION_REQUIRED"
        return

    assert snapshot["status"] == "FOCUSED_DELIVERY_SCOPE_AUTHORING_REQUIRED"
    assert snapshot["next_action"] == "PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING"
    assert snapshot["action_owner"] == "RUNTIME"
    assert {permission for permission, allowed in snapshot["permissions"].items() if allowed} == {
        "control_prepare_focused_delivery_scope_authoring"
    }
    assert snapshot["delegated_state"]["status"] == "NOT_STARTED"
    assert snapshot["delegated_state"]["m5_f2_completed_actions"] == []


def test_control_chain_tamper_still_raises_trust_error(tmp_path: Path) -> None:
    control = _start(tmp_path)
    events_path = tmp_path / "task-1" / "control" / "events.jsonl"
    payload = json.loads(events_path.read_text(encoding="utf-8"))
    payload["occurred_at_utc"] = "2026-08-12T12:00:01Z"
    events_path.write_bytes(
        canonical_json_bytes(
            payload,
            error_type=AssertionError,
            error_message="fixture serialization failed",
        )
    )
    os.chmod(events_path, 0o600)

    with pytest.raises(ResearchTaskControlStoreError):
        ResearchTaskCoordinator(
            tmp_path,
            control_store=control,
        ).inspect(task_id="task-1")


def test_advance_decompose_binds_exact_bundle_and_stops_after_one_action(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    artifact = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    bundle = SimpleNamespace(
        decomposition_bundle_id="decomposition_1111111111111111",
        artifact_index_artifact=artifact,
        intent={"raw_text": REQUEST_TEXT},
    )
    calls: list[dict[str, Any]] = []

    class Orchestrator:
        def run(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "status": "OPENAI_DECOMPOSITION_COMPLETED",
                "decomposition_bundle": {"decomposition_bundle_id": bundle.decomposition_bundle_id},
            }

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: bundle),
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
        focus_readiness=lambda _: {
            "runtime_eligible": True,
            "execution_constraints": [],
        },
    )

    snapshot = coordinator.advance(
        task_id="task-1",
        expected_control_revision=1,
        action_type=ControlAction.DECOMPOSE,
        provider_config=OpenAIProviderConfig(),
    )

    assert len(calls) == 1
    assert snapshot["control_revision"] == 3
    assert snapshot["status"] == "READY_FOR_FOCUS_SELECTION"
    assert snapshot["next_action"] == "FOCUS_SELECT"
    state = control.state("task-1")
    assert len(state.events) == 3
    assert state.latest_binding is not None
    assert state.latest_binding.child_artifact == artifact


def test_concurrent_same_revision_invokes_and_binds_child_once(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    artifact = _artifact(
        tmp_path,
        filename="concurrent-decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_2222222222222222"},
    )
    bundle = SimpleNamespace(
        decomposition_bundle_id="decomposition_2222222222222222",
        artifact_index_artifact=artifact,
        intent={"raw_text": REQUEST_TEXT},
    )
    calls = 0

    class Orchestrator:
        def run(self, **_: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            return {
                "status": "OPENAI_DECOMPOSITION_COMPLETED",
                "decomposition_bundle": {"decomposition_bundle_id": bundle.decomposition_bundle_id},
            }

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: bundle),
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
        focus_readiness=lambda _: {
            "runtime_eligible": True,
            "execution_constraints": [],
        },
    )
    start = threading.Barrier(3)

    def attempt() -> tuple[str, object]:
        start.wait()
        try:
            return (
                "completed",
                coordinator.advance(
                    task_id="task-1",
                    expected_control_revision=1,
                    action_type=ControlAction.DECOMPOSE,
                    provider_config=OpenAIProviderConfig(),
                ),
            )
        except ResearchTaskCoordinatorActionError as error:
            return ("rejected", str(error))

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = (executor.submit(attempt), executor.submit(attempt))
        start.wait()
        outcomes = tuple(future.result() for future in futures)

    assert sorted(item[0] for item in outcomes) == ["completed", "rejected"]
    assert "stale" in next(str(item[1]) for item in outcomes if item[0] == "rejected")
    assert calls == 1
    state = control.state("task-1")
    assert state.control_revision == 3
    assert len(state.events) == 3


def test_wrong_action_key_or_stale_revision_has_no_child_side_effect(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    calls: list[dict[str, Any]] = []

    class Orchestrator:
        def run(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            raise AssertionError("must not run")

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
    )
    with pytest.raises(ResearchTaskCoordinatorActionError, match="action key"):
        coordinator.advance(
            task_id="task-1",
            expected_control_revision=1,
            action_type="DECOMPOSE",
            provider_config=OpenAIProviderConfig(),
            expected_action_key_sha256="0" * 64,
        )
    with pytest.raises(ResearchTaskCoordinatorActionError, match="stale"):
        coordinator.advance(
            task_id="task-1",
            expected_control_revision=0,
            action_type="DECOMPOSE",
            provider_config=OpenAIProviderConfig(),
        )

    assert calls == []
    assert control.state("task-1").control_revision == 1


@pytest.mark.parametrize(
    ("informational_action", "expected_error"),
    [
        ("RECOMMEND_REPLAN", "Unsupported coordinator action"),
        ("CAPTURE_EXECUTION_COVERAGE_EPOCH", "not the current next action"),
        ("ADJUDICATE_EXECUTION_COVERAGE", "not the current next action"),
        ("CAPTURE_REPORT_WRITING_INPUTS", "not the current next action"),
        ("PREPARE_RESEARCH_TASK_TERMINAL_DECISION", "not the current next action"),
    ],
)
def test_unknown_or_out_of_frontier_action_cannot_write_control_intent(
    tmp_path: Path,
    informational_action: str,
    expected_error: str,
) -> None:
    control = _start(tmp_path)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match=expected_error,
    ):
        ResearchTaskCoordinator(
            tmp_path,
            control_store=control,
        ).advance(
            task_id="task-1",
            expected_control_revision=1,
            action_type=informational_action,
        )

    assert control.state("task-1").control_revision == 1
    assert control.state("task-1").pending_action_intent is None


def test_unexpected_child_failure_after_intent_is_redacted_and_fail_closed(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)

    class Orchestrator:
        def run(self, **_: Any) -> dict[str, Any]:
            raise RuntimeError("secret child detail must not cross the product boundary")

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
    )

    snapshot = coordinator.advance(
        task_id="task-1",
        expected_control_revision=1,
        action_type="DECOMPOSE",
        provider_config=OpenAIProviderConfig(),
    )

    assert snapshot["status"] == "BLOCKED"
    assert snapshot["control_revision"] == 2
    assert snapshot["blockers"] == [
        {
            "source": "RuntimeError",
            "code": "UNEXPECTED_COORDINATOR_ACTION_FAILURE",
            "downstream_effect": (
                "The exact action stopped after its intent was persisted; all downstream "
                "actions require engineering review or exact recovery."
            ),
        }
    ]
    assert not any(snapshot["permissions"].values())
    assert "secret child detail" not in json.dumps(snapshot)
    assert control.state("task-1").pending_action_intent is not None


def test_known_child_stop_restarts_as_bounded_recovery_then_rederives_stop(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    orchestrator_runs = 0
    provider_stage_calls = 0

    class Orchestrator:
        def run(self, **_: Any) -> dict[str, Any]:
            nonlocal orchestrator_runs
            orchestrator_runs += 1
            return {
                "status": "OPENAI_DECOMPOSITION_NOT_READY",
                "instructions": "The exact child route remains stopped.",
            }

    config = OpenAIProviderConfig()
    first = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
    ).advance(
        task_id="task-1",
        expected_control_revision=1,
        action_type="DECOMPOSE",
        provider_config=config,
    )

    restarted = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
    )
    recovery = restarted.inspect(task_id="task-1")
    repeated = restarted.advance(
        task_id="task-1",
        expected_control_revision=2,
        action_type="DECOMPOSE",
        provider_config=config,
    )

    assert first["status"] == repeated["status"] == "BLOCKED"
    assert (
        first["blockers"][0]["code"]
        == repeated["blockers"][0]["code"]
        == ("OPENAI_DECOMPOSITION_NOT_READY")
    )
    assert recovery["status"] == "RECOVERY_REQUIRED"
    assert recovery["next_action"] == "DECOMPOSE"
    assert [key for key, value in recovery["permissions"].items() if value] == [
        "control_resume_interrupted_action"
    ]
    assert "terminal child stop" in recovery["instructions"]
    assert "no other action becomes available" in (recovery["blockers"][0]["downstream_effect"])
    assert orchestrator_runs == 2
    assert provider_stage_calls == 0
    assert control.state("task-1").control_revision == 2


def test_pending_recovery_rejects_playbook_registry_drift_before_child_call(
    tmp_path: Path,
) -> None:
    registry_path = tmp_path / "playbooks"
    shutil.copytree(
        Path(__file__).resolve().parents[2] / "registry" / "research_playbooks",
        registry_path,
    )
    control = _start(tmp_path)
    calls = 0

    class Orchestrator:
        def run(self, **_: Any) -> dict[str, Any]:
            nonlocal calls
            calls += 1
            raise RuntimeError("leave one exact pending intent")

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        registry_path=registry_path,
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
    )
    first = coordinator.advance(
        task_id="task-1",
        expected_control_revision=1,
        action_type="DECOMPOSE",
        provider_config=OpenAIProviderConfig(),
    )
    source = min(registry_path.glob("*.json"))
    source.write_bytes(source.read_bytes() + b"\n")

    with pytest.raises(ResearchTaskCoordinatorActionError, match="recovery identity"):
        coordinator.advance(
            task_id="task-1",
            expected_control_revision=2,
            action_type="DECOMPOSE",
            provider_config=OpenAIProviderConfig(),
        )

    assert first["status"] == "BLOCKED"
    assert calls == 1
    assert control.state("task-1").control_revision == 2


def test_interrupted_decompose_resumes_without_repeating_persisted_provider_work(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    artifact = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    bundle = SimpleNamespace(
        decomposition_bundle_id="decomposition_1111111111111111",
        artifact_index_artifact=artifact,
        intent={"raw_text": REQUEST_TEXT},
    )
    provider_calls = 0
    completed_child = False

    class Orchestrator:
        def run(self, **_: Any) -> dict[str, Any]:
            nonlocal provider_calls, completed_child
            if not completed_child:
                provider_calls += 1
                completed_child = True
                raise KeyboardInterrupt("simulated crash after persisted child work")
            return {
                "status": "OPENAI_DECOMPOSITION_COMPLETED",
                "decomposition_bundle": {"decomposition_bundle_id": bundle.decomposition_bundle_id},
            }

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: bundle),
        decomposition_orchestrator_factory=lambda **_: Orchestrator(),
        focus_readiness=lambda _: {
            "runtime_eligible": True,
            "execution_constraints": [],
        },
    )
    config = OpenAIProviderConfig()
    with pytest.raises(KeyboardInterrupt):
        coordinator.advance(
            task_id="task-1",
            expected_control_revision=1,
            action_type="DECOMPOSE",
            provider_config=config,
        )
    interrupted = coordinator.inspect(task_id="task-1")
    resumed = coordinator.advance(
        task_id="task-1",
        expected_control_revision=2,
        action_type="DECOMPOSE",
        provider_config=config,
    )

    assert interrupted["status"] == "RECOVERY_REQUIRED"
    assert provider_calls == 1
    assert resumed["status"] == "READY_FOR_FOCUS_SELECTION"
    assert resumed["control_revision"] == 3


def test_advance_focus_selection_binds_review_and_stops_for_researcher(
    tmp_path: Path,
) -> None:
    control = _start(tmp_path)
    decomposition_artifact = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=decomposition_artifact,
        payload_digit="2",
    )
    review_artifact = _artifact(
        tmp_path,
        filename="review-index.json",
        artifact_type="focused_plan_review_artifact_index",
        payload={
            "focused_plan_candidate_id": "focused_candidate_1111111111111111",
            "focused_plan_review_receipt_id": "focused_review_1111111111111111",
        },
    )
    decomposition = SimpleNamespace(
        decomposition_bundle_id="decomposition_1111111111111111",
        artifact_index_artifact=decomposition_artifact,
        intent={"raw_text": REQUEST_TEXT},
    )
    review = SimpleNamespace(
        artifact_index_artifact=review_artifact,
        focused_plan_candidate_id="focused_candidate_1111111111111111",
        focused_plan_review_receipt_id="focused_review_1111111111111111",
    )
    calls: list[dict[str, Any]] = []

    class FocusOrchestrator:
        def run(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(kwargs)
            return {
                "status": "OPENAI_FOCUSED_PLAN_ORCHESTRATION_COMPLETED",
                "focused_plan_candidate_id": review.focused_plan_candidate_id,
                "focused_plan_review_receipt_id": (review.focused_plan_review_receipt_id),
            }

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: decomposition),
        focused_entry_store=SimpleNamespace(load_review=lambda **_: review),
        focused_orchestrator_factory=lambda **_: FocusOrchestrator(),
        focus_readiness=lambda _: {
            "runtime_eligible": True,
            "execution_constraints": [],
        },
    )

    snapshot = coordinator.advance(
        task_id="task-1",
        expected_control_revision=3,
        action_type="FOCUS_SELECT",
        provider_config=OpenAIProviderConfig(),
    )

    assert len(calls) == 1
    assert snapshot["control_revision"] == 5
    assert snapshot["status"] == "FOCUSED_PLAN_RESEARCHER_DECISION_REQUIRED"
    assert snapshot["next_action"] == "COMPILE_FOCUSED_PLAN"


@pytest.mark.parametrize("invalid_kind", ["false_attestation", "duplicate", "self_approval"])
def test_invalid_focused_decision_is_rejected_before_control_intent(
    tmp_path: Path,
    invalid_kind: str,
) -> None:
    control = _start(tmp_path)
    decomposition_artifact = _artifact(
        tmp_path,
        filename="decomposition-index.json",
        artifact_type="task_decomposition_bundle_artifact_index",
        payload={"decomposition_bundle_id": "decomposition_1111111111111111"},
    )
    review_artifact = _artifact(
        tmp_path,
        filename="review-index.json",
        artifact_type="focused_plan_review_artifact_index",
        payload={
            "focused_plan_candidate_id": "focused_candidate_1111111111111111",
            "focused_plan_review_receipt_id": "focused_review_1111111111111111",
        },
    )
    _bind(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id="decomposition_1111111111111111",
        child_artifact=decomposition_artifact,
        payload_digit="2",
    )
    _bind(
        control,
        action=ControlAction.FOCUS_SELECT,
        child_result_type="focused_plan_review_bundle",
        child_result_id="focused_review_1111111111111111",
        child_artifact=review_artifact,
        payload_digit="3",
    )
    decomposition = SimpleNamespace(
        decomposition_bundle_id="decomposition_1111111111111111",
        artifact_index_artifact=decomposition_artifact,
        intent={"raw_text": REQUEST_TEXT},
    )
    review = SimpleNamespace(
        artifact_index_artifact=review_artifact,
        focused_plan_candidate_id="focused_candidate_1111111111111111",
        focused_plan_review_receipt_id="focused_review_1111111111111111",
    )
    candidate = SimpleNamespace(
        proposed_by="proposal-model",
        selections=(
            SimpleNamespace(
                capability_id="pca.analysis.fixture",
                version="0.1.0",
                maturity="EXPERIMENTAL",
            ),
        ),
    )
    entries = SimpleNamespace(
        load_review=lambda **_: review,
        load_candidate=lambda **_: SimpleNamespace(candidate=candidate),
    )
    decision = {
        "action": "APPROVE_FOCUSED_EXECUTION",
        "researcher_id": "researcher-1",
        "decision_reason": "Reviewed the exact focused omissions.",
        "reviewed_all_node_exclusions": True,
        "reviewed_all_capability_class_gaps": True,
        "reviewed_all_dependency_omissions": True,
        "confirms_full_scope_claim_false": True,
        "confirms_omitted_scope_remains_uncompleted": True,
        "approved_experimental_capabilities": ["pca.analysis.fixture@0.1.0"],
    }
    if invalid_kind == "false_attestation":
        decision["reviewed_all_node_exclusions"] = False
    elif invalid_kind == "duplicate":
        decision["approved_experimental_capabilities"] = [
            "pca.analysis.fixture@0.1.0",
            "pca.analysis.fixture@0.1.0",
        ]
    else:
        decision["researcher_id"] = "proposal-model"
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        decomposition_store=SimpleNamespace(load=lambda **_: decomposition),
        focused_entry_store=entries,
    )

    with pytest.raises(ResearchTaskCoordinatorActionError):
        coordinator.advance(
            task_id="task-1",
            expected_control_revision=5,
            action_type="COMPILE_FOCUSED_PLAN",
            researcher_decision=decision,
        )

    state = control.state("task-1")
    assert state.control_revision == 5
    assert state.pending_action_intent is None
