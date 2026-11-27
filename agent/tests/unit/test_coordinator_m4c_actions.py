from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from pca_research_agent.coordinator.models import ControlAction
from pca_research_agent.coordinator.service import ResearchTaskCoordinator
from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from pca_research_agent.planning.runtime import WorkNodeRuntimeStatus
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    write_private,
)


def _artifact(
    root: Path,
    *,
    relative_path: str,
    artifact_type: str,
    payload: dict[str, object],
) -> dict[str, object]:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    content = canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="fixture failed",
    )
    write_private(path, content)
    return artifact_reference(
        artifact_type=artifact_type,
        relative_path=relative_path,
        content=content,
    )


def _bootstrap(root: Path) -> ResearchTaskControlStore:
    control = ResearchTaskControlStore(
        root,
        now=lambda: datetime(2026, 8, 12, 12, 0, tzinfo=UTC),
    )
    control.start_session(task_id="task-1", raw_request="Synthetic question")
    actions = (
        (ControlAction.DECOMPOSE, "decomposition_1111111111111111"),
        (ControlAction.FOCUS_SELECT, "focused_review_1111111111111111"),
        (ControlAction.COMPILE_FOCUSED_PLAN, "focused_compilation_1111111111111111"),
    )
    for index, (action, result_id) in enumerate(actions, start=2):
        artifact = _artifact(
            root,
            relative_path=f"task-1/bootstrap/{index}.json",
            artifact_type="bootstrap_fixture",
            payload={"result_id": result_id},
        )
        with control.transaction("task-1") as transaction:
            intent = transaction.append_action_intent(
                action_type=action,
                payload_sha256=str(index) * 64,
                provider_config_identity_sha256=(
                    "9" * 64 if action is not ControlAction.COMPILE_FOCUSED_PLAN else None
                ),
                decision_recorded_at_utc=(
                    "2026-08-12T12:00:00Z"
                    if action is ControlAction.COMPILE_FOCUSED_PLAN
                    else None
                ),
            )
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type="bootstrap_fixture",
                child_result_id=result_id,
                child_artifact=artifact,
            )
    return control


def test_v3_binding_action_writes_one_intent_and_one_binding_only(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    candidate = {
        "plan_id": "plan_1111111111111111",
        "consumer_work_node_id": "work_2222222222222222",
        "work_node_input_binding_id": "input_binding_3333333333333333",
    }
    artifact = _artifact(
        tmp_path,
        relative_path="task-1/work_node_input_bindings/input_binding_3333333333333333/work_node_input_binding.json",
        artifact_type="work_node_input_binding",
        payload=candidate,
    )
    coordinator = ResearchTaskCoordinator.__new__(ResearchTaskCoordinator)
    coordinator._control = control
    coordinator._execution_releases = SimpleNamespace(
        build_input_binding_candidate=lambda **_: candidate
    )
    coordinator._input_binding_store = SimpleNamespace(
        persist=lambda value: artifact if value == candidate else None
    )
    ready = {
        "next_action": ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS.value,
        "permissions": {
            "control_bind_dependent_work_node_inputs": True,
        },
        "next_action_context": {
            "plan_id": candidate["plan_id"],
            "work_node_id": candidate["consumer_work_node_id"],
        },
    }
    final = {"status": "BLOCKED", "next_action": "NONE"}

    with patch.object(
        coordinator,
        "_project_state",
        side_effect=(ready, final),
    ):
        result = coordinator.advance(
            task_id="task-1",
            expected_control_revision=control.state("task-1").control_revision,
            action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
        )

    assert result == final
    events = control.state("task-1").events
    intent, binding = events[-2:]
    assert intent.schema_version == binding.schema_version == "3.0.0"
    assert intent.action_type is ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS
    assert intent.child_attempt_label.startswith("m4c-bind-dependent-work-node-inputs-")
    assert intent.attempt_number is None
    assert binding.child_result_type == "work_node_input_binding"
    assert binding.child_result_id == candidate["work_node_input_binding_id"]
    assert len(events) == 9


def test_v3_action_identity_binds_candidate_payload(tmp_path: Path) -> None:
    control = _bootstrap(tmp_path)
    state = control.state("task-1")
    candidate = {
        "plan_id": "plan_1111111111111111",
        "consumer_work_node_id": "work_2222222222222222",
        "work_node_input_binding_id": "input_binding_3333333333333333",
    }
    payload = canonical_json_bytes(
        candidate,
        error_type=AssertionError,
        error_message="fixture failed",
    )
    payload_sha256 = hashlib.sha256(payload).hexdigest()

    action_key, label = control.action_identity(
        state=state,
        action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
        payload_sha256=payload_sha256,
        provider_config_identity_sha256=None,
        decision_recorded_at_utc=None,
        plan_id=candidate["plan_id"],
        work_node_id=candidate["consumer_work_node_id"],
        attempt_number=None,
        execution_release_sha256=None,
        prior_outcome_id=None,
    )

    assert len(action_key) == 64
    assert label == f"m4c-bind-dependent-work-node-inputs-{action_key[:16]}"


def test_v3_binding_rejects_a_non_binding_child(tmp_path: Path) -> None:
    control = _bootstrap(tmp_path)
    candidate = {
        "plan_id": "plan_1111111111111111",
        "consumer_work_node_id": "work_2222222222222222",
        "work_node_input_binding_id": "input_binding_3333333333333333",
    }
    payload_sha256 = hashlib.sha256(
        canonical_json_bytes(
            candidate,
            error_type=AssertionError,
            error_message="fixture failed",
        )
    ).hexdigest()
    wrong_artifact = _artifact(
        tmp_path,
        relative_path="task-1/wrong.json",
        artifact_type="research_task_action_outcome",
        payload={"wrong": True},
    )

    with control.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            payload_sha256=payload_sha256,
            expected_action=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            plan_id=candidate["plan_id"],
            work_node_id=candidate["consumer_work_node_id"],
        )
        with pytest.raises(
            ResearchTaskControlStoreError,
            match="requires one exact WorkNodeInputBinding child",
        ):
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type="research_task_action_outcome",
                child_result_id="action_outcome_3333333333333333",
                child_artifact=wrong_artifact,
            )

    state = control.state("task-1")
    assert state.pending_action_intent == intent


def test_pending_v3_intent_with_changed_sources_is_write_free_recovery(
    tmp_path: Path,
) -> None:
    control = _bootstrap(tmp_path)
    original = {
        "plan_id": "plan_1111111111111111",
        "consumer_work_node_id": "work_2222222222222222",
        "work_node_input_binding_id": "input_binding_3333333333333333",
    }
    with control.transaction("task-1") as transaction:
        transaction.append_action_intent(
            action_type=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            payload_sha256=hashlib.sha256(
                canonical_json_bytes(
                    original,
                    error_type=AssertionError,
                    error_message="fixture failed",
                )
            ).hexdigest(),
            expected_action=ControlAction.BIND_DEPENDENT_WORK_NODE_INPUTS,
            plan_id=original["plan_id"],
            work_node_id=original["consumer_work_node_id"],
        )
    changed = original | {
        "work_node_input_binding_id": "input_binding_4444444444444444"
    }
    coordinator = ResearchTaskCoordinator.__new__(ResearchTaskCoordinator)
    coordinator._control = control
    coordinator._execution_releases = SimpleNamespace(
        build_input_binding_candidate=lambda **_: changed
    )
    persist_calls = 0

    def persist(_: object) -> None:
        nonlocal persist_calls
        persist_calls += 1

    coordinator._input_binding_store = SimpleNamespace(persist=persist)
    before = control.state("task-1")

    for _ in range(2):
        with control.transaction("task-1") as transaction:
            result = coordinator._advance_m4c_binding(
                transaction=transaction,
                state=transaction.state(),
                snapshot={},
                expected_action_key_sha256=None,
            )
        assert result["status"] == "RECOVERY_REQUIRED"
        assert result["blockers"][0]["code"] == (
            "INPUT_BINDING_RECOVERY_SOURCE_CHANGED"
        )

    after = control.state("task-1")
    assert after.control_revision == before.control_revision
    assert after.pending_action_intent == before.pending_action_intent
    assert persist_calls == 0


@pytest.mark.parametrize(
    ("release_status", "blocker"),
    (
        ("DEPENDENCY_INPUTS_BOUND", "DEPENDENT_WORK_NODE_EXECUTION_NOT_IMPLEMENTED"),
        ("BLOCKED", "PRODUCER_PROVENANCE_CONFLICT"),
    ),
)
def test_current_dependent_preview_exposes_no_action_or_permission(
    tmp_path: Path,
    release_status: str,
    blocker: str,
) -> None:
    control = _bootstrap(tmp_path)
    state = control.state("task-1")
    work_node_id = "work_2222222222222222"
    runtime = SimpleNamespace(
        work_node_id=work_node_id,
        status=WorkNodeRuntimeStatus.READY,
        attempt_count=0,
    )
    release = {
        "execution_release_id": "execution_release_1111111111111111",
        "status": release_status,
        "blocker_codes": (
            []
            if release_status != "BLOCKED"
            else [blocker, "ANALYSIS_UNIT_MISMATCH"]
        ),
        "plan_id": "plan_1111111111111111",
        "work_node_id": work_node_id,
        "work_node_input_binding_id": "input_binding_3333333333333333",
        "work_node_input_binding_artifact": {
            "artifact_type": "work_node_input_binding",
            "relative_path": "task-1/binding.json",
            "sha256": "1" * 64,
            "byte_size": 1,
            "media_type": "application/json",
        },
    }

    class Builder:
        def resolve(self, **_: object) -> object:
            return SimpleNamespace(
                current_history=SimpleNamespace(
                    state=SimpleNamespace(nodes=(runtime,))
                ),
                current_plan=SimpleNamespace(
                    plan_id=release["plan_id"],
                    nodes=(SimpleNamespace(work_node_id=work_node_id),),
                ),
            )

        def build(self, **_: object) -> dict[str, object]:
            return release

        def build_input_binding_candidate(self, **_: object) -> object:
            raise AssertionError("A current preview must not propose another binding")

    coordinator = ResearchTaskCoordinator(
        tmp_path,
        control_store=control,
        execution_release_builder=Builder(),  # type: ignore[arg-type]
        execution_release_store=SimpleNamespace(  # type: ignore[arg-type]
            persist=lambda _: {
                "artifact_type": "work_node_execution_release",
                "relative_path": "task-1/release.json",
                "sha256": "2" * 64,
                "byte_size": 1,
                "media_type": "application/json",
            }
        ),
    )
    before = control.state("task-1").control_revision

    snapshot = coordinator._project_m4b_execution(
        state,
        {"status": "EXECUTION_FRONTIER", "next_action": "NONE"},
    )

    assert snapshot["next_action"] == "NONE"
    assert not any(snapshot["permissions"].values())
    assert snapshot["blockers"][0]["code"] == blocker
    if release_status == "BLOCKED":
        assert [item["code"] for item in snapshot["blockers"]] == [
            blocker,
            "ANALYSIS_UNIT_MISMATCH",
        ]
        assert snapshot["next_action_context"][
            "work_node_input_binding_id"
        ] == release["work_node_input_binding_id"]
    assert control.state("task-1").control_revision == before
