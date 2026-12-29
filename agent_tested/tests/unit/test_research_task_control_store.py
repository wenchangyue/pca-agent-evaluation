from __future__ import annotations

import hashlib
import json
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from threading import Event

import pytest
from jsonschema import Draft202012Validator, ValidationError

from pca_research_agent.coordinator import (
    ControlAction,
    ControlEventKind,
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from pca_research_agent.runtime.store_primitives import (
    artifact_reference,
    canonical_json_bytes,
    write_private,
)

NOW = datetime(2026, 8, 12, 12, 0, tzinfo=UTC)
PROVIDER_SHA = "1" * 64
PAYLOAD_SHA = "2" * 64


def _store(root: Path) -> ResearchTaskControlStore:
    return ResearchTaskControlStore(root, now=lambda: NOW)


def _canonical(payload: dict[str, object]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="fixture JSON failed",
    )


def _child_artifact(
    root: Path,
    *,
    task_id: str,
    filename: str,
    payload: dict[str, object],
    artifact_type: str = "test_child",
) -> dict[str, object]:
    path = root / task_id / "children" / filename
    path.parent.mkdir(mode=0o700, exist_ok=True)
    content = _canonical(payload)
    write_private(path, content)
    return artifact_reference(
        artifact_type=artifact_type,
        relative_path=path.relative_to(root).as_posix(),
        content=content,
    )


def _host_artifact(
    root: Path,
    *,
    task_id: str,
    filename: str,
    payload: dict[str, object],
    artifact_type: str,
) -> dict[str, object]:
    return _child_artifact(
        root,
        task_id=task_id,
        filename=filename,
        payload=payload,
        artifact_type=artifact_type,
    )


def _start(root: Path, task_id: str = "task-1") -> ResearchTaskControlStore:
    store = _store(root)
    store.start_session(
        task_id=task_id,
        raw_request="  AR in prostate cancer\r\n",
        conversation_context="  PRODUCT_DEVELOPMENT  ",
    )
    return store


def _complete_bootstrap(
    root: Path,
    store: ResearchTaskControlStore,
    *,
    task_id: str = "task-1",
) -> None:
    for index, action in enumerate(
        (
            ControlAction.DECOMPOSE,
            ControlAction.FOCUS_SELECT,
            ControlAction.COMPILE_FOCUSED_PLAN,
        ),
        start=1,
    ):
        child = _child_artifact(
            root,
            task_id=task_id,
            filename=f"bootstrap-{index}.json",
            payload={"id": index},
        )
        options: dict[str, object] = {
            "action_type": action,
            "payload_sha256": str(index + 2) * 64,
        }
        if action is ControlAction.COMPILE_FOCUSED_PLAN:
            options["decision_recorded_at_utc"] = "2026-08-12T12:00:00Z"
        else:
            options["provider_config_identity_sha256"] = PROVIDER_SHA
        with store.transaction(task_id) as transaction:
            intent = transaction.append_action_intent(**options)  # type: ignore[arg-type]
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type="test_child",
                child_result_id=f"bootstrap-{index}",
                child_artifact=child,
            )


def test_start_session_is_normalized_private_and_idempotent(tmp_path: Path) -> None:
    store = _store(tmp_path)

    first = store.start_session(
        task_id="task-1",
        raw_request="  AR in prostate cancer\r\n",
        conversation_context="  PRODUCT_DEVELOPMENT  ",
    )
    second = store.start_session(
        task_id="task-1",
        raw_request="AR in prostate cancer\n",
        conversation_context="PRODUCT_DEVELOPMENT",
    )
    state = store.state("task-1")

    assert first == second == state.session
    assert first.normalized_request == "AR in prostate cancer"
    assert first.request_sha256 == hashlib.sha256(b"AR in prostate cancer").hexdigest()
    assert state.control_revision == 1
    assert [event.event_kind for event in state.events] == [ControlEventKind.SESSION_STARTED]
    for path in (
        tmp_path / "task-1" / "control" / "session.json",
        tmp_path / "task-1" / "control" / "events.jsonl",
        tmp_path / "task-1" / "control" / ".control.lock",
    ):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE((tmp_path / "task-1" / "control").stat().st_mode) == 0o700


def test_private_control_files_remain_writable_under_restrictive_umask(
    tmp_path: Path,
) -> None:
    original_umask = os.umask(0o200)
    try:
        store = _store(tmp_path)
        store.start_session(task_id="task-1", raw_request="研究 TP53")
    finally:
        os.umask(original_umask)

    control_root = tmp_path / "task-1" / "control"
    for filename in (".control.lock", "events.jsonl", "session.json"):
        assert stat.S_IMODE((control_root / filename).stat().st_mode) == 0o600
    assert store.state("task-1").control_revision == 1


def test_task_id_collision_and_unsafe_task_id_fail_closed(tmp_path: Path) -> None:
    store = _start(tmp_path)

    with pytest.raises(ResearchTaskControlStoreError, match="different control session"):
        store.start_session(task_id="task-1", raw_request="Different question")
    for unsafe in ("../task", "task/child", ".hidden", "task..other", ""):
        with pytest.raises(ResearchTaskControlStoreError, match="task_id is unsafe"):
            store.start_session(task_id=unsafe, raw_request="question")


def test_action_intent_is_durable_idempotent_and_recovery_visible(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)

    with store.transaction("task-1") as transaction:
        first = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
    with store.transaction("task-1") as transaction:
        retry = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            provider_config_identity_sha256=PROVIDER_SHA,
        )

    state = store.state("task-1")
    assert retry == first == state.pending_action_intent
    assert first.child_attempt_label == f"m4a-decompose-{first.action_key_sha256[:16]}"
    assert state.control_revision == 2
    assert len(state.events) == 2
    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="different action intent",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="3" * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )


def test_binding_verifies_exact_child_and_advances_action_order(tmp_path: Path) -> None:
    store = _start(tmp_path)
    child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="decomposition.json",
        payload={"bundle_id": "bundle_1"},
    )

    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
        binding = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="bundle_1",
            child_artifact=child,
        )
    with store.transaction("task-1") as transaction:
        retry = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="bundle_1",
            child_artifact=child,
        )
        focus_intent = transaction.append_action_intent(
            action_type=ControlAction.FOCUS_SELECT,
            payload_sha256="4" * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )

    assert retry == binding
    assert focus_intent.action_type is ControlAction.FOCUS_SELECT
    state = store.state("task-1")
    assert state.control_revision == 4
    assert state.pending_action_intent == focus_intent
    assert state.latest_binding == binding


def test_compile_intent_requires_fixed_decision_time(tmp_path: Path) -> None:
    store = _start(tmp_path)
    for index, action in enumerate(
        (ControlAction.DECOMPOSE, ControlAction.FOCUS_SELECT),
        start=1,
    ):
        child = _child_artifact(
            tmp_path,
            task_id="task-1",
            filename=f"child-{index}.json",
            payload={"id": index},
        )
        with store.transaction("task-1") as transaction:
            intent = transaction.append_action_intent(
                action_type=action,
                payload_sha256=str(index + 4) * 64,
                provider_config_identity_sha256=PROVIDER_SHA,
            )
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type="test_child",
                child_result_id=f"child-{index}",
                child_artifact=child,
            )

    with store.transaction("task-1") as transaction:
        with pytest.raises(
            ResearchTaskControlStoreError,
            match="fixed researcher decision time",
        ):
            transaction.append_action_intent(
                action_type=ControlAction.COMPILE_FOCUSED_PLAN,
                payload_sha256="7" * 64,
            )
        intent = transaction.append_action_intent(
            action_type=ControlAction.COMPILE_FOCUSED_PLAN,
            payload_sha256="7" * 64,
            decision_recorded_at_utc="2026-08-12T12:00:00Z",
        )

    assert intent.provider_config_identity_sha256 is None
    assert intent.decision_recorded_at_utc == "2026-08-12T12:00:00Z"


def test_historical_bootstrap_events_keep_exact_v1_field_set(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    _complete_bootstrap(tmp_path, store)

    lines = (
        (tmp_path / "task-1" / "control" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    )
    payloads = [json.loads(line) for line in lines]

    assert {payload["schema_version"] for payload in payloads} == {"1.0.0"}
    for payload in payloads:
        assert "plan_id" not in payload
        assert "work_node_id" not in payload
        assert "attempt_number" not in payload
        assert "execution_release_sha256" not in payload
        assert "prior_outcome_id" not in payload
    assert store.state("task-1").control_revision == 7


def test_repeated_m4b_actions_preserve_ordered_bindings_and_distinct_keys(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    _complete_bootstrap(tmp_path, store)
    first_child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="outcome-1.json",
        payload={"outcome_id": "outcome_1"},
    )
    second_child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="outcome-2.json",
        payload={"outcome_id": "outcome_2"},
    )
    common = {
        "action_type": ControlAction.EXECUTE_NEXT_WORK_NODE,
        "expected_action": ControlAction.EXECUTE_NEXT_WORK_NODE,
        "payload_sha256": "6" * 64,
        "plan_id": "plan_1234567890abcdef",
        "work_node_id": "work_1234567890abcdef",
    }

    with store.transaction("task-1") as transaction:
        first_intent = transaction.append_action_intent(
            **common,
            attempt_number=1,
            execution_release_sha256="7" * 64,
        )
        first_binding = transaction.append_action_binding(
            source_action_intent_event_id=first_intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id="outcome_1",
            child_artifact=first_child,
        )
    with store.transaction("task-1") as transaction:
        second_intent = transaction.append_action_intent(
            **common,
            attempt_number=2,
            execution_release_sha256="8" * 64,
            prior_outcome_id="outcome_1",
        )
        second_binding = transaction.append_action_binding(
            source_action_intent_event_id=second_intent.event_id,
            child_result_type="research_task_action_outcome",
            child_result_id="outcome_2",
            child_artifact=second_child,
        )

    state = store.state("task-1")
    assert first_intent.schema_version == second_intent.schema_version == "2.0.0"
    assert first_intent.action_key_sha256 != second_intent.action_key_sha256
    assert first_intent.child_attempt_label.startswith("m4b-execute-next-work-node-")
    assert [
        event.source_action_intent_event_id
        for event in state.events
        if event.event_kind is ControlEventKind.ACTION_BINDING
    ][-2:] == [first_intent.event_id, second_intent.event_id]
    assert state.latest_binding == second_binding
    assert first_binding.schema_version == second_binding.schema_version == "2.0.0"


def test_m4b_intent_requires_snapshot_action_and_replays_exact_identity(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    _complete_bootstrap(tmp_path, store)
    options = {
        "action_type": ControlAction.DECIDE_WORK_NODE_RETRY,
        "payload_sha256": "9" * 64,
        "plan_id": "plan_1234567890abcdef",
        "work_node_id": "work_1234567890abcdef",
        "attempt_number": 1,
        "execution_release_sha256": None,
        "prior_outcome_id": "outcome_1234567890abcdef",
    }

    with store.transaction("task-1") as transaction:
        with pytest.raises(
            ResearchTaskControlStoreError,
            match="fully verified snapshot",
        ):
            transaction.append_action_intent(**options)  # type: ignore[arg-type]
        intent = transaction.append_action_intent(
            **options,
            expected_action=ControlAction.DECIDE_WORK_NODE_RETRY,
        )
    with store.transaction("task-1") as transaction:
        replay = transaction.append_action_intent(
            **options,
            expected_action=ControlAction.DECIDE_WORK_NODE_RETRY,
        )
        with pytest.raises(
            ResearchTaskControlStoreError,
            match="different action intent",
        ):
            transaction.append_action_intent(
                **(options | {"attempt_number": 2}),
                expected_action=ControlAction.DECIDE_WORK_NODE_RETRY,
            )

    assert replay == intent


@pytest.mark.parametrize("target", ["session", "event", "truncation"])
def test_tamper_or_truncation_fails_closed(tmp_path: Path, target: str) -> None:
    store = _start(tmp_path)
    session_path = tmp_path / "task-1" / "control" / "session.json"
    events_path = tmp_path / "task-1" / "control" / "events.jsonl"

    if target == "session":
        payload = json.loads(session_path.read_text(encoding="utf-8"))
        payload["normalized_request"] = "tampered"
        payload["request_sha256"] = hashlib.sha256(b"tampered").hexdigest()
        session_path.write_bytes(_canonical(payload))
        os.chmod(session_path, 0o600)
    elif target == "event":
        payload = json.loads(events_path.read_text(encoding="utf-8"))
        payload["occurred_at_utc"] = "2026-08-12T12:00:01Z"
        events_path.write_bytes(_canonical(payload))
        os.chmod(events_path, 0o600)
    else:
        events_path.write_bytes(events_path.read_bytes()[:-1])

    with pytest.raises(ResearchTaskControlStoreError):
        store.state("task-1")


def test_rehashed_action_identity_tamper_fails_deterministic_replay(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    with store.transaction("task-1") as transaction:
        transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
    events_path = tmp_path / "task-1" / "control" / "events.jsonl"
    lines = events_path.read_text(encoding="utf-8").splitlines()
    intent = json.loads(lines[1])
    intent["action_key_sha256"] = "0" * 64
    intent["child_attempt_label"] = "m4a-decompose-0000000000000000"
    intent["event_id"] = ""
    intent["event_id"] = "control_event_" + hashlib.sha256(_canonical(intent)).hexdigest()[:16]
    events_path.write_bytes(_canonical(json.loads(lines[0])) + _canonical(intent))
    os.chmod(events_path, 0o600)

    with pytest.raises(ResearchTaskControlStoreError, match="deterministic replay"):
        store.state("task-1")


def test_child_artifact_tamper_does_not_corrupt_control_chain(tmp_path: Path) -> None:
    store = _start(tmp_path)
    child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="child.json",
        payload={"id": 1},
    )
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="test_child",
            child_result_id="child-1",
            child_artifact=child,
        )

    child_path = tmp_path / str(child["relative_path"])
    child_path.write_bytes(_canonical({"id": 2}))
    os.chmod(child_path, 0o600)
    state = store.state("task-1")
    assert state.control_revision == 3
    with pytest.raises(ResearchTaskControlStoreError, match="integrity check"):
        store.verify_child_artifact(task_id="task-1", artifact=child)


def test_child_artifact_symlinked_parent_is_rejected(tmp_path: Path) -> None:
    store = _start(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir(mode=0o700)
    content = _canonical({"id": 1})
    write_private(outside / "child.json", content)
    (tmp_path / "task-1" / "linked").symlink_to(
        outside,
        target_is_directory=True,
    )
    artifact = artifact_reference(
        artifact_type="test_child",
        relative_path="task-1/linked/child.json",
        content=content,
    )

    with pytest.raises(ResearchTaskControlStoreError, match="parent path"):
        store.verify_child_artifact(task_id="task-1", artifact=artifact)


def test_symlinked_control_root_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "task-1").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (tmp_path / "task-1" / "control").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ResearchTaskControlStoreError, match="trusted directory"):
        _store(tmp_path).start_session(task_id="task-1", raw_request="question")


def test_concurrent_identical_session_start_produces_one_event(tmp_path: Path) -> None:
    store = _store(tmp_path)

    def start() -> str:
        return store.start_session(
            task_id="task-1",
            raw_request="AR in prostate cancer",
        ).control_session_id

    with ThreadPoolExecutor(max_workers=4) as executor:
        session_ids = list(executor.map(lambda _: start(), range(8)))

    assert len(set(session_ids)) == 1
    state = store.state("task-1")
    assert state.control_revision == 1
    assert len(state.events) == 1


def test_read_state_holds_shared_lock_until_projection_finishes(tmp_path: Path) -> None:
    store = _start(tmp_path)
    writer_entered = Event()

    def enter_writer() -> None:
        with store.transaction("task-1"):
            writer_entered.set()

    with ThreadPoolExecutor(max_workers=1) as executor:
        with store.read_state("task-1") as state:
            future = executor.submit(enter_writer)
            assert state.control_revision == 1
            assert not writer_entered.wait(timeout=0.1)
        future.result(timeout=2)

    assert writer_entered.is_set()


def test_host_v4_intent_binding_replays_and_preserves_old_event_shape(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    executor_sha = "7" * 64
    request = _host_artifact(
        tmp_path,
        task_id="task-1",
        filename="model-action-request.json",
        payload={"request_id": "model_action_request_1"},
        artifact_type="research_task_model_action_request",
    )
    child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="host-decomposition.json",
        payload={"bundle_id": "bundle_host_1"},
    )

    action_key, attempt_label = store.action_identity(
        state=store.state("task-1"),
        action_type=ControlAction.DECOMPOSE,
        payload_sha256=PAYLOAD_SHA,
        provider_config_identity_sha256=None,
        decision_recorded_at_utc=None,
        execution_mode="CODEX_HOST_HANDOFF",
        model_executor_identity_sha256=executor_sha,
    )
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
            model_action_request_artifact=request,
        )
        replay = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
            model_action_request_artifact=request,
        )

    assert replay == intent
    assert intent.schema_version == "4.0.0"
    assert intent.action_key_sha256 == action_key
    assert intent.child_attempt_label == attempt_label
    assert attempt_label == f"m4e-decompose-{action_key[:16]}"
    assert intent.provider_config_identity_sha256 is None
    assert intent.model_executor_identity_sha256 == executor_sha
    assert intent.model_action_request_artifact == request
    assert intent.model_action_receipt_artifact is None
    assert (
        not {
            "plan_id",
            "work_node_id",
            "attempt_number",
            "execution_release_sha256",
            "prior_outcome_id",
        }
        & intent.to_dict().keys()
    )
    assert (
        not {
            "model_executor_identity_sha256",
            "model_action_request_artifact",
            "model_action_receipt_artifact",
        }
        & store.state("task-1").events[0].to_dict().keys()
    )

    intent_sha = hashlib.sha256(_canonical(intent.to_dict())).hexdigest()
    receipt = _host_artifact(
        tmp_path,
        task_id="task-1",
        filename="model-action-receipt.json",
        payload={
            "intent_event_id": intent.event_id,
            "intent_event_sha256": intent_sha,
        },
        artifact_type="research_task_model_action_receipt",
    )
    with store.transaction("task-1") as transaction:
        binding = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="bundle_host_1",
            child_artifact=child,
            model_action_receipt_artifact=receipt,
        )
        binding_replay = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="bundle_host_1",
            child_artifact=child,
            model_action_receipt_artifact=receipt,
        )

    assert binding_replay == binding
    assert binding.schema_version == "4.0.0"
    assert binding.model_executor_identity_sha256 is None
    assert binding.model_action_request_artifact is None
    assert binding.model_action_receipt_artifact == receipt
    assert store.state("task-1").latest_binding == binding


def test_host_v4_pending_intent_rejects_substitution_and_requires_receipt(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    request = _host_artifact(
        tmp_path,
        task_id="task-1",
        filename="request.json",
        payload={"request_id": "request_1"},
        artifact_type="research_task_model_action_request",
    )
    alternate_request = _host_artifact(
        tmp_path,
        task_id="task-1",
        filename="request-alternate.json",
        payload={"request_id": "request_2"},
        artifact_type="research_task_model_action_request",
    )
    child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="child.json",
        payload={"bundle_id": "bundle_host_1"},
    )
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256="7" * 64,
            model_action_request_artifact=request,
        )
    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="different action intent",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256=PAYLOAD_SHA,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256="7" * 64,
            model_action_request_artifact=alternate_request,
        )
    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="requires a model action receipt",
        ),
    ):
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="bundle_host_1",
            child_artifact=child,
        )


def test_host_handoff_rejects_actions_outside_the_three_allowed_branches(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    executor_sha = "7" * 64
    for index, action in enumerate(
        (ControlAction.DECOMPOSE, ControlAction.FOCUS_SELECT),
        start=1,
    ):
        request = _host_artifact(
            tmp_path,
            task_id="task-1",
            filename=f"request-{index}.json",
            payload={"request_id": f"request_{index}"},
            artifact_type="research_task_model_action_request",
        )
        child = _child_artifact(
            tmp_path,
            task_id="task-1",
            filename=f"host-child-{index}.json",
            payload={"id": index},
        )
        with store.transaction("task-1") as transaction:
            intent = transaction.append_action_intent(
                action_type=action,
                payload_sha256=str(index + 2) * 64,
                execution_mode="CODEX_HOST_HANDOFF",
                model_executor_identity_sha256=executor_sha,
                model_action_request_artifact=request,
            )
        receipt = _host_artifact(
            tmp_path,
            task_id="task-1",
            filename=f"receipt-{index}.json",
            payload={"intent_event_id": intent.event_id},
            artifact_type="research_task_model_action_receipt",
        )
        with store.transaction("task-1") as transaction:
            transaction.append_action_binding(
                source_action_intent_event_id=intent.event_id,
                child_result_type="test_child",
                child_result_id=f"host-child-{index}",
                child_artifact=child,
                model_action_receipt_artifact=receipt,
            )

    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="permits only DECOMPOSE, FOCUS_SELECT, or AUTHOR_EVIDENCE_ENTRY",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.COMPILE_FOCUSED_PLAN,
            payload_sha256="5" * 64,
            decision_recorded_at_utc="2026-08-12T12:00:00Z",
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256=executor_sha,
        )

    with store.transaction("task-1") as transaction:
        compile_intent = transaction.append_action_intent(
            action_type=ControlAction.COMPILE_FOCUSED_PLAN,
            payload_sha256="5" * 64,
            decision_recorded_at_utc="2026-08-12T12:00:00Z",
        )
    assert compile_intent.schema_version == "1.0.0"
    assert compile_intent.child_attempt_label.startswith("m4a-")


def _bind_decompose(root: Path, store: ResearchTaskControlStore) -> None:
    child = _child_artifact(
        root,
        task_id="task-1",
        filename="decomposition.json",
        payload={"bundle_id": "decomposition_0123456789abcdef"},
    )
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="task_decomposition_bundle",
            child_result_id="decomposition_0123456789abcdef",
            child_artifact=child,
        )


def test_v5_evidence_branch_only_follows_bound_decompose_and_is_terminal(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    request = _host_artifact(
        tmp_path,
        task_id="task-1",
        filename="evidence-request.json",
        payload={"request_id": "evidence-request"},
        artifact_type="research_task_model_action_request",
    )
    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="Expected control action DECOMPOSE",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            payload_sha256="5" * 64,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256="7" * 64,
            model_action_request_artifact=request,
        )

    _bind_decompose(tmp_path, store)
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            payload_sha256="5" * 64,
            expected_action=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256="7" * 64,
            model_action_request_artifact=request,
        )
    assert intent.schema_version == "5.0.0"
    assert intent.child_attempt_label.startswith("m4f-")
    assert "plan_id" not in intent.to_dict()
    assert "model_action_request_artifact" in intent.to_dict()

    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="requires CODEX_HOST_HANDOFF",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            payload_sha256="5" * 64,
            expected_action=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            model_executor_identity_sha256="7" * 64,
            model_action_request_artifact=request,
        )

    child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="evidence-entry-index.json",
        payload={"bundle_id": "evidence_entry_0123456789abcdef"},
        artifact_type="evidence_entry_artifact_index",
    )
    receipt = _host_artifact(
        tmp_path,
        task_id="task-1",
        filename="evidence-receipt.json",
        payload={"intent_event_id": intent.event_id},
        artifact_type="research_task_model_action_receipt",
    )
    with store.transaction("task-1") as transaction:
        binding = transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="evidence_entry_bundle",
            child_result_id="evidence_entry_0123456789abcdef",
            child_artifact=child,
            model_action_receipt_artifact=receipt,
        )
    assert binding.schema_version == "5.0.0"

    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="Evidence-entry branch is terminal",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.FOCUS_SELECT,
            payload_sha256="6" * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )


def test_legacy_control_event_schema_rejects_evidence_action(
    tmp_path: Path,
) -> None:
    store = _start(tmp_path)
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.DECOMPOSE,
            payload_sha256="2" * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
    payload = intent.to_dict()
    payload["action_type"] = ControlAction.AUTHOR_EVIDENCE_ENTRY.value
    schema = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "schemas"
            / "research_task_control_event.schema.json"
        ).read_text(encoding="utf-8")
    )

    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(payload)


def test_evidence_entry_authoring_rejects_provider_mode(tmp_path: Path) -> None:
    store = _start(tmp_path)
    _bind_decompose(tmp_path, store)

    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="requires CODEX_HOST_HANDOFF",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            payload_sha256="5" * 64,
            expected_action=ControlAction.AUTHOR_EVIDENCE_ENTRY,
        )


def test_v5_evidence_branch_cannot_replace_bound_focus(tmp_path: Path) -> None:
    store = _start(tmp_path)
    _bind_decompose(tmp_path, store)
    child = _child_artifact(
        tmp_path,
        task_id="task-1",
        filename="focus.json",
        payload={"selection_id": "focus_1"},
    )
    with store.transaction("task-1") as transaction:
        intent = transaction.append_action_intent(
            action_type=ControlAction.FOCUS_SELECT,
            payload_sha256="3" * 64,
            provider_config_identity_sha256=PROVIDER_SHA,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type="focused_selection_bundle",
            child_result_id="focus_1",
            child_artifact=child,
        )
    with (
        store.transaction("task-1") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="Expected control action COMPILE_FOCUSED_PLAN",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.AUTHOR_EVIDENCE_ENTRY,
            payload_sha256="5" * 64,
            execution_mode="CODEX_HOST_HANDOFF",
            model_executor_identity_sha256="7" * 64,
        )
