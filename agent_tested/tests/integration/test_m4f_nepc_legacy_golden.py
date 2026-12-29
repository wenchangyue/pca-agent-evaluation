from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ControlEvent,
    ResearchTaskControlStore,
    ResearchTaskCoordinator,
)
from pca_research_agent.coordinator.model_handoff import (
    ResearchTaskModelActionStore,
    build_model_action_receipt,
    build_model_action_request,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from tests.fixtures.non_recipe_registry import legacy_registry_kwargs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = PROJECT_ROOT / "runs"
GOLDEN_PATH = PROJECT_ROOT / "tests" / "fixtures" / "m4f_nepc_legacy_golden.json"


def _canonical(payload: dict[str, object]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=AssertionError,
        error_message="golden payload is not canonical JSON",
    )


def test_real_nepc_v1_v4_bytes_and_v01_handoff_remain_exact(tmp_path: Path) -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    task_id = str(golden["task_id"])
    run_root = RUNS_ROOT / task_id
    if not run_root.exists():
        pytest.skip("real NEPC pilot run is not present in this checkout")

    raw_lines = (run_root / "control" / "events.jsonl").read_bytes().splitlines(keepends=True)
    assert len(raw_lines) == len(golden["event_lines"])
    for raw_line, expected in zip(
        raw_lines,
        golden["event_lines"],
        strict=True,
    ):
        payload = json.loads(raw_line)
        restored = ControlEvent.from_dict(payload)
        assert _canonical(restored.to_dict()) == raw_line
        assert hashlib.sha256(raw_line).hexdigest() == expected["sha256"]
        assert restored.event_id == expected["event_id"]
        assert restored.schema_version == expected["schema_version"]
        assert restored.action_key_sha256 == expected["action_key_sha256"]

    state = ResearchTaskControlStore(RUNS_ROOT).state(task_id)
    assert state.control_revision == golden["control_revision"]
    request_store = ResearchTaskModelActionStore(RUNS_ROOT)
    request, request_artifact = request_store.load_request(
        task_id=task_id,
        model_action_request_id=golden["request"]["model_action_request_id"],
    )
    receipt, receipt_artifact = request_store.load_receipt(
        task_id=task_id,
        model_action_receipt_id=golden["receipt"]["model_action_receipt_id"],
    )
    assert request["schema_version"] == receipt["schema_version"] == "0.1.0"
    assert request_artifact["sha256"] == golden["request"]["file_sha256"]
    assert receipt_artifact["sha256"] == golden["receipt"]["file_sha256"]

    rebuilt_request = build_model_action_request(
        task_id=task_id,
        control_session_id=request["control_session_id"],
        action_type=ControlAction(request["action_type"]),
        action_key_sha256=request["action_key_sha256"],
        child_attempt_label=request["child_attempt_label"],
        context_payload_sha256=request["context_payload_sha256"],
        control_session_artifact=request["control_session_artifact"],
        control_session_request_sha256=(request["control_session_request_sha256"]),
        action_predecessor_artifact=request["action_predecessor_artifact"],
        registry_identities=request["registry_identities"],
        preexisting_result_ids=request["preexisting_result_ids"],
        model_executor_identity_sha256=(request["model_executor_identity_sha256"]),
    )
    assert rebuilt_request == request
    assert (
        rebuilt_request["model_action_request_id"] == golden["request"]["model_action_request_id"]
    )

    source_intent = next(
        event
        for event in state.events
        if event.event_id == receipt["source_action_intent_event_id"]
    )
    rebuilt_receipt = build_model_action_receipt(
        request=request,
        request_artifact=request_artifact,
        source_action_intent=source_intent,
        child_result_type=receipt["child_result_type"],
        child_result_id=receipt["child_result_id"],
        child_artifact=receipt["child_artifact"],
        stage_receipts=receipt["stage_receipts"],
    )
    assert rebuilt_receipt == receipt
    assert (
        rebuilt_receipt["model_action_receipt_id"] == golden["receipt"]["model_action_receipt_id"]
    )

    legacy = ResearchTaskCoordinator(
        RUNS_ROOT,
        **legacy_registry_kwargs(tmp_path),
        focus_readiness=lambda _: {
            "runtime_eligible": False,
            "execution_constraints": [],
        },
    ).inspect(task_id=task_id)
    assert legacy["control_revision"] == golden["control_revision"]
    assert legacy["phase"] == golden["legacy_projection"]["phase"]
    assert legacy["status"] == golden["legacy_projection"]["status"]
    assert legacy["blockers"][0]["code"] == golden["legacy_projection"]["blocker_code"]

    current = ResearchTaskCoordinator(RUNS_ROOT, **legacy_registry_kwargs(tmp_path)).inspect(task_id=task_id)
    assert current["control_revision"] == golden["control_revision"]
    assert current["phase"] == golden["m4f_projection"]["phase"]
    assert current["status"] == golden["m4f_projection"]["status"]
    assert current["next_action"] == golden["m4f_projection"]["next_action"]
    assert (
        current["next_action_context"]["eligible_lane_count"]
        == golden["m4f_projection"]["eligible_lane_count"]
    )
