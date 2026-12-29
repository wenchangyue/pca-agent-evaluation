from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.coordinator.models import ControlAction, ControlEvent, ControlEventKind
from pca_research_agent.coordinator.store import (
    ResearchTaskControlStore,
    ResearchTaskControlStoreError,
)
from pca_research_agent.coordinator.task_completion_actions import (
    M5_COORDINATOR_CONTRACT_VERSION,
    M5_F2_ACTIONS,
    M5_F3_ACTIONS,
    M5_F4_ACTIONS,
    M5_F5_ACTIONS,
    M5_TASK_COMPLETION_ACTIONS,
    M5_TASK_COMPLETION_PERMISSION_BY_ACTION,
    project_task_completion_frontier,
    task_completion_action_owner,
)


def test_m5_session_identity_binds_contract_and_exact_retry(tmp_path: Path) -> None:
    store = ResearchTaskControlStore(tmp_path)
    session = store.start_session(
        task_id="m5-session",
        raw_request="研究 SPOP 与 ERG 在前列腺癌中的关系",
        coordinator_contract_version=M5_COORDINATOR_CONTRACT_VERSION,
    )

    assert session.coordinator_contract_version == "m5-0.1.0"
    assert (
        store.start_session(
            task_id="m5-session",
            raw_request="研究 SPOP 与 ERG 在前列腺癌中的关系",
            coordinator_contract_version=M5_COORDINATOR_CONTRACT_VERSION,
        )
        == session
    )
    with pytest.raises(
        ResearchTaskControlStoreError,
        match="different control session",
    ):
        store.start_session(
            task_id="m5-session",
            raw_request="研究 SPOP 与 ERG 在前列腺癌中的关系",
        )


def test_m4_session_cannot_append_m5_action(tmp_path: Path) -> None:
    store = ResearchTaskControlStore(tmp_path)
    store.start_session(task_id="m4-session", raw_request="historical task")

    with (
        store.transaction("m4-session") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="historical coordinator session",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
            payload_sha256="1" * 64,
        )

    assert store.state("m4-session").control_revision == 1


def test_m5_f4_remains_closed_before_e2n_and_e2o_prerequisites(tmp_path: Path) -> None:
    store = ResearchTaskControlStore(tmp_path)
    store.start_session(
        task_id="m5-session",
        raw_request="new product task",
        coordinator_contract_version=M5_COORDINATOR_CONTRACT_VERSION,
    )

    with (
        store.transaction("m5-session") as transaction,
        pytest.raises(
            ResearchTaskControlStoreError,
            match="TASK_COMPLETION_RUNTIME",
        ),
    ):
        transaction.append_action_intent(
            action_type=ControlAction.CAPTURE_REPORT_WRITING_INPUTS,
            payload_sha256="2" * 64,
        )

    assert store.state("m5-session").control_revision == 1


def test_task_completion_family_owner_and_permission_vocabularies_are_complete() -> None:
    family_actions = M5_F2_ACTIONS | M5_F3_ACTIONS | M5_F4_ACTIONS | M5_F5_ACTIONS

    assert family_actions == M5_TASK_COMPLETION_ACTIONS
    assert set(M5_TASK_COMPLETION_PERMISSION_BY_ACTION) == M5_TASK_COMPLETION_ACTIONS
    assert all(task_completion_action_owner(action) for action in M5_TASK_COMPLETION_ACTIONS)


@pytest.mark.parametrize(
    ("delegated", "expected_action", "expected_owner", "expected_permission"),
    [
        (
            {
                "status": "NOT_STARTED",
                "next_action": "PROPOSE_INITIAL_DELIVERY_SCOPE",
            },
            "PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING",
            "RUNTIME",
            "control_prepare_focused_delivery_scope_authoring",
        ),
        (
            {
                "status": "COVERAGE_EPOCH_REVIEW_REQUIRED",
                "next_action": "SELECT_COVERAGE_EPOCH",
                "candidate_ids": ["coverage_epoch_1111111111111111"],
            },
            "SELECT_COVERAGE_EPOCH",
            "RESEARCHER",
            "control_select_coverage_epoch",
        ),
        (
            {
                "status": "REPLAN_REQUIRED",
                "next_action": "REPLAN_OR_RESOLVE_EXECUTION",
            },
            "DECIDE_REPLAN_OR_RESOLVE_EXECUTION",
            "RESEARCHER",
            "control_decide_replan_or_resolve_execution",
        ),
        (
            {
                "status": "TERMINAL_DECISION_REQUIRED",
                "next_action": "PREPARE_RESEARCH_TASK_TERMINAL_DECISION",
                "coverage_matrix": {"status": "BLOCKED"},
            },
            "PREPARE_BLOCKED_RESEARCH_TASK_TERMINAL_DECISION",
            "RUNTIME",
            "control_prepare_blocked_research_task_terminal_decision",
        ),
        (
            {
                "status": "TERMINAL_DECISION_REQUIRED",
                "next_action": "PREPARE_RESEARCH_TASK_TERMINAL_DECISION",
                "coverage_matrix": {"status": "READY_FOR_PARTIAL_REPORT_WRITING"},
            },
            "PREPARE_RESEARCH_TASK_TERMINAL_DECISION",
            "RUNTIME",
            "control_prepare_research_task_terminal_decision",
        ),
    ],
)
def test_completion_frontier_projection_is_closed(
    delegated: dict[str, object],
    expected_action: str,
    expected_owner: str,
    expected_permission: str,
) -> None:
    projection = project_task_completion_frontier(delegated)

    assert projection.to_dict() == {
        "action": expected_action,
        "owner": expected_owner,
        "permission": expected_permission,
        "status": delegated["status"],
    }


def test_control_event_v10_is_additive_and_rejects_legacy_fields() -> None:
    event = ControlEvent(
        schema_version="10.0.0",
        event_id="control_event_1111111111111111",
        task_id="m5-task",
        control_revision=2,
        event_kind=ControlEventKind.ACTION_INTENT,
        occurred_at_utc="2026-08-31T06:00:00Z",
        previous_event_id="control_event_0000000000000000",
        previous_event_sha256="0" * 64,
        session_artifact=None,
        action_type=ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
        action_key_sha256="1" * 64,
        payload_sha256="2" * 64,
        provider_config_identity_sha256=None,
        child_attempt_label="m5-capture-execution-coverage-epoch-1111111111111111",
        decision_recorded_at_utc=None,
        source_action_intent_event_id=None,
        child_result_type=None,
        child_result_id=None,
        child_artifact=None,
        task_completion_route="NORMAL",
        delivery_scope_contract_id="delivery_scope_contract_1111111111111111",
    )
    payload = event.to_dict()
    schema = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "schemas"
            / "research_task_control_event.schema.json"
        ).read_text(encoding="utf-8")
    )
    validator = Draft202012Validator(schema)

    validator.validate(payload)
    assert "plan_id" not in payload
    assert payload["coverage_epoch_id"] is None

    missing = dict(payload)
    missing.pop("task_completion_route")
    assert list(validator.iter_errors(missing))

    legacy = dict(payload)
    legacy["plan_id"] = None
    assert list(validator.iter_errors(legacy))
