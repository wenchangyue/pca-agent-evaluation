from __future__ import annotations

import hashlib
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.store import ResearchTaskControlTransaction
from pca_research_agent.decomposition.execution_constraints import (
    capability_execution_scope,
)
from pca_research_agent.providers import OpenAIProviderConfig
from tests.fixtures.m5_end_to_end_builder import (
    PROPOSER,
    REVIEWER,
    analysis_review,
    build_m5_system_harness,
    delivery_scope_authoring,
    delivery_scope_decision,
    delivery_scope_review,
    report_decision,
    report_proposal,
    report_review,
    stage_receipt,
    terminal_decision,
)


def _advance(
    coordinator: Any,
    state: dict[str, Any],
    action: ControlAction,
    **kwargs: Any,
) -> dict[str, Any]:
    before = int(state["control_revision"])
    result = coordinator.advance(
        task_id=state["task_id"],
        expected_control_revision=before,
        action_type=action,
        **kwargs,
    )
    assert result["control_revision"] == before + 2
    return result


def _model_action(
    coordinator: Any,
    state: dict[str, Any],
    *,
    action: ControlAction,
    executor: dict[str, str],
    result_builder: Callable[[dict[str, Any]], dict[str, Any]],
    session_digit: str,
    independence: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    before = int(state["control_revision"])
    prepared = coordinator.prepare_research_task_model_action(
        task_id=state["task_id"],
        expected_control_revision=before,
        action_type=action,
        executor_assertion=executor,
    )
    assert prepared["control_revision"] == before + 1
    replay = coordinator.prepare_research_task_model_action(
        task_id=state["task_id"],
        expected_control_revision=prepared["control_revision"],
        action_type=action,
        executor_assertion=executor,
    )
    assert replay == prepared
    result = result_builder(prepared)
    adopted = coordinator.adopt_research_task_model_action_result(
        task_id=state["task_id"],
        expected_control_revision=prepared["control_revision"],
        action_type=action,
        action_key_sha256=prepared["action_key_sha256"],
        child_result_id="",
        structured_result=result,
        stage_receipts=stage_receipt(
            prepared,
            result=result,
            executor=executor,
            session_digit=session_digit,
            independence=independence,
        ),
    )
    assert adopted["control_revision"] == before + 2
    return adopted, prepared


def test_m5_product_spine_reaches_honest_partial_terminal_with_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = build_m5_system_harness(tmp_path)
    coordinator = harness.coordinator
    descriptor = next(
        item
        for item in harness.capability_registry.capabilities()
        if item.capability_id == "pca.survival.tp53_pfs"
    )
    execution_scope = capability_execution_scope(
        capability_class=descriptor.capability_class,
        network_required=descriptor.network_required,
        resource_ids=descriptor.resource_ids,
    )
    assert descriptor.resource_ids == ("pca.test_fixture.synthetic_local_data",)
    assert execution_scope.uses_registered_dataset is False
    assert execution_scope.requires_data_download is False
    state = coordinator.start(
        task_id=harness.task_id,
        raw_request=harness.request_text,
        coordinator_contract_version="m5-0.1.0",
    )
    assert state["next_action"] == ControlAction.DECOMPOSE.value

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="not the current next action",
    ):
        coordinator.advance(
            task_id=harness.task_id,
            expected_control_revision=state["control_revision"],
            action_type=ControlAction.FOCUS_SELECT,
            provider_config=OpenAIProviderConfig(),
        )
    with pytest.raises(ResearchTaskCoordinatorActionError, match="stale"):
        coordinator.advance(
            task_id=harness.task_id,
            expected_control_revision=0,
            action_type=ControlAction.DECOMPOSE,
            provider_config=OpenAIProviderConfig(),
        )
    assert coordinator.inspect(task_id=harness.task_id)["control_revision"] == 1

    state = _advance(
        coordinator,
        state,
        ControlAction.DECOMPOSE,
        provider_config=OpenAIProviderConfig(),
    )
    state = _advance(
        coordinator,
        state,
        ControlAction.FOCUS_SELECT,
        provider_config=OpenAIProviderConfig(),
    )
    state = _advance(
        coordinator,
        state,
        ControlAction.COMPILE_FOCUSED_PLAN,
        researcher_decision=harness.focused_researcher_decision(),
    )

    original_prepare = coordinator._m5_focused_scope.prepare_authoring
    monkeypatch.setattr(
        coordinator._m5_focused_scope,
        "prepare_authoring",
        lambda **_: (_ for _ in ()).throw(
            KeyboardInterrupt("simulated loss after intent before child")
        ),
    )
    with pytest.raises(KeyboardInterrupt, match="after intent before child"):
        coordinator.advance(
            task_id=harness.task_id,
            expected_control_revision=state["control_revision"],
            action_type=ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING,
        )
    pending = coordinator.inspect(task_id=harness.task_id)
    assert pending["control_revision"] == state["control_revision"] + 1
    assert pending["next_action"] == (ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING.value)
    monkeypatch.setattr(
        coordinator._m5_focused_scope,
        "prepare_authoring",
        original_prepare,
    )
    state = coordinator.advance(
        task_id=harness.task_id,
        expected_control_revision=pending["control_revision"],
        action_type=ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING,
    )
    assert state["control_revision"] == pending["control_revision"] + 1

    state, _ = _model_action(
        coordinator,
        state,
        action=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor=PROPOSER,
        result_builder=delivery_scope_authoring,
        session_digit="a",
        independence="NOT_APPLICABLE",
    )
    state = _advance(
        coordinator,
        state,
        ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW,
    )
    state, _ = _model_action(
        coordinator,
        state,
        action=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        executor=REVIEWER,
        result_builder=delivery_scope_review,
        session_digit="b",
        independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
    )
    state = _advance(
        coordinator,
        state,
        ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
        researcher_decision=delivery_scope_decision(),
    )
    state = _advance(coordinator, state, ControlAction.EXECUTE_NEXT_WORK_NODE)
    state = _advance(
        coordinator,
        state,
        ControlAction.FINALIZE_WORK_NODE_REVIEW,
        review_payload=analysis_review(state),
    )

    original_append = ResearchTaskControlTransaction.append_action_binding
    crash = {"child_type": "execution_coverage_epoch", "when": "before"}

    def _lose_binding(
        transaction: ResearchTaskControlTransaction,
        **kwargs: Any,
    ) -> Any:
        if kwargs.get("child_result_type") == crash["child_type"]:
            if crash["when"] == "before":
                crash["child_type"] = "already-raised"
                raise KeyboardInterrupt("simulated loss after child before binding")
            original_append(transaction, **kwargs)
            crash["child_type"] = "already-raised"
            raise KeyboardInterrupt("simulated loss after binding before response")
        return original_append(transaction, **kwargs)

    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        _lose_binding,
    )
    with pytest.raises(KeyboardInterrupt, match="after child before binding"):
        coordinator.advance(
            task_id=harness.task_id,
            expected_control_revision=state["control_revision"],
            action_type=ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
        )
    pending = coordinator.inspect(task_id=harness.task_id)
    assert pending["control_revision"] == state["control_revision"] + 1
    assert pending["next_action"] == ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH.value
    state = coordinator.advance(
        task_id=harness.task_id,
        expected_control_revision=pending["control_revision"],
        action_type=ControlAction.CAPTURE_EXECUTION_COVERAGE_EPOCH,
    )
    assert state["control_revision"] == pending["control_revision"] + 1
    m5_revision = state["control_revision"]
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="not the current next action",
    ):
        coordinator.advance(
            task_id=harness.task_id,
            expected_control_revision=m5_revision,
            action_type=ControlAction.CAPTURE_REPORT_WRITING_INPUTS,
        )
    with pytest.raises(ResearchTaskCoordinatorActionError, match="stale"):
        coordinator.advance(
            task_id=harness.task_id,
            expected_control_revision=m5_revision - 1,
            action_type=ControlAction.ADJUDICATE_EXECUTION_COVERAGE,
        )
    assert coordinator.inspect(task_id=harness.task_id)["control_revision"] == m5_revision
    state = _advance(
        coordinator,
        state,
        ControlAction.ADJUDICATE_EXECUTION_COVERAGE,
    )
    assert state["delegated_state"]["status"] == "REPORT_REQUIRED"
    assert (
        state["delegated_state"]["coverage_matrix"]["status"] == "READY_FOR_PARTIAL_REPORT_WRITING"
    )
    coverage_matrix_artifact = dict(
        state["delegated_state"]["coverage_matrix"]["coverage_matrix_artifact"]
    )

    state = _advance(
        coordinator,
        state,
        ControlAction.CAPTURE_REPORT_WRITING_INPUTS,
    )
    state, report_prepared = _model_action(
        coordinator,
        state,
        action=ControlAction.SUBMIT_REPORT_PROPOSAL,
        executor=PROPOSER,
        result_builder=report_proposal,
        session_digit="c",
        independence="NOT_APPLICABLE",
    )
    writing_packet = report_prepared["context_packet"]["writing_packet"]
    assert writing_packet["required_coverage_gaps"]
    state, _ = _model_action(
        coordinator,
        state,
        action=ControlAction.FINALIZE_REPORT_REVIEW,
        executor=REVIEWER,
        result_builder=report_review,
        session_digit="d",
        independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
    )
    state = _advance(
        coordinator,
        state,
        ControlAction.DECIDE_REPORT_RESULT,
        researcher_decision=report_decision(),
    )

    control_state = coordinator._control.state(harness.task_id)
    report_binding = coordinator._m5_active_report_bindings(control_state)[
        ControlAction.DECIDE_REPORT_RESULT
    ]
    report_manifest = coordinator._control.verify_child_artifact(
        task_id=harness.task_id,
        artifact=report_binding.child_artifact,
    )
    assert (
        report_manifest["final_report"]["required_coverage_gaps"]
        == (writing_packet["required_coverage_gaps"])
    )
    assert report_manifest["final_report"]["body_status"] == "PARTIAL"

    state = _advance(
        coordinator,
        state,
        ControlAction.PREPARE_RESEARCH_TASK_TERMINAL_DECISION,
    )
    crash.update(
        child_type="research_task_terminal_manifest",
        when="after",
    )
    with pytest.raises(KeyboardInterrupt, match="after binding before response"):
        coordinator.advance(
            task_id=harness.task_id,
            expected_control_revision=state["control_revision"],
            action_type=ControlAction.DECIDE_RESEARCH_TASK_TERMINAL,
            researcher_decision=terminal_decision(),
        )
    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        original_append,
    )
    final = coordinator.inspect(task_id=harness.task_id)
    assert final["status"] == "TERMINAL"
    assert final["next_action"] == "NONE"
    assert final["delegated_state"]["terminal"]["task_status"] == "PARTIAL"

    terminal_artifact = final["delegated_state"]["terminal"]["terminal_manifest_artifact"]
    terminal_manifest = coordinator._control.verify_child_artifact(
        task_id=harness.task_id,
        artifact=terminal_artifact,
    )
    assert coverage_matrix_artifact in terminal_manifest["source_artifacts"]
    assert report_manifest["report_json_artifact"] in terminal_manifest["source_artifacts"]
    assert terminal_manifest["report_artifact"] == report_manifest["report_json_artifact"]
    assert terminal_manifest["permissions"]["research_task_completed"] is False
    assert terminal_manifest["permissions"]["hypothesis_validated"] is False
    assert terminal_manifest["permissions"]["causal_conclusion_authorized"] is False
    assert terminal_manifest["permissions"]["clinical_utility_authorized"] is False
    assert terminal_manifest["permissions"]["clinical_recommendation_authorized"] is False

    for event in coordinator._control.state(harness.task_id).events:
        artifact = event.child_artifact
        if artifact is None:
            continue
        path = tmp_path / artifact["relative_path"]
        assert path.is_file()
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]

    assert not list(tmp_path.rglob("*DatasetPassport*"))
    assert not list(tmp_path.rglob("*dataset_passport*"))
