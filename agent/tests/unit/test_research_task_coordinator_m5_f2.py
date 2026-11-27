from __future__ import annotations

import copy
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pca_research_agent.coordinator import (
    ControlAction,
    ResearchTaskControlStore,
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.coordinator.store import ResearchTaskControlTransaction
from pca_research_agent.decomposition.store import TaskDecompositionBundleStore
from pca_research_agent.planning.focus_store import FocusedPlanCompilationStore
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from tests.fixtures.synthetic_analysis_registry import synthetic_analysis_registries
from tests.unit.test_delivery_scope_approval import _decision, _review
from tests.unit.test_focused_delivery_scope_adapter import _authoring, _persist_focused

NOW = datetime(2026, 8, 31, 12, 0, tzinfo=UTC)
TASK_ID = "m5-f2-task"
REQUEST_TEXT = "系统研究 TP53 与前列腺癌 PFS 的关联并形成完整科研交付。"
PROPOSER = {
    "model_provider_label": "OpenAI",
    "model_name_label": "gpt-5.6",
    "host_client_label": "Codex",
}
REVIEWER = {
    "model_provider_label": "Anthropic",
    "model_name_label": "Claude Opus 4.1",
    "host_client_label": "Claude Code",
}


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            value,
            error_type=AssertionError,
            error_message="Cannot canonicalize M5 F2 test payload",
        )
    ).hexdigest()


def _bind_bootstrap(
    control: ResearchTaskControlStore,
    *,
    action: ControlAction,
    child_result_type: str,
    child_result_id: str,
    child_artifact: dict[str, Any],
    digit: str,
) -> None:
    options: dict[str, str] = {}
    if action is ControlAction.COMPILE_FOCUSED_PLAN:
        options["decision_recorded_at_utc"] = NOW.isoformat()
    else:
        options["provider_config_identity_sha256"] = digit * 64
    with control.transaction(TASK_ID) as transaction:
        intent = transaction.append_action_intent(
            action_type=action,
            payload_sha256=digit * 64,
            **options,
        )
        transaction.append_action_binding(
            source_action_intent_event_id=intent.event_id,
            child_result_type=child_result_type,
            child_result_id=child_result_id,
            child_artifact=child_artifact,
        )


def _coordinator(root: Path) -> tuple[ResearchTaskCoordinator, Any]:
    focused = _persist_focused(root, TASK_ID)
    capability_registry, workflow_registry = synthetic_analysis_registries(root)
    decomposition = TaskDecompositionBundleStore(root).load(
        task_id=TASK_ID,
        decomposition_bundle_id=(focused.result.manifest.source_decomposition_bundle_id),
    )
    review_artifact = focused.review_receipt_artifact
    control = ResearchTaskControlStore(root, now=lambda: NOW)
    control.start_session(
        task_id=TASK_ID,
        raw_request=str(decomposition.intent["raw_text"]),
        coordinator_contract_version="m5-0.1.0",
    )
    _bind_bootstrap(
        control,
        action=ControlAction.DECOMPOSE,
        child_result_type="task_decomposition_bundle",
        child_result_id=decomposition.decomposition_bundle_id,
        child_artifact=decomposition.artifact_index_artifact,
        digit="2",
    )
    _bind_bootstrap(
        control,
        action=ControlAction.FOCUS_SELECT,
        child_result_type="focused_plan_review_bundle",
        child_result_id=(focused.result.review_receipt.focused_plan_review_receipt_id),
        child_artifact=review_artifact,
        digit="3",
    )
    _bind_bootstrap(
        control,
        action=ControlAction.COMPILE_FOCUSED_PLAN,
        child_result_type="focused_plan_compilation_bundle",
        child_result_id=focused.focused_plan_compilation_id,
        child_artifact=focused.artifact_index_artifact,
        digit="4",
    )
    focused_store = FocusedPlanCompilationStore(
        root,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
    )
    coordinator = ResearchTaskCoordinator(
        root,
        control_store=control,
        capability_registry=capability_registry,
        workflow_registry=workflow_registry,
        decomposition_store=SimpleNamespace(load=lambda **_: decomposition),
        focused_entry_store=SimpleNamespace(
            load_review=lambda **_: SimpleNamespace(
                artifact_index_artifact=review_artifact,
                focused_plan_candidate_id=(focused.result.candidate.focused_plan_candidate_id),
                focused_plan_review_receipt_id=(
                    focused.result.review_receipt.focused_plan_review_receipt_id
                ),
            )
        ),
        focused_compilation_store=focused_store,
        now=lambda: NOW,
    )
    return coordinator, focused


def _stage_receipt(
    prepared: dict[str, Any],
    *,
    result: dict[str, Any],
    executor: dict[str, str],
    session_digit: str,
    independence: str,
) -> list[dict[str, Any]]:
    request = prepared["model_action_request"]
    return [
        {
            "stage_name": request["expected_stage_names"][0],
            "host_tool_name": "m5_task_completion_host",
            "host_bridge_contract_version": "m5-0.1.0",
            "source_payload_sha256": request["context_payload_sha256"],
            "predecessor_result_sha256": None,
            "structured_result_sha256": _sha256(result),
            **executor,
            "host_session_label_sha256": session_digit * 64,
            "identity_assurance": "SELF_ASSERTED_HOST",
            "independence_assurance": independence,
            "runtime_verifiable_model_identity": False,
            "usage_disposition": "UNAVAILABLE",
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
        }
    ]


@pytest.mark.parametrize(
    ("action", "expected_error"),
    [
        (ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING, "bound focused-plan"),
        (ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW, "lacks its contract binding"),
        (ControlAction.DECIDE_DELIVERY_SCOPE_RESULT, "exact contract and review chain"),
    ],
)
def test_scope_runtime_prerequisites_follow_the_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, action: ControlAction, expected_error: str,
) -> None:
    coordinator = ResearchTaskCoordinator(tmp_path)
    # Probe the action's source checks, not a fabricated persisted control chain.
    monkeypatch.setattr(coordinator, "_m5_active_bindings", lambda state: {})
    monkeypatch.setattr(coordinator, "_m5_active_replan_context", lambda state: None)
    monkeypatch.setattr(coordinator, "_bindings_by_action", lambda state: {})
    with pytest.raises(ResearchTaskCoordinatorActionError, match=expected_error):
        coordinator._advance_m5_f2(
            transaction=None, state=None, snapshot={}, action=action,
            researcher_decision=None, expected_action_key_sha256=None,
        )


def _prepare_authoring(coordinator: ResearchTaskCoordinator) -> dict[str, Any]:
    initial = coordinator.inspect(task_id=TASK_ID)
    assert initial["next_action"] == (ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING.value)
    return coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=initial["control_revision"],
        action_type=ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING,
    )


def _proposal_result(prepared: dict[str, Any]) -> dict[str, Any]:
    seed = [dict(item["locked_scope"]) for item in prepared["context_packet"]["source_questions"]]
    result = _authoring(seed)
    result["proposed_by"] = model_executor_identity(**PROPOSER)
    return result


def _adopt_proposal(
    coordinator: ResearchTaskCoordinator,
    prepared: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    return coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        action_key_sha256=prepared["action_key_sha256"],
        child_result_id="",
        structured_result=result,
        stage_receipts=_stage_receipt(
            prepared,
            result=result,
            executor=PROPOSER,
            session_digit="a",
            independence="NOT_APPLICABLE",
        ),
    )


def test_m5_f2_runs_exact_five_step_chain_with_three_distinct_roles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator, _ = _coordinator(tmp_path)
    after_authoring = _prepare_authoring(coordinator)
    assert after_authoring["next_action"] == (
        ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL.value
    )

    proposal_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_authoring["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    proposal_result = _proposal_result(proposal_prepare)
    malformed = copy.deepcopy(proposal_result)
    malformed["proposed_by"] = "wrong-executor"
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="proposed_by differs from its executor",
    ):
        _adopt_proposal(coordinator, proposal_prepare, malformed)
    still_pending = coordinator.inspect(task_id=TASK_ID)
    assert still_pending["control_revision"] == proposal_prepare["control_revision"]
    assert still_pending["status"] == "MODEL_ACTION_RESULT_REQUIRED"

    original_append = ResearchTaskControlTransaction.append_action_binding
    simulated_crash = {"raised": False}

    def _crash_after_contract_persist(
        transaction: ResearchTaskControlTransaction,
        **kwargs: Any,
    ) -> Any:
        if (
            kwargs.get("child_result_type") == "delivery_scope_contract"
            and not simulated_crash["raised"]
        ):
            simulated_crash["raised"] = True
            raise RuntimeError("simulated response loss before control binding")
        return original_append(transaction, **kwargs)

    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        _crash_after_contract_persist,
    )
    with pytest.raises(RuntimeError, match="simulated response loss"):
        _adopt_proposal(coordinator, proposal_prepare, proposal_result)
    assert coordinator.inspect(task_id=TASK_ID)["status"] == ("MODEL_ACTION_RESULT_REQUIRED")
    monkeypatch.setattr(
        ResearchTaskControlTransaction,
        "append_action_binding",
        original_append,
    )
    after_proposal = _adopt_proposal(
        coordinator,
        proposal_prepare,
        proposal_result,
    )
    proposal_replay = _adopt_proposal(
        coordinator,
        proposal_prepare,
        proposal_result,
    )
    assert proposal_replay["control_revision"] == after_proposal["control_revision"]
    assert after_proposal["next_action"] == (ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW.value)

    after_review_packet = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_proposal["control_revision"],
        action_type=ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW,
    )
    review_prepare = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_review_packet["control_revision"],
        action_type=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        executor_assertion=REVIEWER,
    )
    reviewer_id = model_executor_identity(**REVIEWER)
    review_result = _review("REVISE", reviewer_id=reviewer_id)
    after_review = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=review_prepare["control_revision"],
        action_type=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        action_key_sha256=review_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=review_result,
        stage_receipts=_stage_receipt(
            review_prepare,
            result=review_result,
            executor=REVIEWER,
            session_digit="b",
            independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
        ),
    )
    assert after_review["next_action"] == (ControlAction.DECIDE_DELIVERY_SCOPE_RESULT.value)
    review_replay = coordinator.adopt_research_task_model_action_result(
        task_id=TASK_ID,
        expected_control_revision=review_prepare["control_revision"],
        action_type=ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        action_key_sha256=review_prepare["action_key_sha256"],
        child_result_id="",
        structured_result=review_result,
        stage_receipts=_stage_receipt(
            review_prepare,
            result=review_result,
            executor=REVIEWER,
            session_digit="b",
            independence="DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
        ),
    )
    assert review_replay["control_revision"] == after_review["control_revision"]

    researcher_id = "researcher-yue-md-phd"
    terminal = coordinator.advance(
        task_id=TASK_ID,
        expected_control_revision=after_review["control_revision"],
        action_type=ControlAction.DECIDE_DELIVERY_SCOPE_RESULT,
        researcher_decision=_decision("REJECT", researcher_id=researcher_id),
    )
    assert model_executor_identity(**PROPOSER) != reviewer_id
    assert researcher_id not in {
        model_executor_identity(**PROPOSER),
        reviewer_id,
    }
    assert terminal["control_revision"] == after_review["control_revision"] + 2
    assert terminal["next_action"] != (ControlAction.PREPARE_FOCUSED_DELIVERY_SCOPE_AUTHORING.value)


def test_pending_m5_model_request_requires_explicit_cancellation_before_reprepare(
    tmp_path: Path,
) -> None:
    coordinator, _ = _coordinator(tmp_path)
    after_authoring = _prepare_authoring(coordinator)
    prepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_authoring["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    duplicate = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_authoring["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    assert duplicate["model_action_request"] == prepared["model_action_request"]

    changed_executor = copy.deepcopy(PROPOSER)
    changed_executor["model_name_label"] = "gpt-5.6-terra"
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="different M5 model request",
    ):
        coordinator.prepare_research_task_model_action(
            task_id=TASK_ID,
            expected_control_revision=prepared["control_revision"],
            action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
            executor_assertion=changed_executor,
        )

    cancelled = coordinator.cancel_pending_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        action_key_sha256=prepared["action_key_sha256"],
        cancellation={
            "researcher_id": "researcher-yue-md-phd",
            "cancellation_reason": "Replace the abandoned Host request explicitly.",
            "confirmation": {
                "confirmed_abandon_pending_request": True,
                "confirmed_no_model_result_was_adopted": True,
            },
        },
    )
    assert cancelled["next_action"] == (ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL.value)
    assert cancelled["control_revision"] == prepared["control_revision"] + 1
    assert cancelled["permissions"]["control_submit_focused_delivery_scope_proposal"] is True
    cancellation_replay = coordinator.cancel_pending_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=prepared["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        action_key_sha256=prepared["action_key_sha256"],
        cancellation={
            "researcher_id": "researcher-yue-md-phd",
            "cancellation_reason": "Replace the abandoned Host request explicitly.",
            "confirmation": {
                "confirmed_abandon_pending_request": True,
                "confirmed_no_model_result_was_adopted": True,
            },
        },
    )
    assert cancellation_replay["control_revision"] == cancelled["control_revision"]

    reprepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=cancelled["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor_assertion=changed_executor,
    )
    assert reprepared["action_key_sha256"] != prepared["action_key_sha256"]


def test_concurrent_m5_adoption_accepts_only_first_valid_result(
    tmp_path: Path,
) -> None:
    coordinator, _ = _coordinator(tmp_path)
    after_authoring = _prepare_authoring(coordinator)
    prepared = coordinator.prepare_research_task_model_action(
        task_id=TASK_ID,
        expected_control_revision=after_authoring["control_revision"],
        action_type=ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        executor_assertion=PROPOSER,
    )
    first = _proposal_result(prepared)
    second = copy.deepcopy(first)
    second["proposal_reason"] = (
        "A distinct but valid concurrent proposal must lose if it arrives second."
    )

    def _attempt(result: dict[str, Any]) -> tuple[str, Any]:
        try:
            return "accepted", _adopt_proposal(coordinator, prepared, result)
        except ResearchTaskCoordinatorActionError as error:
            return "rejected", str(error)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_attempt, (first, second)))

    assert [status for status, _ in outcomes].count("accepted") == 1
    assert [status for status, _ in outcomes].count("rejected") == 1
    current = coordinator.inspect(task_id=TASK_ID)
    assert current["next_action"] == ControlAction.PREPARE_DELIVERY_SCOPE_REVIEW.value
    contract_directories = list(
        (tmp_path / TASK_ID / "delivery_scope" / "contracts").glob("delivery_scope_contract_*")
    )
    assert len(contract_directories) == 1
