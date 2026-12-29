from __future__ import annotations

import json
from pathlib import Path

import pytest

from pca_research_agent.coordinator import ControlAction
from pca_research_agent.coordinator.service import ResearchTaskCoordinatorActionError
from pca_research_agent.evidence.managed_explicit_claim_access import (
    EXPLICIT_CLAIM_ACCESS_CANCELLATION_CONFIRMATION,
    EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS,
)
from pca_research_agent.evidence.managed_explicit_claim_failure import (
    EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS,
)
from pca_research_agent.evidence.managed_explicit_claim_policy import (
    CoordinatorManagedClaimLineagePolicyError,
)
from pca_research_agent.evidence.managed_explicit_claim_results import (
    EXPLICIT_CLAIM_RESULT_CONFIRMATIONS,
)
from pca_research_agent.host_bridge import CodexHostBridge
from tests.unit.test_managed_explicit_claim import _accepted_source


def _access_decision(action: str) -> dict[str, object]:
    positive = action == "APPROVE"
    model_plan: dict[str, list[dict[str, str]]] = {
        "ExplicitClaimProposal": [],
        "ExplicitClaimFormulationReview": [],
    }
    if positive:
        executor = {
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        }
        model_plan = {
            "ExplicitClaimProposal": [executor],
            "ExplicitClaimFormulationReview": [executor],
        }
    return {
        "action": action,
        "researcher_id": "researcher-local-1",
        "decision_reason": f"{action} only this exact claim-formulation packet.",
        "confirmations": {key: positive for key in EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS},
        "model_plan": model_plan,
    }


def _host_assertion(stage: str, session: str) -> dict[str, object]:
    return {
        "stage_name": stage,
        "host_tool_name": "codex_host",
        "host_bridge_contract_version": "0.4.0",
        "model_provider_label": "OpenAI",
        "model_name_label": "GPT-5.6",
        "host_client_label": "Codex",
        "host_session_label_sha256": session,
        "usage_disposition": "UNAVAILABLE",
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }


def _proposal(prepared: dict[str, object]) -> dict[str, object]:
    context = prepared["context_packet"]
    assert isinstance(context, dict)
    task_context = context["task_context"]
    external = context["external_data"]
    assert isinstance(task_context, dict) and isinstance(external, dict)
    records = external["records"]
    assert isinstance(records, list) and records
    pmid = str(records[0]["pmid"])
    claim_specs = (
        (
            "candidate_01",
            "Androgen receptor signaling is associated with prostate cancer tumor behavior.",
            "Abstract-level association in prostate cancer.",
        ),
        (
            "candidate_02",
            "Reduced androgen receptor signaling marks a distinct prostate cancer phenotype.",
            "Abstract-level phenotype formulation in prostate cancer.",
        ),
        (
            "candidate_03",
            "Androgen receptor signaling status distinguishes prostate cancer tumor states.",
            "Abstract-level tumor-state formulation in prostate cancer.",
        ),
    )
    return {
        "schema_version": "1.0.0",
        "workflow_id": task_context["workflow_id"],
        "model_provenance": {
            "provider": "OpenAI",
            "model": "GPT-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "xhigh",
        },
        "claims": [
            {
                "candidate_id": candidate_id,
                "target_claim": target_claim,
                "scope_statement": scope_statement,
                "rationale": "The formulation is declarative and testable.",
                "source_pmids": [pmid],
                "truth_status": "UNASSESSED",
            }
            for candidate_id, target_claim, scope_statement in claim_specs
        ],
    }


def _review(prepared: dict[str, object]) -> dict[str, object]:
    context = prepared["context_packet"]
    assert isinstance(context, dict)
    task_context = context["task_context"]
    generated = context["model_generated_input"]
    assert isinstance(task_context, dict) and isinstance(generated, dict)
    proposal = generated["proposal"]
    assert isinstance(proposal, dict)
    claims = proposal["claims"]
    assert isinstance(claims, list) and claims
    assert all(isinstance(candidate, dict) for candidate in claims)
    candidates = [dict(candidate) for candidate in claims]
    return {
        "schema_version": "1.0.0",
        "workflow_id": task_context["workflow_id"],
        "independent_review": True,
        "model_provenance": {
            "provider": "OpenAI",
            "model": "GPT-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "xhigh",
        },
        "claims": [
            {
                "candidate_id": candidate["candidate_id"],
                "action": "BLOCK" if index == 2 else "AGREE",
                "final_target_claim": None if index == 2 else candidate["target_claim"],
                "scope_statement": None if index == 2 else candidate["scope_statement"],
                "source_pmids": [] if index == 2 else candidate["source_pmids"],
                "direction_screening_fit": index != 2,
                "rationale": (
                    "The third formulation is not sufficiently scoped."
                    if index == 2
                    else "The formulation is declarative and scoped."
                ),
                "truth_status": "UNASSESSED",
            }
            for index, candidate in enumerate(candidates)
        ],
    }


def _all_block_review(prepared: dict[str, object]) -> dict[str, object]:
    payload = _review(prepared)
    claims = payload["claims"]
    assert isinstance(claims, list)
    for claim in claims:
        assert isinstance(claim, dict)
        claim.update(
            {
                "action": "BLOCK",
                "final_target_claim": None,
                "scope_statement": None,
                "source_pmids": [],
                "direction_screening_fit": False,
                "rationale": "This formulation is not sufficiently scoped.",
            }
        )
    return payload


def test_prepare_entry_is_local_and_access_approval_only_releases_proposal(
    tmp_path: Path,
) -> None:
    task_id = "m4j-coordinator-approve"
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)

    accepted = coordinator.inspect(task_id=task_id)
    assert accepted["status"] == "RELEVANCE_RESULT_ACCEPTED"
    assert accepted["next_action"] == ControlAction.PREPARE_EXPLICIT_CLAIM_ENTRY.value
    assert accepted["permissions"]["control_prepare_explicit_claim_entry"] is True
    assert accepted["delegated_state"]["can_enter_claim_direction"] is False

    prepared = coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    assert prepared["status"] == "EXPLICIT_CLAIM_MODEL_ACCESS_DECISION_REQUIRED"
    assert prepared["next_action"] == "DECIDE_EXPLICIT_CLAIM_MODEL_ACCESS"
    assert prepared["action_owner"] == "RESEARCHER"
    assert sum(prepared["permissions"].values()) == 1
    assert prepared["permissions"]["control_decide_explicit_claim_model_access"]
    assert prepared["delegated_state"]["model_access_authorized"] is False
    assert prepared["delegated_state"]["claims_formulated"] is False
    assert prepared["delegated_state"]["can_execute_claim_direction"] is False
    assert prepared["delegated_state"]["can_enter_claim_ledger"] is False

    inner_workflow_id = prepared["delegated_state"]["entry"]["inner_explicit_claim_workflow_id"]
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    for method, payload in (
        ("submit_pubmed_explicit_claim_proposal", {}),
        ("finalize_pubmed_explicit_claim_review", {}),
    ):
        with pytest.raises(
            CoordinatorManagedClaimLineagePolicyError,
            match="cannot use public direct tools",
        ):
            getattr(bridge, method)(task_id, inner_workflow_id, payload)

    replay = coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    assert replay == prepared

    approved = coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    assert approved["status"] == "READY_FOR_EXPLICIT_CLAIM_PROPOSAL"
    assert approved["next_action"] == "EXECUTE_EXPLICIT_CLAIM_PROPOSAL"
    assert approved["action_owner"] == "MODEL"
    assert approved["automatic_action_allowed"] is False
    assert approved["permissions"]["control_execute_explicit_claim_proposal"]
    assert approved["permissions"]["control_cancel_explicit_claim_model_access"]
    delegated = approved["delegated_state"]
    assert delegated["model_access_authorized"] is True
    assert delegated["proposal_release_leg_consumed"] is False
    assert delegated["review_release_leg_consumed"] is False
    assert delegated["can_prepare_claim_direction_entry"] is False
    assert delegated["can_execute_claim_direction"] is False
    assert delegated["can_enter_claim_ledger"] is False

    proposal_prepared = coordinator.prepare_research_task_explicit_claim_proposal_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    assert proposal_prepared["status"] == ("EXPLICIT_CLAIM_PROPOSAL_MODEL_RESULT_REQUIRED")
    assert proposal_prepared["proposal_release_leg_consumed"] is True
    assert proposal_prepared["review_release_leg_consumed"] is False
    assert proposal_prepared["no_network"] is True

    proposed = coordinator.record_research_task_explicit_claim_proposal_result(
        task_id=task_id,
        proposal_output=_proposal(proposal_prepared),
        host_assertion=_host_assertion("ExplicitClaimProposal", "9" * 64),
    )
    assert proposed["status"] == "READY_FOR_EXPLICIT_CLAIM_FORMULATION_REVIEW"
    assert proposed["next_action"] == ("EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW")
    assert proposed["permissions"]["control_execute_explicit_claim_formulation_review"]
    assert proposed["delegated_state"]["proposal_release_leg_consumed"] is True
    assert proposed["delegated_state"]["review_release_leg_consumed"] is False
    assert proposed["delegated_state"]["can_execute_claim_direction"] is False
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="Proposal leg cannot be cancelled",
    ):
        coordinator.cancel_research_task_explicit_claim_model_access(
            task_id=task_id,
            cancellation={
                "researcher_id": "researcher-local-1",
                "cancellation_reason": "Too late after Proposal consumption.",
                "confirmation": {EXPLICIT_CLAIM_ACCESS_CANCELLATION_CONFIRMATION: True},
            },
        )

    review_prepared = coordinator.prepare_research_task_explicit_claim_formulation_review_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    assert review_prepared["status"] == ("EXPLICIT_CLAIM_FORMULATION_REVIEW_MODEL_RESULT_REQUIRED")
    assert review_prepared["review_release_leg_consumed"] is True
    assert review_prepared["no_network"] is True

    reviewed = coordinator.record_research_task_explicit_claim_formulation_review_result(
        task_id=task_id,
        review_output=_review(review_prepared),
        host_assertion=_host_assertion("ExplicitClaimFormulationReview", "a" * 64),
    )
    assert reviewed["status"] == "EXPLICIT_CLAIM_RESULT_DECISION_REQUIRED"
    assert reviewed["next_action"] == "DECIDE_EXPLICIT_CLAIM_RESULT"
    assert reviewed["permissions"]["control_decide_explicit_claim_result"]
    result = reviewed["delegated_state"]["explicit_claim_result_bundle"]
    assert result["claims_formulated"] is True
    assert result["truth_assessed"] is False
    assert result["counts"] == {
        "candidate": 3,
        "approved": 2,
        "blocked": 1,
        "rewritten": 0,
    }
    review_receipt = next(
        json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / task_id / "model_actions" / "receipts").glob("*.json")
        if json.loads(path.read_text(encoding="utf-8"))["child_result_type"]
        == "managed_explicit_claim_result_bundle"
    )
    assert review_receipt["stage_receipts"][0]["independence_assurance"] == result[
        "actual_independence_assurance"
    ]
    claim_id = result["approved_claim_index"][0]["claim_id"]

    accepted_result = coordinator.decide_research_task_explicit_claim_result(
        task_id=task_id,
        researcher_decision={
            "action": "ACCEPT",
            "accepted_for_direction_preparation": [claim_id],
            "researcher_id": "researcher-local-1",
            "decision_reason": "Accept only this exact formulation for later direction entry.",
            "confirmations": {key: True for key in EXPLICIT_CLAIM_RESULT_CONFIRMATIONS},
        },
    )
    assert accepted_result["status"] == "EXPLICIT_CLAIM_RESULT_ACCEPTED"
    assert accepted_result["next_action"] == "PREPARE_CLAIM_DIRECTION_ENTRY"
    assert accepted_result["permissions"]["control_prepare_claim_direction_entry"]
    assert sum(accepted_result["permissions"].values()) == 1
    final = accepted_result["delegated_state"]
    assert final["accepted_for_direction_preparation"] == [claim_id]
    assert final["can_prepare_claim_direction_entry"] is True
    assert final["can_execute_claim_direction"] is False
    assert final["can_enter_claim_ledger"] is False

    with pytest.raises(
        CoordinatorManagedClaimLineagePolicyError,
        match="cannot use public direct tools",
    ):
        bridge.prepare_pubmed_claim_direction_screening(
            task_id,
            result["inner_explicit_claim_workflow_id"],
            result["inner_claim_binding_id"],
            claim_id,
        )


def test_rejected_access_is_terminal_and_does_not_create_release(
    tmp_path: Path,
) -> None:
    task_id = "m4j-coordinator-reject"
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)
    coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)

    rejected = coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("REJECT"),
    )

    assert rejected["status"] == "EXPLICIT_CLAIM_MODEL_ACCESS_REJECTED"
    assert rejected["next_action"] == "NONE"
    assert rejected["action_owner"] == "NONE"
    assert all(not value for value in rejected["permissions"].values())
    assert rejected["delegated_state"]["model_access_authorized"] is False
    assert rejected["delegated_state"]["claims_formulated"] is False
    assert not (tmp_path / task_id / "explicit_claim" / "execution_releases").exists()


def test_approved_access_can_cancel_only_before_proposal_leg_is_consumed(
    tmp_path: Path,
) -> None:
    task_id = "m4j-coordinator-cancel"
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)
    coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )

    cancelled = coordinator.cancel_research_task_explicit_claim_model_access(
        task_id=task_id,
        cancellation={
            "researcher_id": "researcher-local-1",
            "cancellation_reason": "Cancel before disclosing this packet.",
            "confirmation": {EXPLICIT_CLAIM_ACCESS_CANCELLATION_CONFIRMATION: True},
        },
    )

    assert cancelled["status"] == "EXPLICIT_CLAIM_MODEL_ACCESS_CANCELLED"
    assert cancelled["next_action"] == "NONE"
    assert all(not value for value in cancelled["permissions"].values())
    assert cancelled["delegated_state"]["release_cancelled"] is True
    assert cancelled["delegated_state"]["claims_formulated"] is False


def test_pending_proposal_can_fail_closed_without_fake_receipt(
    tmp_path: Path,
) -> None:
    task_id = "m4j-coordinator-hard-block"
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)
    coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    prepared = coordinator.prepare_research_task_explicit_claim_proposal_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    pending = coordinator.inspect(task_id=task_id)
    assert pending["permissions"]["control_record_explicit_claim_attempt_failure"]

    blocked = coordinator.record_research_task_explicit_claim_attempt_failure(
        task_id=task_id,
        expected_control_revision=int(prepared["control_revision"]),
        expected_action_key_sha256=str(prepared["action_key_sha256"]),
        failure_report={
            "failure_class": "OUTPUT_VALIDATION_FAILED",
            "failure_reason": "The Host output cannot be safely adopted.",
            "confirmation": {key: True for key in EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS},
        },
    )

    assert blocked["status"] == "EXPLICIT_CLAIM_ATTEMPT_HARD_BLOCKED"
    assert blocked["next_action"] == "NONE"
    assert all(not value for value in blocked["permissions"].values())
    state = coordinator._control.state(task_id)
    binding = state.events[-1]
    assert binding.child_result_type == "explicit_claim_attempt_failure_terminal"
    assert binding.model_action_receipt_artifact is None


def test_all_block_result_cannot_be_accepted(tmp_path: Path) -> None:
    task_id = "m4j-coordinator-all-block"
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)
    coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    proposal_prepared = coordinator.prepare_research_task_explicit_claim_proposal_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    coordinator.record_research_task_explicit_claim_proposal_result(
        task_id=task_id,
        proposal_output=_proposal(proposal_prepared),
        host_assertion=_host_assertion("ExplicitClaimProposal", "7" * 64),
    )
    review_prepared = coordinator.prepare_research_task_explicit_claim_formulation_review_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    reviewed = coordinator.record_research_task_explicit_claim_formulation_review_result(
        task_id=task_id,
        review_output=_all_block_review(review_prepared),
        host_assertion=_host_assertion("ExplicitClaimFormulationReview", "8" * 64),
    )
    result = reviewed["delegated_state"]["explicit_claim_result_bundle"]
    assert result["inner_status"] == "BLOCKED"
    assert result["counts"]["approved"] == 0
    assert result["counts"]["blocked"] == result["counts"]["candidate"]

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="ordered nonempty subset",
    ):
        coordinator.decide_research_task_explicit_claim_result(
            task_id=task_id,
            researcher_decision={
                "action": "ACCEPT",
                "accepted_for_direction_preparation": ["claim_0000000000000000"],
                "researcher_id": "researcher-local-1",
                "decision_reason": "This must fail because every formulation was blocked.",
                "confirmations": {key: True for key in EXPLICIT_CLAIM_RESULT_CONFIRMATIONS},
            },
        )

    rejected = coordinator.decide_research_task_explicit_claim_result(
        task_id=task_id,
        researcher_decision={
            "action": "REJECT",
            "accepted_for_direction_preparation": [],
            "researcher_id": "researcher-local-1",
            "decision_reason": "Reject the all-block formulation result.",
            "confirmations": {key: True for key in EXPLICIT_CLAIM_RESULT_CONFIRMATIONS},
        },
    )
    assert rejected["status"] == "EXPLICIT_CLAIM_RESULT_REJECTED"
    assert all(not value for value in rejected["permissions"].values())


def test_same_session_review_rejects_then_review_attempt_hard_blocks(
    tmp_path: Path,
) -> None:
    task_id = "m4j-coordinator-review-session-block"
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)
    coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    proposal_prepared = coordinator.prepare_research_task_explicit_claim_proposal_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    coordinator.record_research_task_explicit_claim_proposal_result(
        task_id=task_id,
        proposal_output=_proposal(proposal_prepared),
        host_assertion=_host_assertion("ExplicitClaimProposal", "6" * 64),
    )
    review_prepared = coordinator.prepare_research_task_explicit_claim_formulation_review_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="reused the Proposal Host session",
    ):
        coordinator.record_research_task_explicit_claim_formulation_review_result(
            task_id=task_id,
            review_output=_review(review_prepared),
            host_assertion=_host_assertion(
                "ExplicitClaimFormulationReview",
                "6" * 64,
            ),
        )

    review_context = review_prepared["context_packet"]
    assert isinstance(review_context, dict)
    review_task_context = review_context["task_context"]
    assert isinstance(review_task_context, dict)
    assert not (
        tmp_path
        / task_id
        / "workflows"
        / str(review_task_context["workflow_id"])
        / "explicit_claim_review.json"
    ).exists()

    blocked = coordinator.record_research_task_explicit_claim_attempt_failure(
        task_id=task_id,
        expected_control_revision=int(review_prepared["control_revision"]),
        expected_action_key_sha256=str(review_prepared["action_key_sha256"]),
        failure_report={
            "failure_class": "OUTPUT_VALIDATION_FAILED",
            "failure_reason": "Review reused the Proposal Host session.",
            "confirmation": {key: True for key in EXPLICIT_CLAIM_FAILURE_CONFIRMATIONS},
        },
    )
    assert blocked["status"] == "EXPLICIT_CLAIM_ATTEMPT_HARD_BLOCKED"
    binding = coordinator._control.state(task_id).events[-1]
    assert binding.child_result_type == "explicit_claim_attempt_failure_terminal"
    assert binding.model_action_receipt_artifact is None


def test_proposal_executor_outside_allowlist_is_rejected_before_intent(
    tmp_path: Path,
) -> None:
    task_id = "m4j-coordinator-off-allowlist"
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)
    coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    before = coordinator._control.state(task_id)

    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="EXPLICIT_CLAIM_STAGE_EXECUTOR_NOT_APPROVED",
    ):
        coordinator.prepare_research_task_explicit_claim_proposal_action(
            task_id=task_id,
            executor_assertion={
                "model_provider_label": "Anthropic",
                "model_name_label": "Claude Opus 5",
                "host_client_label": "Claude Code",
            },
        )

    after = coordinator._control.state(task_id)
    assert after == before
    assert after.pending_action_intent is None


def test_m4j_task_facing_tools_are_exposed() -> None:
    from pca_research_agent import mcp_server

    expected = {
        "prepare_research_task_explicit_claim_entry",
        "decide_research_task_explicit_claim_model_access",
        "cancel_research_task_explicit_claim_model_access",
        "prepare_research_task_explicit_claim_proposal_action",
        "record_research_task_explicit_claim_proposal_result",
        "prepare_research_task_explicit_claim_formulation_review_action",
        "record_research_task_explicit_claim_formulation_review_result",
        "decide_research_task_explicit_claim_result",
        "record_research_task_explicit_claim_attempt_failure",
    }

    assert expected.issubset(mcp_server.mcp._tool_manager._tools)
