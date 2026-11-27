from __future__ import annotations

import json
from pathlib import Path

from pca_research_agent.coordinator import ControlAction
from pca_research_agent.evidence.managed_explicit_claim_results import (
    EXPLICIT_CLAIM_RESULT_CONFIRMATIONS,
)
from tests.unit.test_managed_explicit_claim import _accepted_source
from tests.unit.test_research_task_coordinator_m4j import (
    _access_decision,
    _host_assertion,
    _proposal,
    _review,
)


def _accepted_m4j_source(
    tmp_path: Path,
    task_id: str,
    *,
    accept_all_claims: bool = False,
):
    coordinator, _, _, _, _ = _accepted_source(tmp_path, task_id)
    coordinator.prepare_research_task_explicit_claim_entry(task_id=task_id)
    coordinator.decide_research_task_explicit_claim_model_access(
        task_id=task_id,
        researcher_decision=_access_decision("APPROVE"),
    )
    proposal_request = coordinator.prepare_research_task_explicit_claim_proposal_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    coordinator.record_research_task_explicit_claim_proposal_result(
        task_id=task_id,
        proposal_output=_proposal(proposal_request),
        host_assertion=_host_assertion("ExplicitClaimProposal", "1" * 64),
    )
    review_request = coordinator.prepare_research_task_explicit_claim_formulation_review_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "OpenAI",
            "model_name_label": "GPT-5.6",
            "host_client_label": "Codex",
        },
    )
    review_output = _review(review_request)
    if accept_all_claims:
        context = review_request["context_packet"]
        assert isinstance(context, dict)
        generated = context["model_generated_input"]
        assert isinstance(generated, dict)
        proposal = generated["proposal"]
        assert isinstance(proposal, dict)
        proposal_claims = proposal["claims"]
        review_claims = review_output["claims"]
        assert isinstance(proposal_claims, list) and isinstance(review_claims, list)
        third = proposal_claims[2]
        review_claims[2].update(
            {
                "action": "AGREE",
                "final_target_claim": third["target_claim"],
                "scope_statement": third["scope_statement"],
                "source_pmids": third["source_pmids"],
                "direction_screening_fit": True,
                "rationale": "The third formulation is declarative and scoped.",
            }
        )
    reviewed = coordinator.record_research_task_explicit_claim_formulation_review_result(
        task_id=task_id,
        review_output=review_output,
        host_assertion=_host_assertion(
            "ExplicitClaimFormulationReview",
            "2" * 64,
        ),
    )
    result = reviewed["delegated_state"]["explicit_claim_result_bundle"]
    claim_ids = [item["claim_id"] for item in result["approved_claim_index"]]
    accepted = coordinator.decide_research_task_explicit_claim_result(
        task_id=task_id,
        researcher_decision={
            "action": "ACCEPT",
            "accepted_for_direction_preparation": claim_ids,
            "researcher_id": "researcher-local-1",
            "decision_reason": "Accept this exact ordered subset for M4k entry.",
            "confirmations": {key: True for key in EXPLICIT_CLAIM_RESULT_CONFIRMATIONS},
        },
    )
    return coordinator, accepted, result, claim_ids


def test_m4k_entry_is_local_exact_and_replayable(tmp_path: Path) -> None:
    task_id = "m4k-coordinator-entry"
    coordinator, accepted, _, claim_ids = _accepted_m4j_source(tmp_path, task_id)

    assert accepted["status"] == "EXPLICIT_CLAIM_RESULT_ACCEPTED"
    assert accepted["next_action"] == ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY.value
    assert accepted["permissions"]["control_prepare_claim_direction_entry"]

    prepared = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)

    assert prepared["status"] == "CLAIM_DIRECTION_MODEL_ACCESS_DECISION_REQUIRED"
    assert prepared["next_action"] == "DECIDE_CLAIM_DIRECTION_MODEL_ACCESS"
    assert prepared["action_owner"] == "RESEARCHER"
    assert sum(prepared["permissions"].values()) == 1
    assert prepared["permissions"]["control_decide_claim_direction_model_access"]
    entry = prepared["delegated_state"]["claim_direction_entry"]
    assert entry["accepted_claim_ids"] == claim_ids
    assert entry["claim_count"] == len(claim_ids)
    assert entry["record_count"] > 0
    assert entry["pair_count"] == entry["claim_count"] * entry["record_count"]
    assert entry["batch_conditioning_not_equivalent_to_per_claim"] is True
    assert entry["pair_ordinal_base"] == 1
    assert entry["pair_ordinal_order"] == "CLAIM_MAJOR_RECORD_MINOR_ROW_MAJOR"
    assert entry["model_access_authorized"] is False
    assert entry["claim_direction_executed"] is False
    assert entry["can_prepare_evidence_appraisal_entry"] is False
    assert entry["can_enter_claim_ledger"] is False
    assert entry["truth_assessed"] is False

    for workflow_id in entry["inner_direction_workflow_ids"]:
        workflow_root = tmp_path / task_id / "workflows" / workflow_id
        assert (workflow_root / "claim_direction_context.json").is_file()
        assert not (workflow_root / "claim_direction_proposal.json").exists()
        assert not (workflow_root / "claim_direction_check.json").exists()
        assert not (workflow_root / "claim_direction_scientific_review.json").exists()
        events = [
            json.loads(line)
            for line in (workflow_root / "events.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        assert len(events) == 1
        assert events[0]["stage"] == "EXPLICIT_CLAIM_APPROVED"

    replay = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    assert replay == prepared
    state = coordinator._control.state(task_id)
    assert state.events[-2].schema_version == "9.0.0"
    assert state.events[-2].action_type is ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY
    assert state.events[-1].schema_version == "9.0.0"
    assert state.events[-1].child_result_type == "managed_claim_direction_entry"


def test_m4k_entry_tool_is_exposed() -> None:
    from pca_research_agent import mcp_server

    assert "prepare_research_task_claim_direction_entry" in mcp_server.mcp._tool_manager._tools
