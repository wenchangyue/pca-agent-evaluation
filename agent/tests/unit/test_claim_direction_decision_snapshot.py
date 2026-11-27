"""Synthetic decision snapshots exercise production gates, not scientific truth."""

import json
from functools import partial
from pathlib import Path

import pytest

from pca_research_agent.coordinator import (
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from pca_research_agent.evidence.managed_claim_direction_results import (
    CLAIM_DIRECTION_RESULT_CONFIRMATIONS,
)
from tests.unit.test_research_task_coordinator_m4g import _m4f_task
from tests.unit.test_research_task_coordinator_m4k import _accepted_m4j_source
from tests.unit.test_research_task_coordinator_m4k_access import (
    _decision,
    _executor_assertion,
    _host_assertion,
    _mixed_batch_proposal,
    _mixed_batch_review,
    _valid_batch_proposal,
    _valid_batch_review,
)


@pytest.mark.parametrize("action", ["REJECT", "ACCEPT_NO_ELIGIBLE_OUTPUT", "ACCEPT"])
def test_snapshot_is_recoverable_nonterminal_and_never_authority(tmp_path, monkeypatch, action):
    task = "offline-decision-snapshot"
    # Select the M5 contract in the fixture, without replacing production logic.
    with monkeypatch.context() as patch:
        patch.setattr(
            "tests.unit.test_relevance_entry_source._m4f_task",
            partial(_m4f_task, contract_version="m5-0.3.0"),
        )
        coordinator, _, _, _ = _accepted_m4j_source(
            tmp_path, task, accept_all_claims=action == "ACCEPT",
        )
    ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task, researcher_decision=_decision(ready, "APPROVE"),
    )
    proposal = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task, executor_assertion=_executor_assertion(),
    )
    proposal_output, markers = (
        _mixed_batch_proposal(proposal) if action == "ACCEPT"
        else (_valid_batch_proposal(proposal), None)
    )
    coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task, proposal_output=proposal_output,
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "1" * 64),
    )
    review = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task, executor_assertion=_executor_assertion(),
    )
    reviewed = coordinator.record_research_task_claim_direction_review_result(
        task_id=task, review_output=(
            _mixed_batch_review(review, markers) if markers else _valid_batch_review(review)
        ),
        host_assertion=_host_assertion("ClaimDirectionBatchReview", "2" * 64),
    )
    result = reviewed["delegated_state"]["claim_direction_result_bundle"]
    assert result["record_count"] <= 20
    assert len(result["pair_ordinal_index"]) == result["pair_count"]
    assert all("quantity_audit" in row for row in result["pair_ordinal_index"])
    assert all(not row["quantity_audit"]["can_state_magnitude"]
               for row in result["pair_ordinal_index"])
    if action == "ACCEPT":
        assert any(row["final_direction"] == "SUPPORTS" for row in result["pair_ordinal_index"])
    decision = {
        "action": action, "accepted_for_appraisal_entry_preparation": (
            [row["claim_id"] for row in result["appraisal_eligible_claim_index"]]
            if action == "ACCEPT" else []
        ),
        "researcher_id": "synthetic-researcher",
        "decision_reason": "Offline engineering fixture only.",
        "confirmations": {key: True for key in CLAIM_DIRECTION_RESULT_CONFIRMATIONS},
    }
    from pca_research_agent.coordinator import claim_direction_snapshot as module

    def crash(*args, **kwargs):
        raise OSError("synthetic interruption after decision binding")

    with monkeypatch.context() as patch:
        patch.setattr(module, "persist_decision_snapshot", crash)
        with pytest.raises(ResearchTaskCoordinatorActionError, match="synthetic interruption"):
            coordinator.decide_research_task_claim_direction_result(
                task_id=task, researcher_decision=decision,
            )
    # Fresh process owner can recover the already bound decision; no re-execution.
    coordinator = ResearchTaskCoordinator(tmp_path)
    state = coordinator.inspect(task_id=task)
    assert state["phase"] == "RESEARCHER_DECISION"
    assert state["status"] != "TERMINAL"
    assert not any(state["permissions"].values())
    assert not list(tmp_path.rglob("claim_direction_decision_snapshots/*.json"))
    saved = coordinator.decide_research_task_claim_direction_result(
        task_id=task, researcher_decision=decision,
    )
    assert saved == state
    paths = list(tmp_path.rglob("claim_direction_decision_snapshots/*.json"))
    assert len(paths) == 1
    path: Path = paths[0]
    content = path.read_bytes()
    # Route assessment contains tuples; the persisted projection is JSON.
    assert json.loads(content) == json.loads(json.dumps(state))
    assert path.stat().st_mode & 0o777 == 0o600
    assert coordinator.decide_research_task_claim_direction_result(
        task_id=task, researcher_decision=decision,
    ) == state
    assert path.read_bytes() == content
    # Forging a saved display projection cannot grant permissions on inspection.
    altered = json.loads(content)
    altered["status"] = "TERMINAL"
    altered["permissions"] = {key: True for key in state["permissions"]}
    path.write_text(json.dumps(altered))
    assert coordinator.inspect(task_id=task) == state
    with pytest.raises(ResearchTaskCoordinatorActionError, match="snapshot bytes"):
        coordinator.decide_research_task_claim_direction_result(
            task_id=task, researcher_decision=decision,
        )
    assert coordinator.inspect(task_id=task) == state
