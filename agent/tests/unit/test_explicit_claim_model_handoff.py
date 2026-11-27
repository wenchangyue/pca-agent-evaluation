from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator import ControlAction
from pca_research_agent.coordinator.model_handoff import (
    ModelActionHandoffError,
    ResearchTaskModelActionStore,
    build_explicit_claim_model_action_request,
    model_executor_identity,
)
from tests.unit.test_research_task_control_store import _child_artifact


def _artifact(
    root: Path,
    *,
    task_id: str,
    name: str,
    artifact_type: str,
) -> dict[str, object]:
    return _child_artifact(
        root,
        task_id=task_id,
        filename=f"{name}.json",
        artifact_type=artifact_type,
        payload={"task_id": task_id, "name": name},
    )


def _request(root: Path, *, review: bool, executor_identity: str | None = None):
    task_id = "m4j-explicit-request"
    (root / task_id).mkdir(mode=0o700, exist_ok=True)
    approved = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="GPT-5.6",
        host_client_label="Codex",
    )
    action = (
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
        if review
        else ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL
    )
    action_key = ("2" if review else "1") * 64
    proposal_artifact = (
        _artifact(
            root,
            task_id=task_id,
            name="proposal",
            artifact_type="managed_explicit_claim_proposal_bundle_artifact_index",
        )
        if review
        else None
    )
    predecessor = proposal_artifact or _artifact(
        root,
        task_id=task_id,
        name="release",
        artifact_type="explicit_claim_execution_release",
    )
    return build_explicit_claim_model_action_request(
        task_id=task_id,
        control_session_id="control_session_0123456789abcdef",
        action_type=action,
        action_key_sha256=action_key,
        child_attempt_label=(f"m4j-{action.value.lower().replace('_', '-')}-{action_key[:16]}"),
        context_payload_sha256="3" * 64,
        control_session_artifact=_artifact(
            root,
            task_id=task_id,
            name="session",
            artifact_type="research_task_control_session",
        ),
        control_session_request_sha256="4" * 64,
        action_predecessor_artifact=predecessor,
        registry_identities={"managed_explicit_claim_contract": "5" * 64},
        preexisting_result_ids=(
            ("explicit_claim_proposal_bundle_0123456789abcdef",) if review else ()
        ),
        model_executor_identity_sha256=executor_identity or approved,
        explicit_claim_entry_id="explicit_claim_entry_0123456789abcdef",
        explicit_claim_entry_artifact=_artifact(
            root,
            task_id=task_id,
            name="entry",
            artifact_type="managed_explicit_claim_entry",
        ),
        explicit_claim_access_decision_id=("explicit_claim_access_decision_0123456789abcdef"),
        explicit_claim_access_decision_artifact=_artifact(
            root,
            task_id=task_id,
            name="decision",
            artifact_type="explicit_claim_model_access_decision",
        ),
        explicit_claim_execution_release_sha256="6" * 64,
        explicit_claim_execution_release_artifact=_artifact(
            root,
            task_id=task_id,
            name="release-artifact",
            artifact_type="explicit_claim_execution_release",
        ),
        inner_explicit_claim_workflow_id="claim_binding_0123456789abcdef",
        managed_contract_sha256="5" * 64,
        release_stage_leg_sha256="7" * 64,
        approved_stage_executor_identities=(approved,),
        model_plan_sha256="8" * 64,
        independent_review_minimum="DISTINCT_SESSION_SELF_ASSERTED",
        external_data_artifact=_artifact(
            root,
            task_id=task_id,
            name="abstracts",
            artifact_type="abstract_snapshot",
        ),
        explicit_claim_proposal_artifact=proposal_artifact,
    )


@pytest.mark.parametrize("review", [False, True])
def test_v4_request_binds_two_leg_stage_and_exact_proposal(tmp_path: Path, review: bool) -> None:
    request = _request(tmp_path, review=review)
    store = ResearchTaskModelActionStore(tmp_path)
    artifact = store.persist_request(request)
    loaded, loaded_artifact = store.load_request(
        task_id=str(request["task_id"]),
        model_action_request_id=str(request["model_action_request_id"]),
    )
    assert loaded == request
    assert loaded_artifact == artifact
    assert request["schema_version"] == "0.4.0"
    assert request["expected_stage_names"] == [
        "ExplicitClaimFormulationReview" if review else "ExplicitClaimProposal"
    ]
    assert (request["explicit_claim_proposal_artifact"] is not None) is review
    assert request["no_network"] is True


def test_v4_request_rejects_executor_outside_stage_allowlist(
    tmp_path: Path,
) -> None:
    off_allowlist = model_executor_identity(
        model_provider_label="Unapproved",
        model_name_label="Model",
        host_client_label="Client",
    )
    with pytest.raises(ModelActionHandoffError, match="not in the approved allowlist"):
        _request(tmp_path, review=False, executor_identity=off_allowlist)
