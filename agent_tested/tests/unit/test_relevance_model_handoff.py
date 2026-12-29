from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator import ControlAction
from pca_research_agent.coordinator.model_handoff import (
    ModelActionHandoffError,
    ResearchTaskModelActionStore,
    build_relevance_model_action_request,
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


def _request(root: Path, *, executor_identity: str | None = None):
    task_id = "m4i-relevance-request"
    (root / task_id).mkdir(mode=0o700)
    approved = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="GPT-5.6",
        host_client_label="Codex",
    )
    action_key = "1" * 64
    return build_relevance_model_action_request(
        task_id=task_id,
        control_session_id="control_session_0123456789abcdef",
        action_type=ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
        action_key_sha256=action_key,
        child_attempt_label=(
            "m4i-execute-relevance-proposal-" + action_key[:16]
        ),
        context_payload_sha256="2" * 64,
        control_session_artifact=_artifact(
            root,
            task_id=task_id,
            name="session",
            artifact_type="research_task_control_session",
        ),
        control_session_request_sha256="3" * 64,
        action_predecessor_artifact=_artifact(
            root,
            task_id=task_id,
            name="release",
            artifact_type="relevance_execution_release",
        ),
        registry_identities={
            "capability_descriptor": "4" * 64,
            "relevance_runtime_registry": "5" * 64,
            "review_mapper_truth_table": "6" * 64,
        },
        preexisting_result_ids=(),
        model_executor_identity_sha256=executor_identity or approved,
        relevance_entry_id="relevance_entry_0123456789abcdef",
        relevance_entry_artifact=_artifact(
            root,
            task_id=task_id,
            name="entry",
            artifact_type="relevance_screening_entry",
        ),
        relevance_access_decision_id=(
            "relevance_access_decision_0123456789abcdef"
        ),
        relevance_access_decision_artifact=_artifact(
            root,
            task_id=task_id,
            name="decision",
            artifact_type="relevance_model_access_decision",
        ),
        relevance_execution_release_sha256="7" * 64,
        relevance_execution_release_artifact=_artifact(
            root,
            task_id=task_id,
            name="release-artifact",
            artifact_type="relevance_execution_release",
        ),
        relevance_workflow_id="relevance_0123456789abcdef",
        approved_stage_executor_identities=(approved,),
        model_plan_sha256="8" * 64,
        independent_review_minimum="DISTINCT_SESSION_SELF_ASSERTED",
        external_data_artifact=_artifact(
            root,
            task_id=task_id,
            name="abstracts",
            artifact_type="abstract_snapshot",
        ),
        review_mapper_name="blind_assessment_to_review_action",
        review_mapper_version="1.0.0",
        review_mapper_truth_table_sha256="6" * 64,
    )


def test_relevance_request_v3_is_stage_scoped_and_store_idempotent(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    store = ResearchTaskModelActionStore(tmp_path)

    first = store.persist_request(request)
    repeated = store.persist_request(request)
    loaded, loaded_artifact = store.load_request(
        task_id=request["task_id"],
        model_action_request_id=request["model_action_request_id"],
    )

    assert first == repeated == loaded_artifact
    assert loaded == request
    assert request["schema_version"] == "0.3.0"
    assert request["expected_stage_names"] == ["RelevanceProposal"]
    assert request["no_network"] is True
    assert request["external_data_artifact"]["artifact_type"] == (
        "abstract_snapshot"
    )
    assert request["model_executor_identity_sha256"] in (
        request["approved_stage_executor_identities"]
    )
    assert "abstract_text" not in request


def test_relevance_request_rejects_executor_before_request_persistence(
    tmp_path: Path,
) -> None:
    off_allowlist = model_executor_identity(
        model_provider_label="Unapproved",
        model_name_label="Model",
        host_client_label="Client",
    )

    with pytest.raises(
        ModelActionHandoffError,
        match="not in the approved stage allowlist",
    ):
        _request(tmp_path, executor_identity=off_allowlist)

    assert not (tmp_path / "m4i-relevance-request" / "model_actions").exists()
