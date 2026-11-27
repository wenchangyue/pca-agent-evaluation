from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator import ControlAction
from pca_research_agent.coordinator.model_handoff import (
    ModelActionHandoffError,
    ResearchTaskModelActionStore,
    build_claim_direction_model_action_request,
    model_executor_identity,
)
from pca_research_agent.evidence import managed_claim_direction_batch_contract as batch_contract
from pca_research_agent.evidence.managed_claim_direction import managed_claim_direction_contract
from pca_research_agent.evidence.managed_claim_direction_attempts import (
    build_claim_direction_attempt_authorization,
)
from pca_research_agent.evidence.managed_claim_direction_batch_contract import (
    ManagedClaimDirectionBatchContractError,
    validate_claim_direction_batch_response_envelope,
)
from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    build_claim_direction_host_runtime_preflight,
    build_claude_code_host_runtime_profile,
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


def _request(
    root: Path,
    *,
    review: bool,
    executor_identity: str | None = None,
    approved_executor_identity: str | None = None,
    input_tokens: int = 8_000,
    host_runtime_profile: dict[str, object] | None = None,
    host_runtime_preflight: dict[str, object] | None = None,
):
    task_id = "m4k-direction-request"
    (root / task_id).mkdir(mode=0o700, parents=True, exist_ok=True)
    approved = model_executor_identity(
        model_provider_label="OpenAI",
        model_name_label="GPT-5.6",
        host_client_label="Codex",
    )
    action = (
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
        if review
        else ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
    )
    action_key = ("2" if review else "1") * 64
    proposal_artifact = (
        _artifact(
            root,
            task_id=task_id,
            name="proposal",
            artifact_type="managed_claim_direction_proposal_bundle_artifact_index",
        )
        if review
        else None
    )
    predecessor = proposal_artifact or _artifact(
        root,
        task_id=task_id,
        name="release",
        artifact_type="claim_direction_execution_release",
    )
    return build_claim_direction_model_action_request(
        task_id=task_id,
        control_session_id="control_session_0123456789abcdef",
        action_type=action,
        action_key_sha256=action_key,
        child_attempt_label=f"m4k-{action.value.lower().replace('_', '-')}-{action_key[:16]}",
        context_payload_sha256="3" * 64,
        context_payload_byte_size=32_000,
        context_payload_input_tokens=input_tokens,
        control_session_artifact=_artifact(
            root,
            task_id=task_id,
            name="session",
            artifact_type="research_task_control_session",
        ),
        control_session_request_sha256="4" * 64,
        action_predecessor_artifact=predecessor,
        registry_identities={"managed_claim_direction_contract": "5" * 64},
        preexisting_result_ids=(
            ("claim_direction_proposal_bundle_0123456789abcdef",) if review else ()
        ),
        model_executor_identity_sha256=executor_identity or approved,
        claim_direction_entry_id="claim_direction_entry_0123456789abcdef",
        claim_direction_entry_artifact=_artifact(
            root,
            task_id=task_id,
            name="entry",
            artifact_type="managed_claim_direction_entry_artifact_index",
        ),
        claim_direction_access_decision_id=("claim_direction_access_decision_0123456789abcdef"),
        claim_direction_access_decision_artifact=_artifact(
            root,
            task_id=task_id,
            name="decision",
            artifact_type="claim_direction_model_access_decision",
        ),
        claim_direction_execution_release_sha256="6" * 64,
        claim_direction_execution_release_artifact=_artifact(
            root,
            task_id=task_id,
            name="release-artifact",
            artifact_type="claim_direction_execution_release",
        ),
        claim_direction_attempt_id="claim_direction_attempt_0123456789abcdef",
        batch_digest="b" * 64,
        managed_contract_sha256="5" * 64,
        capacity_projection_sha256="7" * 64,
        release_stage_leg_sha256="8" * 64,
        approved_stage_executor_identities=(approved_executor_identity or approved,),
        model_plan_sha256="9" * 64,
        independent_review_minimum="DISTINCT_SESSION_SELF_ASSERTED",
        external_data_artifact=_artifact(
            root,
            task_id=task_id,
            name="abstracts",
            artifact_type="abstract_snapshot",
        ),
        claim_direction_proposal_artifact=proposal_artifact,
        executor_input_token_ceiling=12_000,
        executor_max_output_tokens=64_000,
        requested_max_output_tokens=32_000,
        output_tokenizer_id="tiktoken:o200k_base",
        output_tokenizer_version="0.13.0",
        tokenizer_descriptor_sha256="a" * 64,
        per_attempt_cost_usd_ceiling=1.0,
        host_runtime_profile=host_runtime_profile,
        host_runtime_preflight=host_runtime_preflight,
    )


def _r1_review_contract() -> tuple[str, dict[str, object], dict[str, object]]:
    executor = model_executor_identity(
        model_provider_label="Anthropic",
        model_name_label="Claude Opus 5",
        host_client_label="Claude Code",
    )
    profile = build_claude_code_host_runtime_profile(
        host_client_version="2.1.232",
        model_provider_label="Anthropic",
        model_name_label="Claude Opus 5",
        allowed_canonical_model_ids=["claude-opus-5"],
        requested_max_output_tokens=32_000,
        output_schema_profile="managed_claim_direction_batch_review_compatible_v1",
        schema_adapter_version="0.1.0",
        host_session_budget_stop_usd="1.0",
        reasoning_effort="high",
        max_thinking_tokens=4_000,
    )
    preflight = build_claim_direction_host_runtime_preflight(
        task_id="m4k-direction-request",
        stage_name="ClaimDirectionBatchReview",
        action_type="EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW",
        context_payload_sha256="3" * 64,
        model_executor_identity_sha256=executor,
        profile=profile,
        observed_host_client_version="2.1.232",
        observed_executable_name="claude",
        observed_environment_controls=profile["environment_controls"],
        observed_cli_controls=profile["cli_controls"],
        host_session_label_sha256="c" * 64,
        checked_at_utc="2026-08-30T12:00:00+00:00",
    )
    return executor, profile, preflight


@pytest.mark.parametrize("review", [False, True])
def test_v5_request_binds_exact_batch_capacity_and_two_leg_stage(
    tmp_path: Path,
    review: bool,
) -> None:
    request = _request(tmp_path, review=review)
    store = ResearchTaskModelActionStore(tmp_path)
    artifact = store.persist_request(request)
    loaded, loaded_artifact = store.load_request(
        task_id=str(request["task_id"]),
        model_action_request_id=str(request["model_action_request_id"]),
    )

    assert loaded == request
    assert loaded_artifact == artifact
    assert request["schema_version"] == "0.5.0"
    assert request["expected_stage_names"] == [
        "ClaimDirectionBatchReview" if review else "ClaimDirectionBatchProposal"
    ]
    assert (request["claim_direction_proposal_artifact"] is not None) is review
    assert request["context_payload_input_tokens"] <= request["executor_input_token_ceiling"]
    assert request["requested_max_output_tokens"] <= request["executor_max_output_tokens"]
    assert request["maximum_attempts"] == 2
    assert request["attempts_strictly_serial"] is True
    assert request["attempt_tokens_are_single_use"] is True
    assert request["no_network"] is True


def test_v5_request_rejects_off_allowlist_and_oversized_input(tmp_path: Path) -> None:
    off_allowlist = model_executor_identity(
        model_provider_label="Unapproved",
        model_name_label="Model",
        host_client_label="Client",
    )
    with pytest.raises(ModelActionHandoffError, match="not in the approved allowlist"):
        _request(tmp_path / "off-allowlist", review=False, executor_identity=off_allowlist)
    with pytest.raises(ModelActionHandoffError, match="exceeds its approved executor envelope"):
        _request(tmp_path / "oversized-input", review=False, input_tokens=12_001)


def test_v6_request_and_attempt_authorization_bind_exact_host_controls(
    tmp_path: Path,
) -> None:
    executor, profile, preflight = _r1_review_contract()
    request = _request(
        tmp_path,
        review=True,
        executor_identity=executor,
        approved_executor_identity=executor,
        host_runtime_profile=profile,
        host_runtime_preflight=preflight,
    )
    store = ResearchTaskModelActionStore(tmp_path)
    request_artifact = store.persist_request(request)
    loaded, loaded_artifact = store.load_request(
        task_id=str(request["task_id"]),
        model_action_request_id=str(request["model_action_request_id"]),
    )
    authorization = build_claim_direction_attempt_authorization(
        request=loaded,
        request_artifact=loaded_artifact,
        attempt_index=1,
        predecessor_rejection=None,
    )

    assert loaded_artifact == request_artifact
    assert loaded["schema_version"] == "0.6.0"
    assert loaded["host_runtime_profile_sha256"] == profile["host_runtime_profile_sha256"]
    assert loaded["host_runtime_preflight_sha256"] == preflight["host_runtime_preflight_sha256"]
    assert authorization["schema_version"] == "0.2.0"
    assert authorization["host_runtime_profile_sha256"] == loaded["host_runtime_profile_sha256"]
    assert authorization["host_runtime_preflight_sha256"] == loaded["host_runtime_preflight_sha256"]
    assert authorization["hard_pre_request_cost_cap"] is False


def test_v6_request_rejects_preflight_drift_before_request_persistence(
    tmp_path: Path,
) -> None:
    executor, profile, preflight = _r1_review_contract()
    drifted = dict(preflight)
    drifted["context_payload_sha256"] = "f" * 64

    with pytest.raises(ModelActionHandoffError, match="preflight"):
        _request(
            tmp_path,
            review=True,
            executor_identity=executor,
            approved_executor_identity=executor,
            host_runtime_profile=profile,
            host_runtime_preflight=drifted,
        )

    assert not list(tmp_path.rglob("model_action_request_*.json"))


def test_max_pair_fixtures_preserve_contract_and_measure_byte_headroom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = {
        "claim_direction_entry_id": "claim_direction_entry_0123456789abcdef",
        "batch_digest": "b" * 64,
        "batch_proposal_prompt_version": "pubmed_claim_direction_batch_proposal_v1",
        "batch_review_prompt_version": "pubmed_claim_direction_batch_review_v1",
        "claims": [{"claim_id": f"claim_{index:016x}"} for index in range(10)],
        "records": [{"pmid": str(10_000_000 + index)} for index in range(20)],
    }
    monkeypatch.setattr(
        batch_contract,
        "validate_claim_direction_batch_proposal",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        batch_contract,
        "validate_claim_direction_batch_review",
        lambda *_args, **_kwargs: None,
    )
    proposal = batch_contract._proposal_fixture(entry, maximal=True)
    review = batch_contract._review_fixture(entry, maximal=True)
    contract = managed_claim_direction_contract()
    proposal_projection = batch_contract._stage_projection(
        request_realistic={"fixture": "request"},
        request_maximal={"fixture": "request"},
        output_realistic=proposal,
        output_maximal=proposal,
    )
    review_projection = batch_contract._stage_projection(
        request_realistic={"fixture": "request"},
        request_maximal={"fixture": "request"},
        output_realistic=review,
        output_maximal=review,
    )
    batch_contract._add_output_byte_headroom(
        proposal_projection,
        max_response_bytes=250_000,
        variable_characters=batch_contract._maximal_fixture_variable_characters(
            pair_count=200,
            proposal=True,
        ),
    )
    batch_contract._add_output_byte_headroom(
        review_projection,
        max_response_bytes=250_000,
        variable_characters=batch_contract._maximal_fixture_variable_characters(
            pair_count=200,
            proposal=False,
        ),
    )

    assert contract["contract_sha256"] == (
        "c89fd857d6ce0388c35294306dc781486b1e99f67bee7b398cd119c565a47dce"
    )
    assert proposal_projection["maximal_valid_output_bytes"] == 179_627
    assert proposal_projection["output_byte_headroom"] == 70_373
    assert (
        proposal_projection["supported_mean_utf8_bytes_per_variable_character_millionths"]
        == 1_486_673
    )
    assert review_projection["maximal_valid_output_bytes"] == 132_451
    assert review_projection["output_byte_headroom"] == 117_549
    assert (
        review_projection["supported_mean_utf8_bytes_per_variable_character_millionths"]
        == 2_216_863
    )
    assert len(proposal["pairs"]) == len(review["pairs"]) == 200
    assert len(proposal["pairs"][0]["rationale"]) == 160
    assert [len(item) for item in proposal["pairs"][0]["evidence_spans"]] == [160, 160]
    assert [len(item) for item in proposal["pairs"][0]["limitations"]] == [120, 120]
    assert len(review["pairs"][0]["rationale"]) == 160
    assert [len(item) for item in review["pairs"][0]["evidence_spans"]] == [160, 160]
    for offset in range(10):
        text = batch_contract._fixture_text(200, offset=offset)
        assert text.isascii()
        assert len(text) == len(text.encode("utf-8")) == 200

    cjk = {**proposal, "model_provenance": dict(proposal["model_provenance"])}
    cjk["model_provenance"] = {
        **cjk["model_provenance"],
        "provider": "甲" * 200,
        "model": "乙" * 200,
        "reasoning_effort": "丙" * 200,
    }
    cjk["pairs"] = [
        {
            **item,
            "rationale": "丁" * 160,
            "evidence_spans": ["戊" * 160, "己" * 160],
            "limitations": ["庚" * 120, "辛" * 120],
        }
        for item in proposal["pairs"]
    ]
    batch_contract._validate_schema(cjk, batch_contract._PROPOSAL_SCHEMA)
    with pytest.raises(
        ManagedClaimDirectionBatchContractError,
        match="fixed response envelope",
    ):
        validate_claim_direction_batch_response_envelope(
            cjk,
            requested_max_output_tokens=1_000_000,
        )
