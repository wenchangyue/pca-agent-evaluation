from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator import ControlAction
from pca_research_agent.coordinator.service import ResearchTaskCoordinatorActionError
from pca_research_agent.evidence.managed_claim_direction_access import (
    CLAIM_DIRECTION_ACCESS_CANCELLATION_CONFIRMATION,
    CLAIM_DIRECTION_HOST_RUNTIME_CONTRACT_VERSION,
    CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS,
    CLAIM_DIRECTION_SUBSCRIPTION_HOST_CONFIRMATIONS,
    ClaimDirectionAccessError,
    _model_plan,
)
from pca_research_agent.evidence.managed_claim_direction_batch_contract import (
    ManagedClaimDirectionBatchContractError,
    load_managed_claim_direction_contexts,
    split_and_validate_claim_direction_batch_proposal,
    split_and_validate_claim_direction_batch_review,
)
from pca_research_agent.evidence.managed_claim_direction_failure import (
    CLAIM_DIRECTION_FAILURE_CONFIRMATIONS,
)
from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    build_claude_code_host_runtime_profile,
)
from pca_research_agent.evidence.managed_claim_direction_results import (
    CLAIM_DIRECTION_RESULT_CONFIRMATIONS,
    _ordinal_quartile,
    build_claim_direction_result_researcher_decision,
)
from tests.unit.test_research_task_coordinator_m4k import _accepted_m4j_source


def _candidate(capacity: dict[str, object], stage: str) -> dict[str, object]:
    stages = capacity["stages"]
    assert isinstance(stages, dict)
    projection = stages[stage]
    assert isinstance(projection, dict)
    return {
        "model_provider_label": "OpenAI",
        "model_name_label": "GPT-5.6",
        "host_client_label": "Codex",
        "output_tokenizer_id": "tiktoken:o200k_base",
        "output_tokenizer_version": "0.13.0",
        "executor_input_token_ceiling": max(
            20_000, int(projection["required_input_token_ceiling"])
        ),
        "executor_max_output_tokens": 128_000,
        "requested_max_output_tokens": max(20_000, int(projection["maximal_valid_output_tokens"])),
        "input_cost_usd_per_million_tokens": 1.25,
        "output_cost_usd_per_million_tokens": 10.0,
        "per_attempt_cost_usd_ceiling": 1.0,
        "pricing_basis": "Test-only researcher-supplied numeric price fixture.",
    }


def _decision(prepared: dict[str, object], action: str) -> dict[str, object]:
    positive = action == "APPROVE"
    delegated = prepared["delegated_state"]
    assert isinstance(delegated, dict)
    capacity = delegated["capacity_projection"]
    assert isinstance(capacity, dict)
    stages = capacity["stages"]
    assert isinstance(stages, dict)
    model_plan = {stage: ([_candidate(capacity, stage)] if positive else []) for stage in stages}
    return {
        "action": action,
        "researcher_id": "researcher-local-1",
        "decision_reason": f"{action} only this exact bounded M4k packet.",
        "confirmations": {key: positive for key in CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS},
        "model_plan": model_plan,
    }


def _r1_decision(prepared: dict[str, object]) -> dict[str, object]:
    delegated = prepared["delegated_state"]
    assert isinstance(delegated, dict)
    capacity = delegated["capacity_projection"]
    assert isinstance(capacity, dict)
    proposal = _candidate(capacity, "ClaimDirectionBatchProposal")
    review = _candidate(capacity, "ClaimDirectionBatchReview")
    review.update(
        {
            "model_provider_label": "Anthropic",
            "model_name_label": "Claude Opus 5",
            "host_client_label": "Claude Code",
            "input_cost_usd_per_million_tokens": 5.0,
            "output_cost_usd_per_million_tokens": 25.0,
        }
    )
    review["host_runtime_profile"] = build_claude_code_host_runtime_profile(
        host_client_version="2.1.232",
        model_provider_label="Anthropic",
        model_name_label="Claude Opus 5",
        allowed_canonical_model_ids=["claude-opus-5"],
        requested_max_output_tokens=int(review["requested_max_output_tokens"]),
        output_schema_profile="managed_claim_direction_batch_review_compatible_v1",
        schema_adapter_version="0.1.0",
        host_session_budget_stop_usd=str(review["per_attempt_cost_usd_ceiling"]),
        reasoning_effort="high",
        max_thinking_tokens=4_000,
    )
    confirmations = CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS + (
        CLAIM_DIRECTION_SUBSCRIPTION_HOST_CONFIRMATIONS
    )
    return {
        "action": "APPROVE",
        "researcher_id": "researcher-local-1",
        "decision_reason": "Approve this exact R1 subscription Host envelope only.",
        "confirmations": {key: True for key in confirmations},
        "model_plan": {
            "ClaimDirectionBatchProposal": [proposal],
            "ClaimDirectionBatchReview": [review],
        },
        "host_runtime_contract_version": CLAIM_DIRECTION_HOST_RUNTIME_CONTRACT_VERSION,
    }


def _executor_assertion() -> dict[str, str]:
    return {
        "model_provider_label": "OpenAI",
        "model_name_label": "GPT-5.6",
        "host_client_label": "Codex",
    }


def test_r1_model_plan_requires_and_binds_claude_runtime_profile() -> None:
    projection = {
        "required_input_token_ceiling": 10_000,
        "maximal_valid_output_tokens": 15_000,
    }
    capacity = {
        "stages": {
            "ClaimDirectionBatchProposal": projection,
            "ClaimDirectionBatchReview": projection,
        }
    }

    def candidate(provider: str, model: str, client: str) -> dict[str, object]:
        return {
            "model_provider_label": provider,
            "model_name_label": model,
            "host_client_label": client,
            "output_tokenizer_id": "tiktoken:o200k_base",
            "output_tokenizer_version": "0.13.0",
            "executor_input_token_ceiling": 20_000,
            "executor_max_output_tokens": 64_000,
            "requested_max_output_tokens": 20_000,
            "input_cost_usd_per_million_tokens": 1.0,
            "output_cost_usd_per_million_tokens": 10.0,
            "per_attempt_cost_usd_ceiling": 0.9,
            "pricing_basis": "Test-only numeric price fixture.",
        }

    profile = build_claude_code_host_runtime_profile(
        host_client_version="2.1.232",
        model_provider_label="Anthropic",
        model_name_label="Claude Opus 5",
        allowed_canonical_model_ids=["claude-opus-5"],
        requested_max_output_tokens=20_000,
        output_schema_profile="managed_claim_direction_batch_review_compatible_v1",
        schema_adapter_version="0.1.0",
        host_session_budget_stop_usd="0.9",
        reasoning_effort="high",
        max_thinking_tokens=4_000,
    )
    proposal = candidate("OpenAI", "GPT-5.6", "Codex")
    review = candidate("Anthropic", "Claude Opus 5", "Claude Code")
    review["host_runtime_profile"] = profile
    normalized = _model_plan(
        {
            "ClaimDirectionBatchProposal": [proposal],
            "ClaimDirectionBatchReview": [review],
        },
        capacity_projection=capacity,
        require_executors=True,
        require_runtime_profiles=True,
    )
    normalized_review = normalized["ClaimDirectionBatchReview"][0]
    assert (
        normalized_review["host_runtime_profile_sha256"] == profile["host_runtime_profile_sha256"]
    )
    assert normalized_review["hard_pre_request_cost_cap"] is False

    with pytest.raises(ClaimDirectionAccessError, match="requires an approved"):
        _model_plan(
            {
                "ClaimDirectionBatchProposal": [proposal],
                "ClaimDirectionBatchReview": [
                    candidate("Anthropic", "Claude Opus 5", "Claude Code")
                ],
            },
            capacity_projection=capacity,
            require_executors=True,
            require_runtime_profiles=True,
        )


def _host_assertion(stage_name: str, session_sha256: str) -> dict[str, object]:
    return {
        "stage_name": stage_name,
        "host_tool_name": "codex_host",
        "host_bridge_contract_version": "0.5.0",
        **_executor_assertion(),
        "host_session_label_sha256": session_sha256,
        "usage_disposition": "UNAVAILABLE",
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
    }


def _r1_review_host_assertion(
    profile: dict[str, object],
    *,
    input_tokens: int = 500,
    output_tokens: int = 1_000,
    cost_usd: str = "0.5",
) -> dict[str, object]:
    return {
        "stage_name": "ClaimDirectionBatchReview",
        "host_tool_name": "claude_code",
        "host_bridge_contract_version": "0.6.0",
        "model_provider_label": profile["model_provider_label"],
        "model_name_label": profile["model_name_label"],
        "host_client_label": profile["host_client_label"],
        "host_session_label_sha256": "c" * 64,
        "usage_disposition": "HOST_REPORTED",
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
    }


def _r1_review_usage(*, auxiliary_model: bool = False) -> dict[str, object]:
    usage = [
        {
            "canonical_model_id": "claude-opus-5",
            "provider_label": "Anthropic",
            "input_tokens": 500,
            "cache_creation_input_tokens": 1_000,
            "cache_read_input_tokens": 250,
            "output_tokens": 1_000,
            "cost_usd": "0.5",
            "call_count": 1,
        }
    ]
    if auxiliary_model:
        usage.append(
            {
                "canonical_model_id": "claude-haiku-4-5",
                "provider_label": "Anthropic",
                "input_tokens": 10,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
                "output_tokens": 10,
                "cost_usd": "0.01",
                "call_count": 1,
            }
        )
    return {
        "terminal_reason": "completed",
        "structured_output_present": True,
        "per_model_usage": usage,
    }


def _valid_batch_proposal(prepared: dict[str, object]) -> dict[str, object]:
    request = prepared["batch_request"]
    assert isinstance(request, dict)
    task_context = request["task_context"]
    external_data = request["external_data"]
    assert isinstance(task_context, dict) and isinstance(external_data, dict)
    claims = task_context["claims"]
    records = external_data["records"]
    assert isinstance(claims, list) and isinstance(records, list)
    return {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": request["claim_direction_entry_id"],
        "batch_digest": request["batch_digest"],
        "prompt_version": request["prompt_version"],
        "model_provenance": {
            "provider": "OpenAI",
            "model": "GPT-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "pairs": [
            {
                "pair_ordinal": ordinal,
                "claim_id": claim["claim_id"],
                "pmid": record["pmid"],
                "direction": "DOES_NOT_ADDRESS",
                "rationale": "The abstract does not address this exact claim.",
                "evidence_spans": [],
                "limitations": ["Abstract-only assessment."],
                "confidence": 0.5,
            }
            for ordinal, (claim, record) in enumerate(
                ((claim, record) for claim in claims for record in records),
                start=1,
            )
        ],
    }


def _valid_batch_review(prepared: dict[str, object]) -> dict[str, object]:
    request = prepared["batch_request"]
    assert isinstance(request, dict)
    proposal = request["validated_proposal"]
    assert isinstance(proposal, dict)
    pairs = proposal["pairs"]
    assert isinstance(pairs, list)
    return {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": request["claim_direction_entry_id"],
        "batch_digest": request["batch_digest"],
        "prompt_version": request["prompt_version"],
        "independent_review": True,
        "model_provenance": {
            "provider": "OpenAI",
            "model": "GPT-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "pairs": [
            {
                "pair_ordinal": item["pair_ordinal"],
                "claim_id": item["claim_id"],
                "pmid": item["pmid"],
                "action": "AGREE",
                "final_direction": item["direction"],
                "rationale": "The Proposal follows the abstract-only boundary.",
                "evidence_spans": [],
                "confidence": 0.5,
            }
            for item in pairs
        ],
    }


def _mixed_batch_proposal(
    prepared: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    proposal = _valid_batch_proposal(prepared)
    request = prepared["batch_request"]
    assert isinstance(request, dict)
    task_context = request["task_context"]
    external_data = request["external_data"]
    assert isinstance(task_context, dict) and isinstance(external_data, dict)
    claims = task_context["claims"]
    records = external_data["records"]
    pairs = proposal["pairs"]
    assert isinstance(claims, list) and len(claims) >= 3
    assert isinstance(records, list) and records
    assert isinstance(pairs, list)
    record_count = len(records)
    span = str(records[0]["abstract_text"])[:80]
    assert span
    support_pair = pairs[0]
    blocked_pair = pairs[record_count]
    override_pair = pairs[record_count * 2]
    for pair in (support_pair, blocked_pair):
        pair["direction"] = "SUPPORTS"
        pair["rationale"] = "The abstract contains a direct statement relevant to this claim."
        pair["evidence_spans"] = [span]
        pair["confidence"] = 0.8
    return proposal, {
        "span": span,
        "support_pair_ordinal": support_pair["pair_ordinal"],
        "blocked_pair_ordinal": blocked_pair["pair_ordinal"],
        "override_pair_ordinal": override_pair["pair_ordinal"],
        "support_claim_id": claims[0]["claim_id"],
        "blocked_claim_id": claims[1]["claim_id"],
        "override_claim_id": claims[2]["claim_id"],
    }


def _mixed_batch_review(
    prepared: dict[str, object],
    markers: dict[str, object],
) -> dict[str, object]:
    review = _valid_batch_review(prepared)
    pairs = review["pairs"]
    assert isinstance(pairs, list)
    by_ordinal = {item["pair_ordinal"]: item for item in pairs}
    blocked = by_ordinal[markers["blocked_pair_ordinal"]]
    blocked.update(
        {
            "action": "BLOCK",
            "final_direction": None,
            "rationale": "The abstract-only evidence cannot be reviewed safely for this claim.",
            "evidence_spans": [],
            "confidence": 0.2,
        }
    )
    overridden = by_ordinal[markers["override_pair_ordinal"]]
    overridden.update(
        {
            "action": "OVERRIDE",
            "final_direction": "SUPPORTS",
            "rationale": "The verbatim abstract text supports rather than omits this claim.",
            "evidence_spans": [markers["span"]],
            "confidence": 0.8,
        }
    )
    return review


def test_m4k_access_is_bounded_replayable_and_cancellable(tmp_path: Path) -> None:
    task_id = "m4k-access-approve"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    prepared = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    decision = _decision(prepared, "APPROVE")

    undersized = dict(decision)
    plan = {stage: [dict(items[0])] for stage, items in dict(decision["model_plan"]).items()}
    first_stage = next(iter(plan))
    plan[first_stage][0]["requested_max_output_tokens"] = 1
    undersized["model_plan"] = plan
    before = coordinator._control.state(task_id)
    with pytest.raises(
        ResearchTaskCoordinatorActionError,
        match="token ceiling cannot contain",
    ):
        coordinator.decide_research_task_claim_direction_model_access(
            task_id=task_id,
            researcher_decision=undersized,
        )
    assert coordinator._control.state(task_id) == before

    approved = coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=decision,
    )
    assert approved["status"] == "READY_FOR_CLAIM_DIRECTION_BATCH_PROPOSAL"
    assert approved["next_action"] == "EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL"
    assert approved["action_owner"] == "MODEL"
    assert approved["permissions"]["control_cancel_claim_direction_model_access"]
    assert approved["permissions"]["control_execute_claim_direction_batch_proposal"]
    delegated = approved["delegated_state"]
    access = delegated["decision"]
    release = delegated["execution_release"]
    assert access["action"] == "APPROVE"
    assert access["batch_conditioning_not_equivalent_to_per_claim"] is True
    assert access["capacity_projection"]["tokenizer"]["tokenizer_version"] == "0.13.0"
    assert access["total_release_cost_usd_ceiling"] == 4.0
    assert release["release_is_two_leg"] is True
    assert release["maximum_attempts_per_stage"] == 2
    assert release["attempt_tokens_are_single_use"] is True
    assert delegated["claim_direction_executed"] is False
    assert delegated["can_enter_claim_ledger"] is False
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_proposal.json"))

    entry_binding = coordinator._bindings_by_action(coordinator._control.state(task_id))[
        ControlAction.PREPARE_CLAIM_DIRECTION_ENTRY
    ]
    entry_bundle = coordinator._claim_direction_entries.load(
        task_id=task_id,
        entry_id=str(entry_binding.child_result_id),
    )
    contexts = load_managed_claim_direction_contexts(
        runs_root=tmp_path,
        entry_bundle=entry_bundle,
    )
    entry = entry_bundle.entry
    proposal = {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "prompt_version": entry["batch_proposal_prompt_version"],
        "model_provenance": {
            "provider": "OpenAI",
            "model": "GPT-5.6",
            "mode": "CODEX_HOST",
            "reasoning_effort": "high",
        },
        "pairs": [
            {
                "pair_ordinal": ordinal,
                "claim_id": claim["claim_id"],
                "pmid": record["pmid"],
                "direction": "DOES_NOT_ADDRESS",
                "rationale": "The abstract does not address this exact claim.",
                "evidence_spans": [],
                "limitations": ["Abstract-only assessment."],
                "confidence": 0.5,
            }
            for ordinal, (claim, record) in enumerate(
                ((claim, record) for claim in entry["claims"] for record in entry["records"]),
                start=1,
            )
        ],
    }
    inner_proposals = split_and_validate_claim_direction_batch_proposal(
        proposal,
        entry_bundle=entry_bundle,
        contexts=contexts,
    )
    assert len(inner_proposals) == entry["claim_count"]
    assert sum(len(item.records) for item in inner_proposals) == entry["pair_count"]
    review = {
        "schema_version": "0.1.0",
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "batch_digest": entry["batch_digest"],
        "prompt_version": entry["batch_review_prompt_version"],
        "independent_review": True,
        "model_provenance": {
            "provider": "Anthropic",
            "model": "Claude Opus 5",
            "mode": "CLAUDE_CODE_HOST",
            "reasoning_effort": "high",
        },
        "pairs": [
            {
                "pair_ordinal": item["pair_ordinal"],
                "claim_id": item["claim_id"],
                "pmid": item["pmid"],
                "action": "AGREE",
                "final_direction": item["direction"],
                "rationale": "The Proposal follows the abstract-only boundary.",
                "evidence_spans": [],
                "confidence": 0.5,
            }
            for item in proposal["pairs"]
        ],
    }
    inner_reviews = split_and_validate_claim_direction_batch_review(
        review,
        entry_bundle=entry_bundle,
        contexts=contexts,
        proposals=inner_proposals,
    )
    assert len(inner_reviews) == entry["claim_count"]
    reordered = {**proposal, "pairs": list(reversed(proposal["pairs"]))}
    with pytest.raises(ManagedClaimDirectionBatchContractError, match="identity or pair order"):
        split_and_validate_claim_direction_batch_proposal(
            reordered,
            entry_bundle=entry_bundle,
            contexts=contexts,
        )
    non_directional_span = {**proposal, "pairs": [dict(item) for item in proposal["pairs"]]}
    non_directional_span["pairs"][0]["evidence_spans"] = [contexts[0].records[0].abstract_text[:20]]
    with pytest.raises(ManagedClaimDirectionBatchContractError, match="schema validation"):
        split_and_validate_claim_direction_batch_proposal(
            non_directional_span,
            entry_bundle=entry_bundle,
            contexts=contexts,
        )

    replay = coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=decision,
    )
    assert replay == approved
    state = coordinator._control.state(task_id)
    assert state.events[-2].schema_version == "9.0.0"
    assert state.events[-2].action_type is ControlAction.DECIDE_CLAIM_DIRECTION_MODEL_ACCESS
    assert state.events[-1].child_result_type == "claim_direction_model_access_decision"

    cancelled = coordinator.cancel_research_task_claim_direction_model_access(
        task_id=task_id,
        cancellation={
            "researcher_id": "researcher-local-1",
            "cancellation_reason": "Cancel before any M4k attempt starts.",
            "confirmation": {
                CLAIM_DIRECTION_ACCESS_CANCELLATION_CONFIRMATION: True,
            },
        },
    )
    assert cancelled["status"] == "CLAIM_DIRECTION_MODEL_ACCESS_CANCELLED"
    assert cancelled["next_action"] == "NONE"
    assert not any(cancelled["permissions"].values())
    assert cancelled["delegated_state"]["release_cancelled"] is True
    assert (
        coordinator.cancel_research_task_claim_direction_model_access(
            task_id=task_id,
            cancellation={
                "researcher_id": "researcher-local-1",
                "cancellation_reason": "Cancel before any M4k attempt starts.",
                "confirmation": {
                    CLAIM_DIRECTION_ACCESS_CANCELLATION_CONFIRMATION: True,
                },
            },
        )
        == cancelled
    )


def test_m4k_r1_access_binds_subscription_host_profile_into_release(tmp_path: Path) -> None:
    task_id = "m4k-r1-access-approve"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    prepared = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    decision = _r1_decision(prepared)

    missing_confirmation = {
        **decision,
        "confirmations": dict(decision["confirmations"]),
    }
    missing_confirmation["confirmations"].pop(CLAIM_DIRECTION_SUBSCRIPTION_HOST_CONFIRMATIONS[0])
    before = coordinator._control.state(task_id)
    with pytest.raises(ResearchTaskCoordinatorActionError, match="every exact confirmation"):
        coordinator.decide_research_task_claim_direction_model_access(
            task_id=task_id,
            researcher_decision=missing_confirmation,
        )
    assert coordinator._control.state(task_id) == before

    approved = coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=decision,
    )
    delegated = approved["delegated_state"]
    access = delegated["decision"]
    release = delegated["execution_release"]
    review_executor = access["model_plan"]["ClaimDirectionBatchReview"][0]
    review_release_executor = release["stage_legs"]["ClaimDirectionBatchReview"][
        "authorized_executor_envelopes"
    ][0]

    assert access["host_runtime_contract_version"] == "0.1.0"
    assert access["subscription_host_soft_budget_acknowledged"] is True
    assert access["hard_pre_request_cost_cap_required"] is False
    assert release["host_runtime_contract_version"] == "0.1.0"
    assert (
        review_executor["host_runtime_profile_sha256"]
        == review_release_executor["host_runtime_profile_sha256"]
    )
    assert review_release_executor["hard_pre_request_cost_cap"] is False


def test_m4k_r1_review_preflight_fails_closed_then_binds_exact_launch_controls(
    tmp_path: Path,
) -> None:
    task_id = "m4k-r1-review-preflight"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    entry_ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    decision = _r1_decision(entry_ready)
    review_candidate = decision["model_plan"]["ClaimDirectionBatchReview"][0]
    profile = review_candidate["host_runtime_profile"]
    assert isinstance(profile, dict)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=decision,
    )
    proposal_prepared = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output=_valid_batch_proposal(proposal_prepared),
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "7" * 64),
    )
    review_executor = {
        "model_provider_label": "Anthropic",
        "model_name_label": "Claude Opus 5",
        "host_client_label": "Claude Code",
    }
    observation = {
        "observed_host_client_version": profile["host_client_version"],
        "observed_executable_name": profile["executable_name"],
        "observed_environment_controls": profile["environment_controls"],
        "observed_cli_controls": profile["cli_controls"],
        "host_session_label_sha256": "c" * 64,
        "checked_at_utc": "2026-08-30T12:00:00+00:00",
    }
    wrong_environment = dict(profile["environment_controls"])
    wrong_environment["MAX_STRUCTURED_OUTPUT_RETRIES"] = "1"
    drifted_observation = {
        **observation,
        "observed_environment_controls": wrong_environment,
    }
    before_state = coordinator._control.state(task_id)
    before_requests = list((tmp_path / task_id / "model_actions" / "requests").glob("*.json"))

    with pytest.raises(ResearchTaskCoordinatorActionError, match="do not match"):
        coordinator.prepare_research_task_claim_direction_review_action(
            task_id=task_id,
            executor_assertion=review_executor,
            host_runtime_observation=drifted_observation,
        )

    assert coordinator._control.state(task_id) == before_state
    assert list((tmp_path / task_id / "model_actions" / "requests").glob("*.json")) == (
        before_requests
    )

    prepared = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task_id,
        executor_assertion=review_executor,
        host_runtime_observation=observation,
    )

    assert prepared["schema_version"] == "0.6.0"
    assert prepared["model_action_request"]["schema_version"] == "0.6.0"
    assert prepared["attempt_authorization"]["schema_version"] == "0.2.0"
    assert prepared["host_runtime_profile"] == profile
    assert prepared["host_runtime_preflight"]["preflight_status"] == "PASS"
    assert prepared["launch_environment_controls"] == profile["environment_controls"]
    assert prepared["launch_cli_controls"] == profile["cli_controls"]
    assert prepared["hard_pre_request_cost_cap"] is False
    replayed = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task_id,
        executor_assertion=review_executor,
        host_runtime_observation=observation,
    )
    assert replayed["model_action_request"] == prepared["model_action_request"]
    assert replayed["attempt_authorization"] == prepared["attempt_authorization"]

    breached = coordinator.record_research_task_claim_direction_review_result(
        task_id=task_id,
        review_output=_valid_batch_review(prepared),
        host_assertion=_r1_review_host_assertion(profile),
        host_runtime_usage=_r1_review_usage(auxiliary_model=True),
    )
    assert breached["status"] == "CLAIM_DIRECTION_REVIEW_ATTEMPTS_EXHAUSTED"
    assert breached["rejected_attempt"]["failure_code"] == ("HOST_RUNTIME_ENVELOPE_BREACH")
    assert breached["rejected_attempt"]["schema_version"] == "0.2.0"
    assert breached["rejected_attempt"]["host_usage_report_status"] == "PERSISTED"
    assert (
        breached["rejected_attempt"]["claim_direction_host_usage_report_id"]
        == (breached["host_usage_report"]["claim_direction_host_usage_report_id"])
    )
    assert breached["rejected_attempt"]["host_runtime_usage_envelope_breaches"] == [
        "UNDERLYING_MODEL_CALL_LIMIT_EXCEEDED",
        "UNDECLARED_AUXILIARY_MODEL",
    ]
    assert breached["rejected_attempt"]["can_retry"] is False
    assert breached["host_usage_report"]["auxiliary_model_ids"] == ["claude-haiku-4-5"]
    assert breached["host_usage_report"]["usage_envelope_breaches"] == [
        "UNDERLYING_MODEL_CALL_LIMIT_EXCEEDED",
        "UNDECLARED_AUXILIARY_MODEL",
    ]
    assert breached["host_usage_report_artifact"]["artifact_type"] == (
        "claim_direction_host_usage_report"
    )
    assert breached["inner_writes"] == 0
    assert breached["receipt_created"] is False
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_scientific_review.json"))


def test_m4k_r1_review_adopts_only_single_declared_model_usage(tmp_path: Path) -> None:
    task_id = "m4k-r1-review-adoption"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    entry_ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    decision = _r1_decision(entry_ready)
    profile = decision["model_plan"]["ClaimDirectionBatchReview"][0]["host_runtime_profile"]
    assert isinstance(profile, dict)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=decision,
    )
    proposal_prepared = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output=_valid_batch_proposal(proposal_prepared),
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "7" * 64),
    )
    prepared = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task_id,
        executor_assertion={
            "model_provider_label": "Anthropic",
            "model_name_label": "Claude Opus 5",
            "host_client_label": "Claude Code",
        },
        host_runtime_observation={
            "observed_host_client_version": profile["host_client_version"],
            "observed_executable_name": profile["executable_name"],
            "observed_environment_controls": profile["environment_controls"],
            "observed_cli_controls": profile["cli_controls"],
            "host_session_label_sha256": "c" * 64,
            "checked_at_utc": "2026-08-30T12:00:00+00:00",
        },
    )
    review = _valid_batch_review(prepared)
    review["model_provenance"] = {
        "provider": "Anthropic",
        "model": "Claude Opus 5",
        "mode": "CLAUDE_CODE_HOST",
        "reasoning_effort": "high",
    }

    reviewed = coordinator.record_research_task_claim_direction_review_result(
        task_id=task_id,
        review_output=review,
        host_assertion=_r1_review_host_assertion(profile),
        host_runtime_usage=_r1_review_usage(),
    )

    assert reviewed["status"] == "CLAIM_DIRECTION_RESULT_DECISION_REQUIRED"
    result = reviewed["delegated_state"]["claim_direction_result_bundle"]
    assert result["host_runtime_controls_verified"] is True
    assert result["claim_direction_host_usage_report_id"].startswith(
        "claim_direction_host_usage_report_"
    )
    assert result["host_usage_report_artifact"]["artifact_type"] == (
        "claim_direction_host_usage_report"
    )
    assert result["review_host_assertion"] == _r1_review_host_assertion(profile)
    assert result["claim_direction_executed"] is True
    assert result["truth_assessed"] is False
    stored = coordinator._claim_direction_results.load(
        task_id=task_id,
        bundle_id=result["claim_direction_result_bundle_id"],
    )
    assert result["host_usage_report_artifact"] in stored.artifact_index["files"]


def test_m4k_access_rejects_without_release(tmp_path: Path) -> None:
    task_id = "m4k-access-reject"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    prepared = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    decision = _decision(prepared, "REJECT")

    rejected = coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=decision,
    )

    assert rejected["status"] == "CLAIM_DIRECTION_MODEL_ACCESS_REJECTED"
    assert rejected["next_action"] == "NONE"
    assert not any(rejected["permissions"].values())
    assert rejected["delegated_state"]["decision"]["total_release_cost_usd_ceiling"] == 0
    assert not (tmp_path / task_id / "claim_direction" / "execution_releases").exists()
    assert (
        coordinator.decide_research_task_claim_direction_model_access(
            task_id=task_id,
            researcher_decision=decision,
        )
        == rejected
    )


def test_m4k_two_invalid_proposals_bind_receipt_free_failure_terminal(
    tmp_path: Path,
) -> None:
    task_id = "m4k-proposal-exhausted"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    entry_ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=_decision(entry_ready, "APPROVE"),
    )
    coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output={"pairs": []},
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "5" * 64),
    )
    second = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    exhausted = coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output="truncated second output",
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "6" * 64),
    )
    assert exhausted["status"] == "CLAIM_DIRECTION_PROPOSAL_ATTEMPTS_EXHAUSTED"
    blocked = coordinator.record_research_task_claim_direction_attempt_failure(
        task_id=task_id,
        expected_control_revision=int(second["control_revision"]),
        expected_action_key_sha256=str(second["action_key_sha256"]),
        failure_report={
            "failure_class": "ATTEMPT_ENVELOPE_EXHAUSTED",
            "failure_reason": "Both authorized Proposal outputs failed whole-batch validation.",
            "confirmation": {key: True for key in CLAIM_DIRECTION_FAILURE_CONFIRMATIONS},
        },
    )
    assert blocked["status"] == "CLAIM_DIRECTION_ATTEMPT_HARD_BLOCKED"
    assert not any(blocked["permissions"].values())
    terminal = blocked["delegated_state"]["failure_terminal"]
    assert terminal["failure_class"] == "ATTEMPT_ENVELOPE_EXHAUSTED"
    assert len(terminal["rejected_attempt_index"]) == 2
    binding = coordinator._control.state(task_id).events[-1]
    assert binding.child_result_type == "claim_direction_attempt_failure_terminal"
    assert binding.model_action_receipt_artifact is None
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_proposal.json"))


def test_m4k_usage_breach_consumes_attempt_and_can_hard_block_without_retry(
    tmp_path: Path,
) -> None:
    task_id = "m4k-proposal-usage-breach"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    entry_ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=_decision(entry_ready, "APPROVE"),
    )
    prepared = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    assertion = _host_assertion("ClaimDirectionBatchProposal", "a" * 64)
    assertion.update(
        {
            "usage_disposition": "HOST_REPORTED",
            "input_tokens": 1,
            "output_tokens": 1,
            "cost_usd": "2.0",
        }
    )
    exhausted = coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output=_valid_batch_proposal(prepared),
        host_assertion=assertion,
    )
    rejection = exhausted["rejected_attempt"]
    assert exhausted["status"] == "CLAIM_DIRECTION_PROPOSAL_ATTEMPTS_EXHAUSTED"
    assert rejection["attempt_index"] == 1
    assert rejection["attempt_consumed"] is True
    assert rejection["usage_envelope_breaches"] == ["COST_CEILING_EXCEEDED"]
    assert rejection["can_retry"] is False
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_proposal.json"))

    blocked = coordinator.record_research_task_claim_direction_attempt_failure(
        task_id=task_id,
        expected_control_revision=int(prepared["control_revision"]),
        expected_action_key_sha256=str(prepared["action_key_sha256"]),
        failure_report={
            "failure_class": "ATTEMPT_ENVELOPE_EXHAUSTED",
            "failure_reason": "The first Host call exceeded its approved cost envelope.",
            "confirmation": {key: True for key in CLAIM_DIRECTION_FAILURE_CONFIRMATIONS},
        },
    )
    assert blocked["status"] == "CLAIM_DIRECTION_ATTEMPT_HARD_BLOCKED"
    assert len(blocked["delegated_state"]["failure_terminal"]["rejected_attempt_index"]) == 1


def test_m4k_same_session_review_hard_blocks_before_inner_review_write(
    tmp_path: Path,
) -> None:
    task_id = "m4k-review-same-session"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    entry_ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=_decision(entry_ready, "APPROVE"),
    )
    proposal_prepared = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output=_valid_batch_proposal(proposal_prepared),
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "7" * 64),
    )
    review_prepared = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    failed = coordinator.record_research_task_claim_direction_review_result(
        task_id=task_id,
        review_output=_valid_batch_review(review_prepared),
        host_assertion=_host_assertion("ClaimDirectionBatchReview", "7" * 64),
    )
    assert failed["status"] == "CLAIM_DIRECTION_REVIEW_ATTEMPTS_EXHAUSTED"
    assert failed["rejected_attempt"]["failure_code"] == "OUTPUT_ATTRIBUTION_LOST"
    assert failed["rejected_attempt"]["can_retry"] is False
    assert failed["inner_writes"] == 0
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_scientific_review.json"))
    blocked = coordinator.record_research_task_claim_direction_attempt_failure(
        task_id=task_id,
        expected_control_revision=int(review_prepared["control_revision"]),
        expected_action_key_sha256=str(review_prepared["action_key_sha256"]),
        failure_report={
            "failure_class": "OUTPUT_ATTRIBUTION_LOST",
            "failure_reason": "Review reused the Proposal Host session.",
            "confirmation": {key: True for key in CLAIM_DIRECTION_FAILURE_CONFIRMATIONS},
        },
    )
    assert blocked["status"] == "CLAIM_DIRECTION_ATTEMPT_HARD_BLOCKED"
    assert (
        blocked["delegated_state"]["failure_terminal"]["failure_class"] == "OUTPUT_ATTRIBUTION_LOST"
    )
    binding = coordinator._control.state(task_id).events[-1]
    assert binding.model_action_receipt_artifact is None


def test_m4k_proposal_rejects_whole_batch_then_adopts_exact_retry(tmp_path: Path) -> None:
    task_id = "m4k-proposal-retry"
    coordinator, _, _, _ = _accepted_m4j_source(tmp_path, task_id)
    entry_ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=_decision(entry_ready, "APPROVE"),
    )

    first = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    assert first["status"] == "CLAIM_DIRECTION_PROPOSAL_MODEL_RESULT_REQUIRED"
    assert first["model_action_request"]["schema_version"] == "0.5.0"
    assert first["attempt_authorization"]["attempt_index"] == 1
    assert first["prior_rejected_attempts"] == []
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_proposal.json"))

    invalid = coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output={"pairs": []},
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "1" * 64),
    )
    assert invalid["status"] == "CLAIM_DIRECTION_PROPOSAL_RETRY_AUTHORIZATION_REQUIRED"
    assert invalid["rejected_attempt"]["attempt_index"] == 1
    assert invalid["rejected_attempt"]["can_retry"] is True
    assert invalid["inner_writes"] == 0
    assert invalid["receipt_created"] is False
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_proposal.json"))

    second = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    assert second["attempt_authorization"]["attempt_index"] == 2
    assert second["model_action_request"] == first["model_action_request"]
    assert second["batch_request"] == first["batch_request"]
    assert len(second["prior_rejected_attempts"]) == 1
    assert (
        second["attempt_authorization"]["predecessor_rejected_attempt_id"]
        == invalid["rejected_attempt"]["claim_direction_rejected_attempt_id"]
    )

    proposal = _valid_batch_proposal(second)
    adopted = coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output=proposal,
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "2" * 64),
    )
    assert adopted["status"] == "READY_FOR_CLAIM_DIRECTION_BATCH_REVIEW"
    assert adopted["next_action"] == "EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW"
    assert adopted["permissions"]["control_execute_claim_direction_batch_review"]
    assert sum(adopted["permissions"].values()) == 1
    bundle = adopted["delegated_state"]["claim_direction_proposal_bundle"]
    assert bundle["successful_attempt_index"] == 2
    assert len(bundle["rejected_attempt_index"]) == 1
    assert len(bundle["inner_stage_index"]) == len(bundle["inner_direction_workflow_ids"])
    assert len(list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_proposal.json"))) == len(
        bundle["inner_direction_workflow_ids"]
    )
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_review.json"))
    assert adopted["delegated_state"]["claim_direction_executed"] is False
    assert adopted["delegated_state"]["can_enter_claim_ledger"] is False

    replay = coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output=proposal,
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "2" * 64),
    )
    assert replay == adopted

    first_review = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    assert first_review["status"] == "CLAIM_DIRECTION_REVIEW_MODEL_RESULT_REQUIRED"
    assert first_review["attempt_authorization"]["attempt_index"] == 1
    assert first_review["model_action_request"]["claim_direction_proposal_artifact"] is not None
    invalid_review = coordinator.record_research_task_claim_direction_review_result(
        task_id=task_id,
        review_output={"pairs": []},
        host_assertion=_host_assertion("ClaimDirectionBatchReview", "3" * 64),
    )
    assert invalid_review["status"] == "CLAIM_DIRECTION_REVIEW_RETRY_AUTHORIZATION_REQUIRED"
    assert invalid_review["inner_writes"] == 0
    assert invalid_review["receipt_created"] is False
    assert not list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_scientific_review.json"))

    second_review = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    assert second_review["attempt_authorization"]["attempt_index"] == 2
    assert second_review["model_action_request"] == first_review["model_action_request"]
    assert second_review["batch_request"] == first_review["batch_request"]
    review = _valid_batch_review(second_review)
    reviewed = coordinator.record_research_task_claim_direction_review_result(
        task_id=task_id,
        review_output=review,
        host_assertion=_host_assertion("ClaimDirectionBatchReview", "4" * 64),
    )
    assert reviewed["status"] == "CLAIM_DIRECTION_RESULT_DECISION_REQUIRED"
    assert reviewed["next_action"] == "DECIDE_CLAIM_DIRECTION_RESULT"
    assert reviewed["permissions"]["control_decide_claim_direction_result"]
    assert sum(reviewed["permissions"].values()) == 1
    result = reviewed["delegated_state"]["claim_direction_result_bundle"]
    assert result["successful_attempt_index"] == 2
    assert len(result["rejected_attempt_index"]) == 1
    assert len(result["pair_ordinal_index"]) == result["pair_count"]
    assert all("quantity_audit" in item for item in result["pair_ordinal_index"])
    assert all(
        {
            "quantity_audited_count",
            "quantity_complete_count",
            "quantity_limited_count",
        }.issubset(item)
        for item in result["per_claim_results"]
    )
    assert len(result["inner_terminal_index"]) == result["claim_count"]
    assert result["blocked_pair_index"] == []
    assert result["appraisal_eligible_claim_index"] == []
    assert reviewed["delegated_state"]["can_enter_claim_ledger"] is False
    assert (
        len(list(tmp_path.glob(f"{task_id}/workflows/*/claim_direction_scientific_review.json")))
        == result["claim_count"]
    )

    review_replay = coordinator.record_research_task_claim_direction_review_result(
        task_id=task_id,
        review_output=review,
        host_assertion=_host_assertion("ClaimDirectionBatchReview", "4" * 64),
    )
    assert review_replay == reviewed

    decision_input = {
        "action": "ACCEPT_NO_ELIGIBLE_OUTPUT",
        "accepted_for_appraisal_entry_preparation": [],
        "researcher_id": "researcher-local-1",
        "decision_reason": "The valid abstract-only batch has no directional successor.",
        "confirmations": {key: True for key in CLAIM_DIRECTION_RESULT_CONFIRMATIONS},
    }
    decided = coordinator.decide_research_task_claim_direction_result(
        task_id=task_id,
        researcher_decision=decision_input,
    )
    assert decided["status"] == "CLAIM_DIRECTION_RESULT_ACCEPTED_NO_ELIGIBLE_OUTPUT"
    assert decided["next_action"] == "NONE"
    assert not any(decided["permissions"].values())
    assert (
        decided["delegated_state"]["researcher_decision"]["action"] == "ACCEPT_NO_ELIGIBLE_OUTPUT"
    )
    assert decided["delegated_state"]["can_prepare_evidence_appraisal_entry"] is False
    assert (
        coordinator.decide_research_task_claim_direction_result(
            task_id=task_id,
            researcher_decision=decision_input,
        )
        == decided
    )


def test_m4k_mixed_result_indexes_eligibility_and_researcher_decisions(
    tmp_path: Path,
) -> None:
    task_id = "m4k-mixed-result"
    coordinator, _, _, _ = _accepted_m4j_source(
        tmp_path,
        task_id,
        accept_all_claims=True,
    )
    entry_ready = coordinator.prepare_research_task_claim_direction_entry(task_id=task_id)
    coordinator.decide_research_task_claim_direction_model_access(
        task_id=task_id,
        researcher_decision=_decision(entry_ready, "APPROVE"),
    )
    proposal_prepared = coordinator.prepare_research_task_claim_direction_proposal_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    proposal, markers = _mixed_batch_proposal(proposal_prepared)
    coordinator.record_research_task_claim_direction_proposal_result(
        task_id=task_id,
        proposal_output=proposal,
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", "b" * 64),
    )
    review_prepared = coordinator.prepare_research_task_claim_direction_review_action(
        task_id=task_id,
        executor_assertion=_executor_assertion(),
    )
    review = _mixed_batch_review(review_prepared, markers)
    reviewed = coordinator.record_research_task_claim_direction_review_result(
        task_id=task_id,
        review_output=review,
        host_assertion=_host_assertion("ClaimDirectionBatchReview", "c" * 64),
    )
    result = reviewed["delegated_state"]["claim_direction_result_bundle"]
    assert reviewed["status"] == "CLAIM_DIRECTION_RESULT_DECISION_REQUIRED"
    assert result["override_pair_index"] == [
        {
            "pair_ordinal": markers["override_pair_ordinal"],
            "claim_id": markers["override_claim_id"],
            "pmid": review["pairs"][int(markers["override_pair_ordinal"]) - 1]["pmid"],
            "proposed_direction": "DOES_NOT_ADDRESS",
            "final_direction": "SUPPORTS",
        }
    ]
    assert result["blocked_pair_index"] == [
        {
            "pair_ordinal": markers["blocked_pair_ordinal"],
            "claim_id": markers["blocked_claim_id"],
            "pmid": review["pairs"][int(markers["blocked_pair_ordinal"]) - 1]["pmid"],
        }
    ]
    eligible = [item["claim_id"] for item in result["appraisal_eligible_claim_index"]]
    assert eligible == [markers["support_claim_id"], markers["override_claim_id"]]
    assert markers["blocked_claim_id"] not in eligible
    assert all(
        sum(item["direction_counts"].values()) + item["blocked_count"] == result["record_count"]
        for item in result["per_claim_results"]
    )
    assert (
        sum(item["pair_count"] for item in result["record_position_distribution"])
        == result["pair_count"]
    )
    assert (
        sum(item["pair_count"] for item in result["ordinal_quartile_distribution"])
        == result["pair_count"]
    )

    state = coordinator._control.state(task_id)
    result_binding = coordinator._bindings_by_action(state)[
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
    ]
    stored_result = coordinator._claim_direction_results.load(
        task_id=task_id,
        bundle_id=str(result_binding.child_result_id),
    )
    rejected_preview = build_claim_direction_result_researcher_decision(
        result_bundle=stored_result,
        action="REJECT",
        accepted_for_appraisal_entry_preparation=[],
        researcher_id="researcher-local-1",
        decision_reason="Rejecting this exact result would retain no Appraisal candidates.",
        confirmations={key: True for key in CLAIM_DIRECTION_RESULT_CONFIRMATIONS},
        decided_at_utc="2026-08-14T12:00:00+00:00",
    )
    assert rejected_preview["action"] == "REJECT"
    assert rejected_preview["can_prepare_evidence_appraisal_entry"] is False
    common = {
        "researcher_id": "researcher-local-1",
        "decision_reason": "Review the exact mixed-direction result boundary.",
        "confirmations": {key: True for key in CLAIM_DIRECTION_RESULT_CONFIRMATIONS},
    }
    with pytest.raises(ResearchTaskCoordinatorActionError, match="ordered nonempty subset"):
        coordinator.decide_research_task_claim_direction_result(
            task_id=task_id,
            researcher_decision={
                **common,
                "action": "ACCEPT",
                "accepted_for_appraisal_entry_preparation": list(reversed(eligible)),
            },
        )
    with pytest.raises(ResearchTaskCoordinatorActionError, match="ordered nonempty subset"):
        coordinator.decide_research_task_claim_direction_result(
            task_id=task_id,
            researcher_decision={
                **common,
                "action": "ACCEPT",
                "accepted_for_appraisal_entry_preparation": [markers["blocked_claim_id"]],
            },
        )
    with pytest.raises(ResearchTaskCoordinatorActionError, match="cannot retain claims"):
        coordinator.decide_research_task_claim_direction_result(
            task_id=task_id,
            researcher_decision={
                **common,
                "action": "REJECT",
                "accepted_for_appraisal_entry_preparation": eligible,
            },
        )

    accepted = coordinator.decide_research_task_claim_direction_result(
        task_id=task_id,
        researcher_decision={
            **common,
            "action": "ACCEPT",
            "accepted_for_appraisal_entry_preparation": eligible,
        },
    )
    assert accepted["status"] == "CLAIM_DIRECTION_RESULT_ACCEPTED"
    assert not any(accepted["permissions"].values())
    assert accepted["delegated_state"]["can_prepare_evidence_appraisal_entry"] is True
    assert (
        accepted["delegated_state"]["researcher_decision"][
            "accepted_for_appraisal_entry_preparation"
        ]
        == eligible
    )


def test_m4k_small_batch_quartiles_do_not_drop_pairs() -> None:
    assert [_ordinal_quartile(ordinal, 2) for ordinal in (1, 2)] == [1, 2]
    assert [_ordinal_quartile(ordinal, 3) for ordinal in (1, 2, 3)] == [1, 2, 3]


def test_m4k_access_tools_are_exposed() -> None:
    from pca_research_agent import mcp_server

    assert {
        "decide_research_task_claim_direction_model_access",
        "cancel_research_task_claim_direction_model_access",
        "prepare_research_task_claim_direction_proposal_action",
        "record_research_task_claim_direction_proposal_result",
        "prepare_research_task_claim_direction_review_action",
        "record_research_task_claim_direction_review_result",
        "decide_research_task_claim_direction_result",
        "record_research_task_claim_direction_attempt_failure",
    } <= set(mcp_server.mcp._tool_manager._tools)
