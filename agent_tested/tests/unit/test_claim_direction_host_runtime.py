from __future__ import annotations

import copy

import pytest

from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    ClaimDirectionHostRuntimeError,
    build_claim_direction_host_runtime_preflight,
    build_claim_direction_host_usage_report,
    build_claude_code_host_runtime_profile,
    validate_claim_direction_host_runtime_preflight,
    validate_claim_direction_host_usage_report,
    validate_claude_code_host_runtime_profile,
)


def _profile() -> dict[str, object]:
    return build_claude_code_host_runtime_profile(
        host_client_version="2.1.232",
        model_provider_label="Anthropic",
        model_name_label="Claude Opus 5",
        allowed_canonical_model_ids=["claude-opus-5"],
        requested_max_output_tokens=20_000,
        output_schema_profile="managed_claim_direction_batch_review_compatible_v1",
        schema_adapter_version="0.1.0",
        host_session_budget_stop_usd="0.90",
        reasoning_effort="high",
        max_thinking_tokens=4_000,
    )


def _preflight(profile: dict[str, object]) -> dict[str, object]:
    return build_claim_direction_host_runtime_preflight(
        task_id="m4k-r1-runtime",
        stage_name="ClaimDirectionBatchReview",
        action_type="EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW",
        context_payload_sha256="a" * 64,
        model_executor_identity_sha256="b" * 64,
        profile=profile,
        observed_host_client_version="2.1.232",
        observed_executable_name="claude",
        observed_environment_controls=profile["environment_controls"],
        observed_cli_controls=profile["cli_controls"],
        host_session_label_sha256="c" * 64,
        checked_at_utc="2026-08-30T12:00:00+00:00",
    )


def _model_usage(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "canonical_model_id": "claude-opus-5",
        "provider_label": "Anthropic",
        "input_tokens": 2,
        "cache_creation_input_tokens": 10_000,
        "cache_read_input_tokens": 5_000,
        "output_tokens": 8_000,
        "cost_usd": "0.50",
        "call_count": 1,
    }
    value.update(overrides)
    return value


def _usage_report(
    profile: dict[str, object],
    preflight: dict[str, object],
    *,
    usage: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    return build_claim_direction_host_usage_report(
        task_id="m4k-r1-runtime",
        stage_name="ClaimDirectionBatchReview",
        claim_direction_attempt_authorization_id=(
            "claim_direction_attempt_authorization_0123456789abcdef"
        ),
        authorization_sha256="d" * 64,
        attempt_token_sha256="e" * 64,
        profile=profile,
        preflight=preflight,
        terminal_reason="completed",
        structured_output_present=True,
        per_model_usage=usage or [_model_usage()],
        recorded_at_utc="2026-08-30T12:05:00+00:00",
    )


def test_profile_and_preflight_are_deterministic_and_fail_before_side_effect() -> None:
    profile = _profile()
    assert profile == _profile()
    assert profile["hard_pre_request_cost_cap"] is False
    assert profile["structured_output_retry_count"] == 0
    assert profile["environment_controls"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "20000"
    validate_claude_code_host_runtime_profile(profile)

    preflight = _preflight(profile)
    assert preflight["side_effects_started"] is False
    assert preflight["attempt_authorization_eligible"] is True
    validate_claim_direction_host_runtime_preflight(preflight, profile=profile)

    wrong_environment = dict(profile["environment_controls"])
    wrong_environment["MAX_STRUCTURED_OUTPUT_RETRIES"] = "1"
    with pytest.raises(ClaimDirectionHostRuntimeError, match="do not match"):
        build_claim_direction_host_runtime_preflight(
            task_id="m4k-r1-runtime",
            stage_name="ClaimDirectionBatchReview",
            action_type="EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW",
            context_payload_sha256="a" * 64,
            model_executor_identity_sha256="b" * 64,
            profile=profile,
            observed_host_client_version="2.1.232",
            observed_executable_name="claude",
            observed_environment_controls=wrong_environment,
            observed_cli_controls=profile["cli_controls"],
            host_session_label_sha256="c" * 64,
            checked_at_utc="2026-08-30T12:00:00+00:00",
        )


def test_usage_report_counts_cache_and_accepts_only_declared_single_model() -> None:
    profile = _profile()
    preflight = _preflight(profile)
    report = _usage_report(profile, preflight)

    assert report["total_input_tokens_including_cache"] == 15_002
    assert report["total_output_tokens"] == 8_000
    assert report["total_underlying_model_calls"] == 1
    assert report["total_cost_usd"] == "0.5"
    assert report["auxiliary_model_ids"] == []
    assert report["usage_envelope_breaches"] == []
    assert report["adoption_eligible"] is True
    validate_claim_direction_host_usage_report(
        report,
        profile=profile,
        preflight=preflight,
    )


def test_usage_report_rejects_auxiliary_call_output_and_soft_budget_overshoot() -> None:
    profile = _profile()
    preflight = _preflight(profile)
    usage = [
        _model_usage(output_tokens=21_000, cost_usd="1.10"),
        _model_usage(
            canonical_model_id="claude-haiku-4-5",
            input_tokens=100,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            output_tokens=10,
            cost_usd="0.01",
        ),
    ]
    report = _usage_report(profile, preflight, usage=usage)

    assert report["auxiliary_model_ids"] == ["claude-haiku-4-5"]
    assert report["usage_envelope_breaches"] == [
        "UNDERLYING_MODEL_CALL_LIMIT_EXCEEDED",
        "UNDECLARED_AUXILIARY_MODEL",
        "OUTPUT_TOKEN_CEILING_EXCEEDED",
        "SOFT_BUDGET_STOP_EXCEEDED",
    ]
    assert report["adoption_eligible"] is False


def test_usage_report_requires_declared_model_and_matching_provider() -> None:
    profile = _profile()
    preflight = _preflight(profile)
    missing = _usage_report(
        profile,
        preflight,
        usage=[_model_usage(canonical_model_id="claude-haiku-4-5")],
    )
    wrong_provider = _usage_report(
        profile,
        preflight,
        usage=[_model_usage(provider_label="Not Anthropic")],
    )

    assert missing["usage_envelope_breaches"] == [
        "DECLARED_MODEL_MISSING",
        "UNDECLARED_AUXILIARY_MODEL",
    ]
    assert wrong_provider["usage_envelope_breaches"] == ["MODEL_PROVIDER_LABEL_MISMATCH"]
    assert missing["adoption_eligible"] is False
    assert wrong_provider["adoption_eligible"] is False


def test_hash_validation_rejects_tampered_contracts() -> None:
    profile = _profile()
    preflight = _preflight(profile)
    report = _usage_report(profile, preflight)

    changed_profile = copy.deepcopy(profile)
    changed_profile["environment_controls"]["MAX_STRUCTURED_OUTPUT_RETRIES"] = "1"
    with pytest.raises(ClaimDirectionHostRuntimeError):
        validate_claude_code_host_runtime_profile(changed_profile)

    changed_preflight = copy.deepcopy(preflight)
    changed_preflight["host_session_label_sha256"] = "f" * 64
    with pytest.raises(ClaimDirectionHostRuntimeError, match="drifted"):
        validate_claim_direction_host_runtime_preflight(
            changed_preflight,
            profile=profile,
        )

    changed_report = copy.deepcopy(report)
    changed_report["total_output_tokens"] = 1
    with pytest.raises(ClaimDirectionHostRuntimeError, match="drifted"):
        validate_claim_direction_host_usage_report(
            changed_report,
            profile=profile,
            preflight=preflight,
        )
