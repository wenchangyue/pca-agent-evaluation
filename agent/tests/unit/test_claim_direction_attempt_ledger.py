from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator.model_handoff import ResearchTaskModelActionStore
from pca_research_agent.evidence.managed_claim_direction_attempts import (
    ClaimDirectionAttemptError,
    ClaimDirectionAttemptStore,
    build_claim_direction_attempt_authorization,
)
from tests.unit.test_claim_direction_model_handoff import _r1_review_contract, _request


def _host_assertion(
    stage_name: str,
    *,
    cost: str = "0.5",
    model_name: str = "GPT-5.6",
) -> dict[str, object]:
    return {
        "stage_name": stage_name,
        "host_tool_name": "codex_host",
        "host_bridge_contract_version": "0.5.0",
        "model_provider_label": "OpenAI",
        "model_name_label": model_name,
        "host_client_label": "Codex",
        "host_session_label_sha256": "c" * 64,
        "usage_disposition": "HOST_REPORTED",
        "input_tokens": 8_000,
        "output_tokens": 12_000,
        "cost_usd": cost,
    }


def _stage_root(root: Path):
    request = _request(root, review=False)
    request_store = ResearchTaskModelActionStore(root)
    request_artifact = request_store.persist_request(request)
    attempt_store = ClaimDirectionAttemptStore(root)
    first = build_claim_direction_attempt_authorization(
        request=request,
        request_artifact=request_artifact,
        attempt_index=1,
        predecessor_rejection=None,
    )
    first_bundle = attempt_store.persist_authorization(
        authorization=first,
        request=request,
        request_artifact=request_artifact,
        predecessor_rejection=None,
    )
    return request, request_artifact, attempt_store, first_bundle


def test_attempt_ledger_allows_exactly_two_serial_rejected_attempts(tmp_path: Path) -> None:
    request, request_artifact, store, first = _stage_root(tmp_path)
    first_rejection = store.persist_rejection(
        authorization_bundle=first,
        model_output={"truncated": True},
        host_assertion=_host_assertion("ClaimDirectionBatchProposal"),
        failure_code="OUTPUT_TRUNCATED",
        failure_reason="The structured output ended before all pair rows were returned.",
        recorded_at_utc="2026-08-14T12:00:00+00:00",
    )
    assert first_rejection.rejection["attempt_index"] == 1
    assert first_rejection.rejection["can_retry"] is True
    assert first_rejection.rejection["attempts_remaining"] == 1
    assert first_rejection.rejection["inner_writes"] == 0
    assert first_rejection.rejection["receipt_created"] is False
    assert (
        store.load_authorization(
            request=request,
            request_artifact=request_artifact,
            attempt_index=1,
            predecessor_rejection=None,
        )
        == first
    )
    assert store.load_rejection(authorization_bundle=first) == first_rejection

    second = build_claim_direction_attempt_authorization(
        request=request,
        request_artifact=request_artifact,
        attempt_index=2,
        predecessor_rejection=first_rejection,
    )
    second_bundle = store.persist_authorization(
        authorization=second,
        request=request,
        request_artifact=request_artifact,
        predecessor_rejection=first_rejection,
    )
    assert second_bundle.authorization["attempt_index"] == 2
    assert (
        second_bundle.authorization["predecessor_rejected_attempt_id"]
        == (first_rejection.rejection["claim_direction_rejected_attempt_id"])
    )
    second_rejection = store.persist_rejection(
        authorization_bundle=second_bundle,
        model_output="truncated raw text",
        host_assertion=_host_assertion("ClaimDirectionBatchProposal"),
        failure_code="OUTPUT_TRUNCATED",
        failure_reason="The second structured output was also truncated.",
        recorded_at_utc="2026-08-14T12:01:00+00:00",
    )
    assert second_rejection.rejection["attempt_index"] == 2
    assert second_rejection.rejection["can_retry"] is False
    assert second_rejection.rejection["attempts_remaining"] == 0
    assert store.load_rejection(authorization_bundle=second_bundle) == second_rejection

    with pytest.raises(ClaimDirectionAttemptError, match="index must be 1 or 2"):
        build_claim_direction_attempt_authorization(
            request=request,
            request_artifact=request_artifact,
            attempt_index=3,
            predecessor_rejection=second_rejection,
        )


def test_attempt_ledger_blocks_retry_after_usage_envelope_breach(tmp_path: Path) -> None:
    _, _, store, first = _stage_root(tmp_path)
    rejection = store.persist_rejection(
        authorization_bundle=first,
        model_output={"pairs": []},
        host_assertion=_host_assertion("ClaimDirectionBatchProposal", cost="2.0"),
        failure_code="OUTPUT_SCHEMA_INVALID",
        failure_reason="The output omitted every required pair.",
        recorded_at_utc="2026-08-14T12:00:00+00:00",
    )

    assert rejection.rejection["usage_envelope_breaches"] == ["COST_CEILING_EXCEEDED"]
    assert rejection.rejection["can_retry"] is False
    assert rejection.rejection["attempts_remaining"] == 0


def test_attempt_ledger_records_misattributed_executor(
    tmp_path: Path,
) -> None:
    _, _, store, first = _stage_root(tmp_path)
    rejection = store.persist_rejection(
        authorization_bundle=first,
        model_output={"pairs": []},
        host_assertion=_host_assertion(
            "ClaimDirectionBatchProposal",
            model_name="Unapproved Model",
        ),
        failure_code="OUTPUT_ATTRIBUTION_LOST",
        failure_reason="The observed executor differs from the authorized executor.",
        recorded_at_utc="2026-08-14T12:00:00+00:00",
    )

    assert rejection.rejection["attempt_consumed"] is True
    assert rejection.rejection["can_retry"] is False
    assert (
        rejection.rejection["observed_model_executor_identity_sha256"]
        != rejection.rejection["model_executor_identity_sha256"]
    )


def test_attempt_ledger_allows_an_unprepared_retry_tail(tmp_path: Path) -> None:
    request, request_artifact, store, first = _stage_root(tmp_path)
    rejection = store.persist_rejection(
        authorization_bundle=first,
        model_output={"pairs": []},
        host_assertion=_host_assertion("ClaimDirectionBatchProposal"),
        failure_code="OUTPUT_SCHEMA_INVALID",
        failure_reason="The first output is invalid and the operator elects to stop.",
        recorded_at_utc="2026-08-14T12:00:00+00:00",
    )
    assert rejection.rejection["can_retry"] is True
    assert (
        store.load_authorization_if_present(
            request=request,
            request_artifact=request_artifact,
            attempt_index=2,
            predecessor_rejection=rejection,
        )
        is None
    )


def test_r1_rejection_marks_missing_usage_report_explicitly(tmp_path: Path) -> None:
    executor, profile, preflight = _r1_review_contract()
    request = _request(
        tmp_path,
        review=True,
        executor_identity=executor,
        approved_executor_identity=executor,
        host_runtime_profile=profile,
        host_runtime_preflight=preflight,
    )
    request_store = ResearchTaskModelActionStore(tmp_path)
    request_artifact = request_store.persist_request(request)
    store = ClaimDirectionAttemptStore(tmp_path)
    authorization = build_claim_direction_attempt_authorization(
        request=request,
        request_artifact=request_artifact,
        attempt_index=1,
        predecessor_rejection=None,
    )
    bundle = store.persist_authorization(
        authorization=authorization,
        request=request,
        request_artifact=request_artifact,
        predecessor_rejection=None,
    )
    rejection = store.persist_rejection(
        authorization_bundle=bundle,
        model_output="Host returned output without auditable per-model usage.",
        host_assertion={
            "stage_name": "ClaimDirectionBatchReview",
            "host_tool_name": "claude_code",
            "host_bridge_contract_version": "0.6.0",
            "model_provider_label": "Anthropic",
            "model_name_label": "Claude Opus 5",
            "host_client_label": "Claude Code",
            "host_session_label_sha256": "c" * 64,
            "usage_disposition": "UNAVAILABLE",
            "input_tokens": None,
            "output_tokens": None,
            "cost_usd": None,
        },
        failure_code="HOST_RUNTIME_ENVELOPE_BREACH",
        failure_reason="The Host usage report is missing.",
        recorded_at_utc="2026-08-30T12:05:00+00:00",
    )

    assert rejection.rejection["schema_version"] == "0.2.0"
    assert rejection.rejection["host_usage_report_status"] == "MISSING_OR_INVALID"
    assert rejection.rejection["claim_direction_host_usage_report_id"] is None
    assert rejection.rejection["host_usage_report_artifact"] is None
    assert rejection.rejection["host_runtime_usage_envelope_breaches"] == []
    assert rejection.rejection["can_retry"] is False
