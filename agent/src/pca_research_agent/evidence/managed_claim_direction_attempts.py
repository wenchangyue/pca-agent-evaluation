"""Single-use attempt authorization and rejected-output audit for M4k."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.coordinator.models import ControlAction
from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    ClaimDirectionHostRuntimeError,
    validate_claim_direction_host_runtime_preflight,
    validate_claim_direction_host_usage_report,
    validate_claude_code_host_runtime_profile,
)
from pca_research_agent.evidence.relevance_proposal_bundle import (
    RelevanceProposalBundleError,
    normalize_relevance_host_assertion,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

CLAIM_DIRECTION_ATTEMPT_FAILURE_CODES = (
    "OUTPUT_SCHEMA_INVALID",
    "OUTPUT_TRUNCATED",
    "OUTPUT_SCIENTIFIC_VALIDATION_FAILED",
    "OUTPUT_ATTRIBUTION_LOST",
    "HOST_RUNTIME_ENVELOPE_BREACH",
    "CONFLICTING_BYTES",
)

_STAGE_BY_ACTION = {
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL.value: ("ClaimDirectionBatchProposal"),
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value: "ClaimDirectionBatchReview",
}
_RECOVERABLE_FAILURES = {
    "OUTPUT_SCHEMA_INVALID",
    "OUTPUT_TRUNCATED",
    "OUTPUT_SCIENTIFIC_VALIDATION_FAILED",
}
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ATTEMPT_ID = re.compile(r"^claim_direction_attempt_[0-9a-f]{16}$")
_AUTH_ID = re.compile(r"^claim_direction_attempt_authorization_[0-9a-f]{16}$")
_REJECTION_ID = re.compile(r"^claim_direction_rejected_attempt_[0-9a-f]{16}$")
_USAGE_REPORT_ID = re.compile(r"^claim_direction_host_usage_report_[0-9a-f]{16}$")


class ClaimDirectionAttemptError(RuntimeError):
    """Raised when an M4k attempt authorization or rejection cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ClaimDirectionAttemptAuthorizationBundle:
    authorization: dict[str, Any]
    authorization_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ClaimDirectionRejectedAttemptBundle:
    rejection: dict[str, Any]
    rejection_artifact: dict[str, Any]
    output_artifact: dict[str, Any]


def build_claim_direction_attempt_authorization(
    *,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    attempt_index: int,
    predecessor_rejection: ClaimDirectionRejectedAttemptBundle | None,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Build one deterministic single-use token under a fixed stage-root request."""

    value = dict(request)
    _validate_request_shape(value, request_artifact=request_artifact)
    if isinstance(attempt_index, bool) or attempt_index not in {1, 2}:
        raise ClaimDirectionAttemptError("Claim Direction attempt index must be 1 or 2")
    predecessor_id: str | None = None
    predecessor_artifact: dict[str, Any] | None = None
    if attempt_index == 1:
        if predecessor_rejection is not None:
            raise ClaimDirectionAttemptError("First attempt cannot have a rejected predecessor")
    else:
        if predecessor_rejection is None:
            raise ClaimDirectionAttemptError("Second attempt requires the first rejected attempt")
        rejection = predecessor_rejection.rejection
        if (
            rejection.get("task_id") != value["task_id"]
            or rejection.get("claim_direction_attempt_id") != value["claim_direction_attempt_id"]
            or rejection.get("model_action_request_id") != value["model_action_request_id"]
            or rejection.get("attempt_index") != 1
            or rejection.get("can_retry") is not True
            or rejection.get("attempts_remaining") != 1
        ):
            raise ClaimDirectionAttemptError(
                "Second attempt predecessor is not an exact retry authority"
            )
        predecessor_id = str(rejection["claim_direction_rejected_attempt_id"])
        predecessor_artifact = dict(predecessor_rejection.rejection_artifact)
    is_r1 = value["schema_version"] == "0.6.0"
    runtime_identity = (
        {
            "host_runtime_profile_sha256": value["host_runtime_profile_sha256"],
            "host_runtime_preflight_sha256": value["host_runtime_preflight_sha256"],
            "claim_direction_host_runtime_profile_id": value["host_runtime_profile"][
                "claim_direction_host_runtime_profile_id"
            ],
            "claim_direction_host_runtime_preflight_id": value["host_runtime_preflight"][
                "claim_direction_host_runtime_preflight_id"
            ],
            "cost_control_semantics": value["cost_control_semantics"],
            "host_session_budget_stop_usd": value["host_session_budget_stop_usd"],
            "hard_pre_request_cost_cap": False,
        }
        if is_r1
        else {}
    )
    identity = {
        "task_id": value["task_id"],
        "control_session_id": value["control_session_id"],
        "action_type": value["action_type"],
        "stage_name": _STAGE_BY_ACTION[value["action_type"]],
        "claim_direction_attempt_id": value["claim_direction_attempt_id"],
        "claim_direction_entry_id": value["claim_direction_entry_id"],
        "claim_direction_access_decision_id": value["claim_direction_access_decision_id"],
        "claim_direction_execution_release_sha256": value[
            "claim_direction_execution_release_sha256"
        ],
        "batch_digest": value["batch_digest"],
        "model_action_request_id": value["model_action_request_id"],
        "model_action_request_artifact": dict(request_artifact),
        "model_executor_identity_sha256": value["model_executor_identity_sha256"],
        "attempt_index": attempt_index,
        "maximum_attempts": 2,
        "predecessor_rejected_attempt_id": predecessor_id,
        "predecessor_rejected_attempt_artifact": predecessor_artifact,
        "context_payload_sha256": value["context_payload_sha256"],
        "context_payload_byte_size": value["context_payload_byte_size"],
        "context_payload_input_tokens": value["context_payload_input_tokens"],
        "executor_input_token_ceiling": value["executor_input_token_ceiling"],
        "executor_max_output_tokens": value["executor_max_output_tokens"],
        "requested_max_output_tokens": value["requested_max_output_tokens"],
        "output_tokenizer_id": value["output_tokenizer_id"],
        "output_tokenizer_version": value["output_tokenizer_version"],
        "tokenizer_descriptor_sha256": value["tokenizer_descriptor_sha256"],
        "per_attempt_cost_usd_ceiling": value["per_attempt_cost_usd_ceiling"],
        **runtime_identity,
        "release_stage_leg_sha256": value["release_stage_leg_sha256"],
        "single_use": True,
        "attempts_strictly_serial": True,
        "authorization_status": "AUTHORIZED_FOR_ONE_HOST_SIDE_EFFECT",
        "receipt_created": False,
        "inner_writes": 0,
    }
    token = _sha(identity)
    base = {**identity, "attempt_token_sha256": token}
    authorization_id = f"claim_direction_attempt_authorization_{_sha(base)[:16]}"
    body = {
        "schema_version": "0.2.0" if is_r1 else "0.1.0",
        "claim_direction_attempt_authorization_id": authorization_id,
        **base,
    }
    authorization = {**body, "authorization_sha256": _sha(body)}
    if not _skip_validation:
        validate_claim_direction_attempt_authorization(
            authorization,
            request=value,
            request_artifact=request_artifact,
            predecessor_rejection=predecessor_rejection,
        )
    return authorization


def validate_claim_direction_attempt_authorization(
    authorization: Mapping[str, Any],
    *,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    predecessor_rejection: ClaimDirectionRejectedAttemptBundle | None,
) -> None:
    value = dict(authorization)
    _validate_schema(value, "claim_direction_attempt_authorization.schema.json")
    rebuilt = build_claim_direction_attempt_authorization(
        request=request,
        request_artifact=request_artifact,
        attempt_index=int(value.get("attempt_index", 0)),
        predecessor_rejection=predecessor_rejection,
        _skip_validation=True,
    )
    if value != rebuilt:
        raise ClaimDirectionAttemptError("Claim Direction attempt authorization drifted")


def build_claim_direction_rejected_attempt(
    *,
    authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
    output_artifact: Mapping[str, Any],
    output_kind: str,
    host_assertion: Mapping[str, Any],
    failure_code: str,
    failure_reason: str,
    recorded_at_utc: str,
    host_usage_report_binding: Mapping[str, Any] | None = None,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Record one consumed but invalid Host output without a success receipt."""

    authorization = authorization_bundle.authorization
    _validate_schema(authorization, "claim_direction_attempt_authorization.schema.json")
    if output_kind not in {"JSON_OBJECT", "RAW_TEXT"}:
        raise ClaimDirectionAttemptError("Rejected Claim Direction output kind is invalid")
    if output_artifact.get("artifact_type") != "claim_direction_rejected_raw_output":
        raise ClaimDirectionAttemptError("Rejected Claim Direction output Artifact is invalid")
    if failure_code not in CLAIM_DIRECTION_ATTEMPT_FAILURE_CODES:
        raise ClaimDirectionAttemptError("Rejected Claim Direction failure code is unsupported")
    reason = " ".join(failure_reason.split())
    if not reason or len(reason) > 2_000:
        raise ClaimDirectionAttemptError("Rejected Claim Direction failure reason is invalid")
    _utc(recorded_at_utc)
    try:
        assertion = normalize_relevance_host_assertion(
            host_assertion,
            expected_stage_name=str(authorization["stage_name"]),
        )
    except RelevanceProposalBundleError as error:
        raise ClaimDirectionAttemptError(str(error)) from error
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    if (
        executor != authorization["model_executor_identity_sha256"]
        and failure_code != "OUTPUT_ATTRIBUTION_LOST"
    ):
        raise ClaimDirectionAttemptError(
            "Rejected Claim Direction output executor differs from authorization"
        )
    breaches = _usage_breaches(authorization, assertion)
    recoverable = failure_code in _RECOVERABLE_FAILURES and not breaches
    attempt_index = int(authorization["attempt_index"])
    can_retry = recoverable and attempt_index < int(authorization["maximum_attempts"])
    is_r1 = authorization["schema_version"] == "0.2.0"
    runtime_identity: dict[str, Any] = {}
    if is_r1:
        report_binding = (
            dict(host_usage_report_binding) if host_usage_report_binding is not None else None
        )
        if report_binding is not None and (
            set(report_binding)
            != {
                "claim_direction_host_usage_report_id",
                "host_usage_report_sha256",
                "host_usage_report_artifact",
                "usage_envelope_breaches",
            }
            or report_binding["host_usage_report_artifact"].get("artifact_type")
            != "claim_direction_host_usage_report"
        ):
            raise ClaimDirectionAttemptError(
                "Rejected Claim Direction Host usage binding is invalid"
            )
        runtime_identity = {
            "host_runtime_profile_sha256": authorization["host_runtime_profile_sha256"],
            "host_runtime_preflight_sha256": authorization["host_runtime_preflight_sha256"],
            "host_usage_report_status": (
                "PERSISTED" if report_binding is not None else "MISSING_OR_INVALID"
            ),
            "claim_direction_host_usage_report_id": (
                report_binding["claim_direction_host_usage_report_id"]
                if report_binding is not None
                else None
            ),
            "host_usage_report_sha256": (
                report_binding["host_usage_report_sha256"] if report_binding is not None else None
            ),
            "host_usage_report_artifact": (
                report_binding["host_usage_report_artifact"] if report_binding is not None else None
            ),
            "host_runtime_usage_envelope_breaches": (
                report_binding["usage_envelope_breaches"] if report_binding is not None else []
            ),
        }
    identity = {
        "task_id": authorization["task_id"],
        "control_session_id": authorization["control_session_id"],
        "action_type": authorization["action_type"],
        "stage_name": authorization["stage_name"],
        "claim_direction_attempt_id": authorization["claim_direction_attempt_id"],
        "claim_direction_attempt_authorization_id": authorization[
            "claim_direction_attempt_authorization_id"
        ],
        "claim_direction_attempt_authorization_artifact": dict(
            authorization_bundle.authorization_artifact
        ),
        "attempt_index": attempt_index,
        "model_action_request_id": authorization["model_action_request_id"],
        "model_executor_identity_sha256": authorization["model_executor_identity_sha256"],
        "observed_model_executor_identity_sha256": executor,
        "attempt_token_sha256": authorization["attempt_token_sha256"],
        "output_kind": output_kind,
        "output_artifact": dict(output_artifact),
        "output_sha256": output_artifact["sha256"],
        "output_byte_size": output_artifact["byte_size"],
        "host_assertion": assertion,
        **runtime_identity,
        "failure_code": failure_code,
        "failure_reason": reason,
        "usage_envelope_breaches": breaches,
        "attempt_consumed": True,
        "outer_validation_passed": False,
        "inner_writes": 0,
        "receipt_created": False,
        "can_retry": can_retry,
        "attempts_remaining": 1 if can_retry else 0,
    }
    rejection_id = f"claim_direction_rejected_attempt_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.2.0" if is_r1 else "0.1.0",
        "claim_direction_rejected_attempt_id": rejection_id,
        **identity,
        "recorded_at_utc": recorded_at_utc,
    }
    rejection = {**body, "rejection_sha256": _sha(body)}
    if not _skip_validation:
        validate_claim_direction_rejected_attempt(
            rejection,
            authorization_bundle=authorization_bundle,
            output_artifact=output_artifact,
        )
    return rejection


def validate_claim_direction_successful_attempt_host_assertion(
    *,
    authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
    host_assertion: Mapping[str, Any],
) -> dict[str, Any]:
    """Require exact executor attribution and an in-envelope successful Host assertion."""

    assessment = inspect_claim_direction_attempt_host_assertion(
        authorization_bundle=authorization_bundle,
        host_assertion=host_assertion,
    )
    if not assessment["executor_matches_authorization"]:
        raise ClaimDirectionAttemptError(
            "Claim Direction Host executor differs from its attempt authorization"
        )
    breaches = assessment["usage_envelope_breaches"]
    if breaches:
        raise ClaimDirectionAttemptError(
            "Claim Direction successful output exceeded its authorized usage envelope: "
            + ",".join(breaches)
        )
    return dict(assessment["host_assertion"])


def inspect_claim_direction_attempt_host_assertion(
    *,
    authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
    host_assertion: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize one assertion without hiding an attributable consumed attempt."""

    authorization = authorization_bundle.authorization
    try:
        assertion = normalize_relevance_host_assertion(
            host_assertion,
            expected_stage_name=str(authorization["stage_name"]),
        )
    except RelevanceProposalBundleError as error:
        raise ClaimDirectionAttemptError(str(error)) from error
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    breaches = _usage_breaches(authorization, assertion)
    return {
        "host_assertion": assertion,
        "observed_model_executor_identity_sha256": executor,
        "executor_matches_authorization": (
            executor == authorization["model_executor_identity_sha256"]
        ),
        "usage_envelope_breaches": breaches,
    }


def validate_claim_direction_rejected_attempt(
    rejection: Mapping[str, Any],
    *,
    authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
    output_artifact: Mapping[str, Any],
) -> None:
    value = dict(rejection)
    _validate_schema(value, "claim_direction_rejected_attempt.schema.json")
    rebuilt = build_claim_direction_rejected_attempt(
        authorization_bundle=authorization_bundle,
        output_artifact=output_artifact,
        output_kind=str(value.get("output_kind", "")),
        host_assertion=dict(value.get("host_assertion", {})),
        failure_code=str(value.get("failure_code", "")),
        failure_reason=str(value.get("failure_reason", "")),
        recorded_at_utc=str(value.get("recorded_at_utc", "")),
        host_usage_report_binding=(
            {
                "claim_direction_host_usage_report_id": value[
                    "claim_direction_host_usage_report_id"
                ],
                "host_usage_report_sha256": value["host_usage_report_sha256"],
                "host_usage_report_artifact": value["host_usage_report_artifact"],
                "usage_envelope_breaches": value["host_runtime_usage_envelope_breaches"],
            }
            if value.get("host_usage_report_status") == "PERSISTED"
            else None
        ),
        _skip_validation=True,
    )
    if value != rebuilt:
        raise ClaimDirectionAttemptError("Rejected Claim Direction attempt drifted")


class ClaimDirectionAttemptStore:
    """Persist immutable authorizations, raw outputs, and rejected-attempt records."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_authorization(
        self,
        *,
        authorization: Mapping[str, Any],
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
        predecessor_rejection: ClaimDirectionRejectedAttemptBundle | None,
    ) -> ClaimDirectionAttemptAuthorizationBundle:
        validate_claim_direction_attempt_authorization(
            authorization,
            request=request,
            request_artifact=request_artifact,
            predecessor_rejection=predecessor_rejection,
        )
        path = self._authorization_path(authorization)
        artifact = self._persist(
            path=path,
            payload=authorization,
            artifact_type="claim_direction_attempt_authorization",
        )
        return ClaimDirectionAttemptAuthorizationBundle(dict(authorization), artifact)

    def persist_host_usage_report(
        self,
        *,
        authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
        report: Mapping[str, Any],
        profile: Mapping[str, Any],
        preflight: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Persist one exact R1 per-model usage report before adoption or rejection."""

        authorization = authorization_bundle.authorization
        try:
            validate_claim_direction_host_usage_report(
                report,
                profile=profile,
                preflight=preflight,
            )
        except ClaimDirectionHostRuntimeError as error:
            raise ClaimDirectionAttemptError(str(error)) from error
        if (
            authorization.get("schema_version") != "0.2.0"
            or report.get("task_id") != authorization.get("task_id")
            or report.get("stage_name") != authorization.get("stage_name")
            or report.get("claim_direction_attempt_authorization_id")
            != authorization.get("claim_direction_attempt_authorization_id")
            or report.get("authorization_sha256") != authorization.get("authorization_sha256")
            or report.get("attempt_token_sha256") != authorization.get("attempt_token_sha256")
            or report.get("host_runtime_profile_sha256")
            != authorization.get("host_runtime_profile_sha256")
            or report.get("host_runtime_preflight_sha256")
            != authorization.get("host_runtime_preflight_sha256")
        ):
            raise ClaimDirectionAttemptError(
                "Claim Direction Host usage report differs from its authorization"
            )
        return self._persist(
            path=self._usage_report_path(authorization, report),
            payload=report,
            artifact_type="claim_direction_host_usage_report",
        )

    def load_authorization(
        self,
        *,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
        attempt_index: int,
        predecessor_rejection: ClaimDirectionRejectedAttemptBundle | None,
    ) -> ClaimDirectionAttemptAuthorizationBundle:
        expected = build_claim_direction_attempt_authorization(
            request=request,
            request_artifact=request_artifact,
            attempt_index=attempt_index,
            predecessor_rejection=predecessor_rejection,
        )
        path = self._authorization_path(expected)
        payload, content = _read(path)
        if payload != expected:
            raise ClaimDirectionAttemptError("Stored Claim Direction authorization drifted")
        return ClaimDirectionAttemptAuthorizationBundle(
            payload,
            artifact_reference(
                artifact_type="claim_direction_attempt_authorization",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def persist_rejection(
        self,
        *,
        authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
        model_output: Mapping[str, Any] | str,
        host_assertion: Mapping[str, Any],
        failure_code: str,
        failure_reason: str,
        recorded_at_utc: str,
        host_usage_report: Mapping[str, Any] | None = None,
        host_usage_report_artifact: Mapping[str, Any] | None = None,
    ) -> ClaimDirectionRejectedAttemptBundle:
        wrapper = (
            {"output_kind": "JSON_OBJECT", "payload": dict(model_output)}
            if isinstance(model_output, Mapping)
            else {"output_kind": "RAW_TEXT", "payload": str(model_output)}
        )
        output_kind = str(wrapper["output_kind"])
        output_path = self._output_path(authorization_bundle.authorization)
        output_artifact = self._persist(
            path=output_path,
            payload=wrapper,
            artifact_type="claim_direction_rejected_raw_output",
        )
        if (host_usage_report is None) != (host_usage_report_artifact is None):
            raise ClaimDirectionAttemptError(
                "Claim Direction rejection requires both Host usage payload and Artifact"
            )
        usage_binding = None
        if host_usage_report is not None and host_usage_report_artifact is not None:
            authorization = authorization_bundle.authorization
            if (
                host_usage_report.get("claim_direction_attempt_authorization_id")
                != authorization.get("claim_direction_attempt_authorization_id")
                or host_usage_report.get("authorization_sha256")
                != authorization.get("authorization_sha256")
                or host_usage_report.get("attempt_token_sha256")
                != authorization.get("attempt_token_sha256")
                or host_usage_report.get("host_runtime_profile_sha256")
                != authorization.get("host_runtime_profile_sha256")
                or host_usage_report.get("host_runtime_preflight_sha256")
                != authorization.get("host_runtime_preflight_sha256")
            ):
                raise ClaimDirectionAttemptError(
                    "Claim Direction rejection Host usage differs from authorization"
                )
            usage_binding = {
                "claim_direction_host_usage_report_id": host_usage_report[
                    "claim_direction_host_usage_report_id"
                ],
                "host_usage_report_sha256": host_usage_report["host_usage_report_sha256"],
                "host_usage_report_artifact": dict(host_usage_report_artifact),
                "usage_envelope_breaches": list(host_usage_report["usage_envelope_breaches"]),
            }
        rejection = build_claim_direction_rejected_attempt(
            authorization_bundle=authorization_bundle,
            output_artifact=output_artifact,
            output_kind=output_kind,
            host_assertion=host_assertion,
            failure_code=failure_code,
            failure_reason=failure_reason,
            recorded_at_utc=recorded_at_utc,
            host_usage_report_binding=usage_binding,
        )
        rejection_path = self._rejection_path(rejection)
        rejection_artifact = self._persist(
            path=rejection_path,
            payload=rejection,
            artifact_type="claim_direction_rejected_attempt",
        )
        return ClaimDirectionRejectedAttemptBundle(
            rejection,
            rejection_artifact,
            output_artifact,
        )

    def load_authorization_if_present(
        self,
        *,
        request: Mapping[str, Any],
        request_artifact: Mapping[str, Any],
        attempt_index: int,
        predecessor_rejection: ClaimDirectionRejectedAttemptBundle | None,
    ) -> ClaimDirectionAttemptAuthorizationBundle | None:
        """Load an authorization only when it was actually prepared and persisted."""

        expected = build_claim_direction_attempt_authorization(
            request=request,
            request_artifact=request_artifact,
            attempt_index=attempt_index,
            predecessor_rejection=predecessor_rejection,
        )
        if not self._authorization_path(expected).exists():
            return None
        return self.load_authorization(
            request=request,
            request_artifact=request_artifact,
            attempt_index=attempt_index,
            predecessor_rejection=predecessor_rejection,
        )

    def load_rejection(
        self,
        *,
        authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
    ) -> ClaimDirectionRejectedAttemptBundle | None:
        authorization = authorization_bundle.authorization
        task_id, attempt_id, stage, index = self._identity(authorization)
        directory = (
            self._root
            / task_id
            / "claim_direction"
            / "attempts"
            / attempt_id
            / stage
            / f"attempt_{index:02d}"
        )
        matches = sorted(directory.glob("claim_direction_rejected_attempt_*.json"))
        if not matches:
            return None
        if len(matches) != 1:
            raise ClaimDirectionAttemptError("Claim Direction rejection is ambiguous")
        rejection, rejection_content = _read(matches[0])
        output_reference = dict(rejection.get("output_artifact", {}))
        output_path = self._output_path(authorization)
        if output_reference.get("relative_path") != output_path.relative_to(self._root).as_posix():
            raise ClaimDirectionAttemptError("Rejected Claim Direction output path drifted")
        output, output_content = _read(output_path)
        if (
            output_reference.get("artifact_type") != "claim_direction_rejected_raw_output"
            or output_reference
            != artifact_reference(
                artifact_type="claim_direction_rejected_raw_output",
                relative_path=output_path.relative_to(self._root).as_posix(),
                content=output_content,
            )
            or output.get("output_kind") != rejection.get("output_kind")
        ):
            raise ClaimDirectionAttemptError("Rejected Claim Direction output drifted")
        validate_claim_direction_rejected_attempt(
            rejection,
            authorization_bundle=authorization_bundle,
            output_artifact=output_reference,
        )
        return ClaimDirectionRejectedAttemptBundle(
            rejection,
            artifact_reference(
                artifact_type="claim_direction_rejected_attempt",
                relative_path=matches[0].relative_to(self._root).as_posix(),
                content=rejection_content,
            ),
            output_reference,
        )

    def _authorization_path(self, value: Mapping[str, Any]) -> Path:
        task_id, attempt_id, stage, index = self._identity(value)
        auth_id = str(value["claim_direction_attempt_authorization_id"])
        if not _AUTH_ID.fullmatch(auth_id):
            raise ClaimDirectionAttemptError("Claim Direction authorization ID is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "attempts"
            / attempt_id
            / stage
            / f"attempt_{index:02d}"
            / f"{auth_id}.json"
        )

    def _output_path(self, value: Mapping[str, Any]) -> Path:
        task_id, attempt_id, stage, index = self._identity(value)
        return (
            self._root
            / task_id
            / "claim_direction"
            / "attempts"
            / attempt_id
            / stage
            / f"attempt_{index:02d}"
            / "rejected_raw_output.json"
        )

    def _usage_report_path(
        self,
        authorization: Mapping[str, Any],
        report: Mapping[str, Any],
    ) -> Path:
        task_id, attempt_id, stage, index = self._identity(authorization)
        report_id = str(report.get("claim_direction_host_usage_report_id", ""))
        if not _USAGE_REPORT_ID.fullmatch(report_id):
            raise ClaimDirectionAttemptError("Claim Direction Host usage report ID is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "attempts"
            / attempt_id
            / stage
            / f"attempt_{index:02d}"
            / f"{report_id}.json"
        )

    def _rejection_path(self, value: Mapping[str, Any]) -> Path:
        task_id, attempt_id, stage, index = self._identity(value)
        rejection_id = str(value["claim_direction_rejected_attempt_id"])
        if not _REJECTION_ID.fullmatch(rejection_id):
            raise ClaimDirectionAttemptError("Claim Direction rejection ID is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "attempts"
            / attempt_id
            / stage
            / f"attempt_{index:02d}"
            / f"{rejection_id}.json"
        )

    def _identity(self, value: Mapping[str, Any]) -> tuple[str, str, str, int]:
        task_id = str(value["task_id"])
        attempt_id = str(value["claim_direction_attempt_id"])
        stage_name = str(value["stage_name"])
        index = int(value["attempt_index"])
        if (
            not _TASK_ID.fullmatch(task_id)
            or not _ATTEMPT_ID.fullmatch(attempt_id)
            or stage_name not in set(_STAGE_BY_ACTION.values())
            or index not in {1, 2}
        ):
            raise ClaimDirectionAttemptError("Claim Direction attempt path is invalid")
        stage = "proposal" if stage_name.endswith("Proposal") else "review"
        return task_id, attempt_id, stage, index

    def _persist(
        self,
        *,
        path: Path,
        payload: Mapping[str, Any],
        artifact_type: str,
    ) -> dict[str, Any]:
        content = _canonical(payload)
        _reject_sensitive(content)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ClaimDirectionAttemptError,
            invalid_directory_message="Claim Direction attempt Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".attempt.lock",
            error_type=ClaimDirectionAttemptError,
            invalid_lock_message="Claim Direction attempt Store lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read(path)
                if stored != dict(payload) or stored_content != content:
                    raise ClaimDirectionAttemptError("Claim Direction attempt Artifact collided")
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )


def _validate_request_shape(
    request: Mapping[str, Any],
    *,
    request_artifact: Mapping[str, Any],
) -> None:
    action = str(request.get("action_type", ""))
    if (
        request.get("schema_version") not in {"0.5.0", "0.6.0"}
        or action not in _STAGE_BY_ACTION
        or request.get("maximum_attempts") != 2
        or request.get("attempts_strictly_serial") is not True
        or request.get("attempt_tokens_are_single_use") is not True
        or not _ATTEMPT_ID.fullmatch(str(request.get("claim_direction_attempt_id", "")))
        or request_artifact.get("artifact_type") != "research_task_model_action_request"
        or request_artifact.get("sha256") != _sha(request)
    ):
        raise ClaimDirectionAttemptError("Claim Direction stage-root request is invalid")
    if request["schema_version"] == "0.6.0":
        try:
            profile = request["host_runtime_profile"]
            preflight = request["host_runtime_preflight"]
            validate_claude_code_host_runtime_profile(profile)
            validate_claim_direction_host_runtime_preflight(
                preflight,
                profile=profile,
            )
        except (KeyError, ClaimDirectionHostRuntimeError) as error:
            raise ClaimDirectionAttemptError(
                "Claim Direction R1 Host controls are invalid"
            ) from error
        if (
            request.get("host_runtime_profile_sha256") != profile["host_runtime_profile_sha256"]
            or request.get("host_runtime_preflight_sha256")
            != preflight["host_runtime_preflight_sha256"]
            or preflight["task_id"] != request.get("task_id")
            or preflight["stage_name"] != _STAGE_BY_ACTION[action]
            or preflight["action_type"] != action
            or preflight["context_payload_sha256"] != request.get("context_payload_sha256")
            or preflight["model_executor_identity_sha256"]
            != request.get("model_executor_identity_sha256")
            or profile["requested_max_output_tokens"] != request.get("requested_max_output_tokens")
            or request.get("cost_control_semantics") != "HOST_REPORTED_API_EQUIVALENT_SOFT_STOP"
            or request.get("host_session_budget_stop_usd")
            != profile["host_session_budget_stop_usd"]
            or request.get("hard_pre_request_cost_cap") is not False
        ):
            raise ClaimDirectionAttemptError(
                "Claim Direction R1 Host request authority is inconsistent"
            )


def _usage_breaches(
    authorization: Mapping[str, Any],
    assertion: Mapping[str, Any],
) -> list[str]:
    breaches: list[str] = []
    input_tokens = assertion.get("input_tokens")
    output_tokens = assertion.get("output_tokens")
    if input_tokens is not None and input_tokens > authorization["executor_input_token_ceiling"]:
        breaches.append("INPUT_TOKEN_CEILING_EXCEEDED")
    if output_tokens is not None and output_tokens > authorization["requested_max_output_tokens"]:
        breaches.append("OUTPUT_TOKEN_CEILING_EXCEEDED")
    cost = assertion.get("cost_usd")
    if cost is not None:
        try:
            if Decimal(str(cost)) > Decimal(str(authorization["per_attempt_cost_usd_ceiling"])):
                breaches.append("COST_CEILING_EXCEEDED")
        except InvalidOperation as error:
            raise ClaimDirectionAttemptError(
                "Host-reported Claim Direction cost is invalid"
            ) from error
    return breaches


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ClaimDirectionAttemptError(
            "Claim Direction attempt failed schema validation"
        ) from error


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ClaimDirectionAttemptError("Claim Direction attempt timestamp is invalid") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ClaimDirectionAttemptError("Claim Direction attempt timestamp requires an offset")


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ClaimDirectionAttemptError("Claim Direction attempt JSON is invalid") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ClaimDirectionAttemptError("Claim Direction attempt JSON is not canonical")
    return payload, content


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ClaimDirectionAttemptError,
        error_message="Claim Direction attempt JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ClaimDirectionAttemptError,
        invalid_json_message="Claim Direction attempt Artifact is invalid JSON",
        sensitive_field_message="Claim Direction attempt Artifact contains a credential field",
        nesting_message="Claim Direction attempt Artifact nesting is too deep",
    )
