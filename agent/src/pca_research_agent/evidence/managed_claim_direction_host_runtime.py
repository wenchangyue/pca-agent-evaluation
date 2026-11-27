"""Versioned Host controls and usage accounting for M4k-R1.

This module is deliberately side-effect free.  It builds canonical contracts that
the Coordinator can validate before it persists a model action or authorizes one
Host side effect.  It never launches Claude Code itself.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import canonical_json_bytes
from pca_research_agent.schema_validation import check_schema

CLAUDE_CODE_HOST_RUNTIME_PROFILE_ID = "CLAUDE_CODE_HEADLESS_STRUCTURED_V1"
CLAIM_DIRECTION_HOST_RUNTIME_STAGES = (
    "ClaimDirectionBatchProposal",
    "ClaimDirectionBatchReview",
)
CLAIM_DIRECTION_HOST_RUNTIME_BREACH_CODES = (
    "HOST_TERMINAL_NOT_COMPLETED",
    "STRUCTURED_OUTPUT_MISSING",
    "UNDERLYING_MODEL_CALL_LIMIT_EXCEEDED",
    "DECLARED_MODEL_MISSING",
    "MODEL_PROVIDER_LABEL_MISMATCH",
    "UNDECLARED_AUXILIARY_MODEL",
    "OUTPUT_TOKEN_CEILING_EXCEEDED",
    "SOFT_BUDGET_STOP_EXCEEDED",
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SAFE_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+ -]{0,159}$")
_SAFE_VERSION = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,79}$")
_PROFILE_ID = re.compile(r"^claim_direction_host_runtime_profile_[0-9a-f]{16}$")
_PREFLIGHT_ID = re.compile(r"^claim_direction_host_runtime_preflight_[0-9a-f]{16}$")
_USAGE_ID = re.compile(r"^claim_direction_host_usage_report_[0-9a-f]{16}$")


class ClaimDirectionHostRuntimeError(RuntimeError):
    """Raised when an R1 Host profile, preflight, or usage report is unsafe."""


def build_claude_code_host_runtime_profile(
    *,
    host_client_version: str,
    model_provider_label: str,
    model_name_label: str,
    allowed_canonical_model_ids: Sequence[str],
    requested_max_output_tokens: int,
    output_schema_profile: str,
    schema_adapter_version: str,
    host_session_budget_stop_usd: str | float,
    reasoning_effort: str,
    max_thinking_tokens: int,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Build the exact Claude Code subscription-Host execution profile."""

    version = _version(host_client_version, "host_client_version")
    provider = _label(model_provider_label, "model_provider_label")
    model = _label(model_name_label, "model_name_label")
    canonical_models = sorted(
        {_label(value, "allowed_canonical_model_id") for value in allowed_canonical_model_ids}
    )
    if not canonical_models:
        raise ClaimDirectionHostRuntimeError(
            "Claude Code Host profile requires an allowed canonical model"
        )
    output_tokens = _integer(
        requested_max_output_tokens,
        "requested_max_output_tokens",
        minimum=1,
        maximum=1_000_000,
    )
    thinking_tokens = _integer(
        max_thinking_tokens,
        "max_thinking_tokens",
        minimum=0,
        maximum=1_000_000,
    )
    budget = _money(host_session_budget_stop_usd, "host_session_budget_stop_usd")
    if Decimal(budget) <= 0:
        raise ClaimDirectionHostRuntimeError("Claude Code Host soft budget stop must be positive")
    environment_controls = {
        "CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(output_tokens),
        "ENABLE_PROMPT_SUGGESTION": "false",
        "MAX_STRUCTURED_OUTPUT_RETRIES": "0",
        "MAX_THINKING_TOKENS": str(thinking_tokens),
    }
    cli_controls = {
        "max_budget_usd": budget,
        "model": model,
        "output_format": "json",
        "permission_mode": "dontAsk",
        "tools": [],
    }
    identity = {
        "profile_name": CLAUDE_CODE_HOST_RUNTIME_PROFILE_ID,
        "profile_revision": "0.1.0",
        "host_client_label": "Claude Code",
        "host_client_version": version,
        "executable_name": "claude",
        "execution_mode": "SUBSCRIPTION_HOST_SOFT_BUDGET",
        "model_provider_label": provider,
        "model_name_label": model,
        "allowed_canonical_model_ids": canonical_models,
        "requested_max_output_tokens": output_tokens,
        "output_token_control": "CLAUDE_CODE_MAX_OUTPUT_TOKENS_ENV",
        "output_schema_profile": _label(output_schema_profile, "output_schema_profile"),
        "schema_adapter_version": _version(
            schema_adapter_version,
            "schema_adapter_version",
        ),
        "structured_output_retry_count": 0,
        "maximum_underlying_model_calls": 1,
        "reasoning_effort": _label(reasoning_effort, "reasoning_effort"),
        "max_thinking_tokens": thinking_tokens,
        "environment_controls": environment_controls,
        "cli_controls": cli_controls,
        "prompt_suggestions_disabled": True,
        "nonessential_traffic_disabled": True,
        "tools_disabled": True,
        "external_web_allowed": False,
        "new_session_required": True,
        "resume_session_allowed": False,
        "auxiliary_model_policy": "FORBID_UNDECLARED_MODELS",
        "host_session_budget_stop_usd": budget,
        "cost_control_semantics": "HOST_REPORTED_API_EQUIVALENT_SOFT_STOP",
        "hard_pre_request_cost_cap": False,
        "subscription_billing_may_differ": True,
    }
    profile_id = f"claim_direction_host_runtime_profile_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_host_runtime_profile_id": profile_id,
        **identity,
    }
    profile = {**body, "host_runtime_profile_sha256": _sha(body)}
    if not _skip_validation:
        validate_claude_code_host_runtime_profile(profile)
    return profile


def validate_claude_code_host_runtime_profile(profile: Mapping[str, Any]) -> None:
    value = dict(profile)
    _validate_schema(value, "claim_direction_host_runtime_profile.schema.json")
    if not _PROFILE_ID.fullmatch(str(value.get("claim_direction_host_runtime_profile_id", ""))):
        raise ClaimDirectionHostRuntimeError("Claim Direction Host profile ID is invalid")
    rebuilt = build_claude_code_host_runtime_profile(
        host_client_version=str(value.get("host_client_version", "")),
        model_provider_label=str(value.get("model_provider_label", "")),
        model_name_label=str(value.get("model_name_label", "")),
        allowed_canonical_model_ids=list(value.get("allowed_canonical_model_ids", [])),
        requested_max_output_tokens=value.get("requested_max_output_tokens", 0),
        output_schema_profile=str(value.get("output_schema_profile", "")),
        schema_adapter_version=str(value.get("schema_adapter_version", "")),
        host_session_budget_stop_usd=str(value.get("host_session_budget_stop_usd", "")),
        reasoning_effort=str(value.get("reasoning_effort", "")),
        max_thinking_tokens=value.get("max_thinking_tokens", -1),
        _skip_validation=True,
    )
    if value != rebuilt:
        raise ClaimDirectionHostRuntimeError("Claim Direction Host profile drifted")


def build_claim_direction_host_runtime_preflight(
    *,
    task_id: str,
    stage_name: str,
    action_type: str,
    context_payload_sha256: str,
    model_executor_identity_sha256: str,
    profile: Mapping[str, Any],
    observed_host_client_version: str,
    observed_executable_name: str,
    observed_environment_controls: Mapping[str, str],
    observed_cli_controls: Mapping[str, Any],
    host_session_label_sha256: str,
    checked_at_utc: str,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Validate one launch configuration before any Host side effect is authorized."""

    validate_claude_code_host_runtime_profile(profile)
    task = _task_id(task_id)
    stage = _stage(stage_name)
    expected_action = {
        "ClaimDirectionBatchProposal": "EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL",
        "ClaimDirectionBatchReview": "EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW",
    }[stage]
    if action_type != expected_action:
        raise ClaimDirectionHostRuntimeError(
            "Claim Direction Host preflight action does not match its stage"
        )
    observed_version = _version(observed_host_client_version, "observed_host_client_version")
    executable = _label(observed_executable_name, "observed_executable_name")
    environment = {str(key): str(value) for key, value in observed_environment_controls.items()}
    cli = _normalize_cli_controls(observed_cli_controls)
    if (
        observed_version != profile["host_client_version"]
        or executable != profile["executable_name"]
        or environment != profile["environment_controls"]
        or cli != profile["cli_controls"]
    ):
        raise ClaimDirectionHostRuntimeError(
            "Claim Direction Host launch controls do not match the approved profile"
        )
    session = _sha256(host_session_label_sha256, "host_session_label_sha256")
    _utc(checked_at_utc)
    identity = {
        "task_id": task,
        "stage_name": stage,
        "action_type": expected_action,
        "context_payload_sha256": _sha256(
            context_payload_sha256,
            "context_payload_sha256",
        ),
        "model_executor_identity_sha256": _sha256(
            model_executor_identity_sha256,
            "model_executor_identity_sha256",
        ),
        "claim_direction_host_runtime_profile_id": profile[
            "claim_direction_host_runtime_profile_id"
        ],
        "host_runtime_profile_sha256": profile["host_runtime_profile_sha256"],
        "observed_host_client_version": observed_version,
        "observed_executable_name": executable,
        "observed_environment_controls": environment,
        "observed_cli_controls": cli,
        "host_session_label_sha256": session,
        "side_effects_started": False,
        "attempt_authorization_eligible": True,
        "hard_pre_request_cost_cap_available": False,
        "preflight_status": "PASS",
    }
    preflight_id = f"claim_direction_host_runtime_preflight_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_host_runtime_preflight_id": preflight_id,
        **identity,
        "checked_at_utc": checked_at_utc,
    }
    preflight = {**body, "host_runtime_preflight_sha256": _sha(body)}
    if not _skip_validation:
        validate_claim_direction_host_runtime_preflight(
            preflight,
            profile=profile,
        )
    return preflight


def validate_claim_direction_host_runtime_preflight(
    preflight: Mapping[str, Any],
    *,
    profile: Mapping[str, Any],
) -> None:
    value = dict(preflight)
    _validate_schema(value, "claim_direction_host_runtime_preflight.schema.json")
    if not _PREFLIGHT_ID.fullmatch(str(value.get("claim_direction_host_runtime_preflight_id", ""))):
        raise ClaimDirectionHostRuntimeError("Claim Direction Host preflight ID is invalid")
    rebuilt = build_claim_direction_host_runtime_preflight(
        task_id=str(value.get("task_id", "")),
        stage_name=str(value.get("stage_name", "")),
        action_type=str(value.get("action_type", "")),
        context_payload_sha256=str(value.get("context_payload_sha256", "")),
        model_executor_identity_sha256=str(value.get("model_executor_identity_sha256", "")),
        profile=profile,
        observed_host_client_version=str(value.get("observed_host_client_version", "")),
        observed_executable_name=str(value.get("observed_executable_name", "")),
        observed_environment_controls=dict(value.get("observed_environment_controls", {})),
        observed_cli_controls=dict(value.get("observed_cli_controls", {})),
        host_session_label_sha256=str(value.get("host_session_label_sha256", "")),
        checked_at_utc=str(value.get("checked_at_utc", "")),
        _skip_validation=True,
    )
    if value != rebuilt:
        raise ClaimDirectionHostRuntimeError("Claim Direction Host preflight drifted")


def build_claim_direction_host_usage_report(
    *,
    task_id: str,
    stage_name: str,
    claim_direction_attempt_authorization_id: str,
    authorization_sha256: str,
    attempt_token_sha256: str,
    profile: Mapping[str, Any],
    preflight: Mapping[str, Any],
    terminal_reason: str,
    structured_output_present: bool,
    per_model_usage: Sequence[Mapping[str, Any]],
    recorded_at_utc: str,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Normalize per-model Host usage and decide whether adoption is eligible."""

    validate_claude_code_host_runtime_profile(profile)
    validate_claim_direction_host_runtime_preflight(preflight, profile=profile)
    task = _task_id(task_id)
    stage = _stage(stage_name)
    if task != preflight["task_id"] or stage != preflight["stage_name"]:
        raise ClaimDirectionHostRuntimeError(
            "Claim Direction Host usage does not match its preflight"
        )
    normalized = sorted(
        (_normalize_model_usage(item) for item in per_model_usage),
        key=lambda item: item["canonical_model_id"],
    )
    if not normalized:
        raise ClaimDirectionHostRuntimeError(
            "Claim Direction Host usage requires per-model accounting"
        )
    model_ids = [item["canonical_model_id"] for item in normalized]
    if len(model_ids) != len(set(model_ids)):
        raise ClaimDirectionHostRuntimeError(
            "Claim Direction per-model usage must contain unique models"
        )
    total_input = sum(
        item["input_tokens"] + item["cache_creation_input_tokens"] + item["cache_read_input_tokens"]
        for item in normalized
    )
    total_output = sum(item["output_tokens"] for item in normalized)
    total_calls = sum(item["call_count"] for item in normalized)
    total_cost = sum((Decimal(item["cost_usd"]) for item in normalized), Decimal(0))
    allowed_models = set(profile["allowed_canonical_model_ids"])
    observed_models = set(model_ids)
    auxiliary = sorted(observed_models - allowed_models)
    declared_model_present = bool(observed_models & allowed_models)
    provider_mismatch = any(
        item["canonical_model_id"] in allowed_models
        and item["provider_label"] != profile["model_provider_label"]
        for item in normalized
    )
    breaches: list[str] = []
    if terminal_reason != "completed":
        breaches.append("HOST_TERMINAL_NOT_COMPLETED")
    if structured_output_present is not True:
        breaches.append("STRUCTURED_OUTPUT_MISSING")
    if total_calls > profile["maximum_underlying_model_calls"]:
        breaches.append("UNDERLYING_MODEL_CALL_LIMIT_EXCEEDED")
    if not declared_model_present:
        breaches.append("DECLARED_MODEL_MISSING")
    if provider_mismatch:
        breaches.append("MODEL_PROVIDER_LABEL_MISMATCH")
    if auxiliary:
        breaches.append("UNDECLARED_AUXILIARY_MODEL")
    if total_output > profile["requested_max_output_tokens"]:
        breaches.append("OUTPUT_TOKEN_CEILING_EXCEEDED")
    if total_cost > Decimal(profile["host_session_budget_stop_usd"]):
        breaches.append("SOFT_BUDGET_STOP_EXCEEDED")
    _utc(recorded_at_utc)
    identity = {
        "task_id": task,
        "stage_name": stage,
        "claim_direction_attempt_authorization_id": _label(
            claim_direction_attempt_authorization_id,
            "claim_direction_attempt_authorization_id",
        ),
        "authorization_sha256": _sha256(authorization_sha256, "authorization_sha256"),
        "attempt_token_sha256": _sha256(attempt_token_sha256, "attempt_token_sha256"),
        "claim_direction_host_runtime_profile_id": profile[
            "claim_direction_host_runtime_profile_id"
        ],
        "host_runtime_profile_sha256": profile["host_runtime_profile_sha256"],
        "claim_direction_host_runtime_preflight_id": preflight[
            "claim_direction_host_runtime_preflight_id"
        ],
        "host_runtime_preflight_sha256": preflight["host_runtime_preflight_sha256"],
        "terminal_reason": _label(terminal_reason, "terminal_reason"),
        "structured_output_present": structured_output_present,
        "per_model_usage": normalized,
        "total_input_tokens_including_cache": total_input,
        "total_output_tokens": total_output,
        "total_underlying_model_calls": total_calls,
        "total_cost_usd": _decimal_string(total_cost),
        "auxiliary_model_ids": auxiliary,
        "usage_envelope_breaches": breaches,
        "hard_pre_request_cost_cap_enforced": False,
        "subscription_billing_may_differ": True,
        "adoption_eligible": not breaches,
    }
    report_id = f"claim_direction_host_usage_report_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_host_usage_report_id": report_id,
        **identity,
        "recorded_at_utc": recorded_at_utc,
    }
    report = {**body, "host_usage_report_sha256": _sha(body)}
    if not _skip_validation:
        validate_claim_direction_host_usage_report(
            report,
            profile=profile,
            preflight=preflight,
        )
    return report


def validate_claim_direction_host_usage_report(
    report: Mapping[str, Any],
    *,
    profile: Mapping[str, Any],
    preflight: Mapping[str, Any],
) -> None:
    value = dict(report)
    _validate_schema(value, "claim_direction_host_usage_report.schema.json")
    if not _USAGE_ID.fullmatch(str(value.get("claim_direction_host_usage_report_id", ""))):
        raise ClaimDirectionHostRuntimeError("Claim Direction Host usage ID is invalid")
    rebuilt = build_claim_direction_host_usage_report(
        task_id=str(value.get("task_id", "")),
        stage_name=str(value.get("stage_name", "")),
        claim_direction_attempt_authorization_id=str(
            value.get("claim_direction_attempt_authorization_id", "")
        ),
        authorization_sha256=str(value.get("authorization_sha256", "")),
        attempt_token_sha256=str(value.get("attempt_token_sha256", "")),
        profile=profile,
        preflight=preflight,
        terminal_reason=str(value.get("terminal_reason", "")),
        structured_output_present=value.get("structured_output_present") is True,
        per_model_usage=list(value.get("per_model_usage", [])),
        recorded_at_utc=str(value.get("recorded_at_utc", "")),
        _skip_validation=True,
    )
    if value != rebuilt:
        raise ClaimDirectionHostRuntimeError("Claim Direction Host usage report drifted")


def _normalize_model_usage(item: Mapping[str, Any]) -> dict[str, Any]:
    if set(item) != {
        "canonical_model_id",
        "provider_label",
        "input_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "output_tokens",
        "cost_usd",
        "call_count",
    }:
        raise ClaimDirectionHostRuntimeError("Claim Direction per-model usage fields drifted")
    return {
        "canonical_model_id": _label(item["canonical_model_id"], "canonical_model_id"),
        "provider_label": _label(item["provider_label"], "provider_label"),
        "input_tokens": _integer(item["input_tokens"], "input_tokens", 0, 10_000_000),
        "cache_creation_input_tokens": _integer(
            item["cache_creation_input_tokens"],
            "cache_creation_input_tokens",
            0,
            10_000_000,
        ),
        "cache_read_input_tokens": _integer(
            item["cache_read_input_tokens"],
            "cache_read_input_tokens",
            0,
            10_000_000,
        ),
        "output_tokens": _integer(item["output_tokens"], "output_tokens", 0, 10_000_000),
        "cost_usd": _money(item["cost_usd"], "cost_usd", allow_zero=True),
        "call_count": _integer(item["call_count"], "call_count", 1, 1_000),
    }


def _normalize_cli_controls(value: Mapping[str, Any]) -> dict[str, Any]:
    if set(value) != {"max_budget_usd", "model", "output_format", "permission_mode", "tools"}:
        raise ClaimDirectionHostRuntimeError("Claude Code CLI control fields drifted")
    tools = value["tools"]
    if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes)):
        raise ClaimDirectionHostRuntimeError("Claude Code tools control is invalid")
    return {
        "max_budget_usd": _money(value["max_budget_usd"], "max_budget_usd"),
        "model": _label(value["model"], "model"),
        "output_format": _label(value["output_format"], "output_format"),
        "permission_mode": _label(value["permission_mode"], "permission_mode"),
        "tools": [_label(item, "tool") for item in tools],
    }


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    path = resource_root() / "schemas" / schema_name
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ClaimDirectionHostRuntimeError(
            f"Claim Direction Host runtime Schema validation failed: {error.message if isinstance(error, ValidationError) else error}"
        ) from error


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            payload,
            error_type=ClaimDirectionHostRuntimeError,
            error_message="Claim Direction Host runtime payload is not canonical JSON",
        )
    ).hexdigest()


def _task_id(value: str) -> str:
    if not _TASK_ID.fullmatch(value):
        raise ClaimDirectionHostRuntimeError("Claim Direction Host runtime task ID is invalid")
    return value


def _stage(value: str) -> str:
    if value not in CLAIM_DIRECTION_HOST_RUNTIME_STAGES:
        raise ClaimDirectionHostRuntimeError("Claim Direction Host runtime stage is invalid")
    return value


def _label(value: Any, name: str) -> str:
    text = " ".join(str(value).split())
    if not _SAFE_LABEL.fullmatch(text):
        raise ClaimDirectionHostRuntimeError(f"Claim Direction Host runtime {name} is invalid")
    return text


def _version(value: str, name: str) -> str:
    if not _SAFE_VERSION.fullmatch(value):
        raise ClaimDirectionHostRuntimeError(f"Claim Direction Host runtime {name} is invalid")
    return value


def _sha256(value: str, name: str) -> str:
    if not _SHA256.fullmatch(value):
        raise ClaimDirectionHostRuntimeError(f"Claim Direction Host runtime {name} is invalid")
    return value


def _integer(
    value: Any,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ClaimDirectionHostRuntimeError(f"Claim Direction Host runtime {name} is invalid")
    return value


def _money(value: Any, name: str, *, allow_zero: bool = False) -> str:
    try:
        decimal = Decimal(str(value))
    except InvalidOperation as error:
        raise ClaimDirectionHostRuntimeError(
            f"Claim Direction Host runtime {name} is invalid"
        ) from error
    if not decimal.is_finite() or decimal < 0 or (not allow_zero and decimal == 0):
        raise ClaimDirectionHostRuntimeError(f"Claim Direction Host runtime {name} is invalid")
    return _decimal_string(decimal)


def _decimal_string(value: Decimal) -> str:
    if not value.is_finite() or value < 0:
        raise ClaimDirectionHostRuntimeError("Claim Direction Host runtime cost is invalid")
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ClaimDirectionHostRuntimeError(
            "Claim Direction Host runtime timestamp is invalid"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ClaimDirectionHostRuntimeError(
            "Claim Direction Host runtime timestamp must include a timezone"
        )
