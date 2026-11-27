"""Bridge native provider artifacts to task model accounting, without live I/O.

The caller owns the native Coordinator transaction and durable intent/binding.
These functions do not grant access or create a second execution-state store.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from pca_research_agent.providers.openai_responses import ProviderCallStore
from pca_research_agent.runtime.model_budget import (
    ModelReservation,
    ModelSettlement,
    TaskModelBudget,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def reserve_provider_request(
    budget: TaskModelBudget, request: Mapping[str, Any], *, input_token_ceiling: int,
    work_unit_id: str = "task",
) -> ModelReservation:
    """Reserve exact request bytes; caller must persist before returning its hook."""
    if request.get("transport") == "CODEX_CHATGPT_SUBSCRIPTION_V1":
        from pca_research_agent.coordinator.subscription_accounting import reserve_subscription

        return reserve_subscription(budget, request, input_token_ceiling=input_token_ceiling,
                                    work_unit_id=work_unit_id)
    if budget.envelope.cost_control_semantics == "SUBSCRIPTION_USAGE_SOFT_STOP":
        raise ValueError("API request is forbidden by subscription-only envelope")
    body = request.get("request_body")
    if (request.get("task_id") != budget.envelope.task_id
            or request.get("provider") != "OpenAI" or not isinstance(body, dict)
            or body.get("model") != budget.envelope.model
            or body.get("service_tier") != "default"
            or body.get("store") is not False or body.get("truncation") != "disabled"
            or "tools" in body or "tool_choice" in body):
        raise ValueError("Provider request is outside the supported task envelope")
    content = canonical_json_bytes(
        dict(request), error_type=ValueError, error_message="Invalid provider request",
    )
    return budget.reserve(
        stage=request.get("operation"), request_sha256=hashlib.sha256(content).hexdigest(),
        input_token_ceiling=input_token_ceiling, max_output_tokens=body.get("max_output_tokens"),
        work_unit_id=work_unit_id,
    )


def settle_provider_call(
    budget: TaskModelBudget, store: ProviderCallStore, *, call_id: str,
) -> ModelSettlement:
    """Deep-load a native receipt and cross-check raw usage before accounting.

    Supported here: exact model, default tier, token-only synchronous calls,
    no separately billed cache writes/tools. Cost is quote-derived, never a bill.
    Unknown usage or source mismatch leaves the existing reservation unresolved.
    """
    pending = budget.pending
    if pending is None:
        raise ValueError("No pending task model reservation")
    bundle = store.load(task_id=budget.envelope.task_id, call_id=call_id)
    receipt = bundle.receipt
    if receipt.schema_version == "2.0.0":
        from pca_research_agent.coordinator.subscription_accounting import settle_subscription

        return settle_subscription(budget, bundle)
    raw = bundle.outcome.get("sdk_response")
    if (receipt.operation != pending.stage
            or receipt.model_requested != budget.envelope.model
            or receipt.model_returned != budget.envelope.model
            or receipt.request_artifact["sha256"] != pending.request_sha256
            or not isinstance(raw, dict) or raw.get("service_tier") != "default"):
        raise ValueError("Provider receipt does not match the exact reservation")
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        raise TypeError("Raw provider usage is unavailable")
    counts = {}
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        value = usage.get(name)
        if type(value) is not int or value < 0 or receipt.usage.get(name) != value:
            raise ValueError("Provider usage is missing, invalid or inconsistent")
        counts[name] = value
    if counts["total_tokens"] != counts["input_tokens"] + counts["output_tokens"]:
        raise ValueError("Provider total token count is inconsistent")
    details = usage.get("input_tokens_details")
    if not isinstance(details, dict):
        raise TypeError("Input token details unavailable")
    cached = details.get("cached_tokens")
    written = details.get("cache_write_tokens", 0)
    if (type(cached) is not int or not 0 <= cached <= counts["input_tokens"]
            or type(written) is not int or written != 0):
        raise ValueError("Unsupported cached/cache-write accounting")
    # Reasoning tokens are already part of output_tokens; never charge them twice.
    return budget.settle(
        reservation_sha256=pending.sha256,
        receipt_sha256=bundle.receipt_artifact["sha256"],
        input_tokens=counts["input_tokens"], output_tokens=counts["output_tokens"],
        cost_usd=None, outcome=receipt.status,
    )
