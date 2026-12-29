"""Pinned conservative v0.1 profile; no network call or authority creation.

Use the documented model-wide maximum input, not a guessed prompt token count.
This reserves more than ordinary short requests need. Settlements remain quoted
upper bounds rather than invoices. Explicit caching without breakpoints disables
cache writes; legacy zero-cache-write settlement checks remain unchanged.
"""

import json
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from pca_research_agent.providers.openai_responses import OpenAIProviderConfig
from pca_research_agent.providers.scientific_contracts import SCIENTIFIC_CONTRACTS
from pca_research_agent.runtime.model_budget import TaskModelEnvelope, calculated_token_cost


@dataclass(frozen=True, slots=True)
class ProductionProviderConfig(OpenAIProviderConfig):
    prompt_cache_mode: str = "explicit"


def load_production_profile(*, today=None):
    path = Path(__file__).resolve().parents[3] / "config/openai_sol_runtime_profile.json"
    profile = json.loads(path.read_text())
    validate_profile(profile, today=today)
    return profile


def validate_profile(profile, *, today=None):
    today = today or datetime.now(UTC).date()
    for key in ("short_input_usd_per_million", "short_output_usd_per_million",
                "long_input_usd_per_million", "long_output_usd_per_million",
                "reservation_input_usd_per_million", "reservation_output_usd_per_million"):
        value = profile[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Production prices must be positive finite numbers")
    if (type(profile["maximum_input_tokens"]) is not int or profile["maximum_input_tokens"] != 922000
            or type(profile["maximum_output_tokens"]) is not int or profile["maximum_output_tokens"] != 128000
            or type(profile["context_window"]) is not int or profile["context_window"] != 1050000):
        raise ValueError("Production token bounds differ from the reviewed model limits")
    if not date.fromisoformat(profile["verified_on"]) <= today <= date.fromisoformat(profile["refresh_after"]):
        raise ValueError("Pinned production pricing/limits require a source refresh")
    if (profile["model"] != "gpt-5.6-sol" or profile["api_base_url"] != "https://api.openai.com/v1"
            or profile["service_tier"] != "default" or profile["prompt_cache_options"] != {"mode": "explicit"}
            or profile["explicit_cache_breakpoints"] is not False
            or profile["cost_meaning"] != "CONSERVATIVE_MODEL_TOKEN_UPPER_BOUND_NOT_INVOICE"
            or profile["reservation_input_usd_per_million"] < max(profile["short_input_usd_per_million"], profile["long_input_usd_per_million"])
            or profile["reservation_output_usd_per_million"] < max(profile["short_output_usd_per_million"], profile["long_output_usd_per_million"])):
        raise ValueError("Unsupported production profile or under-reserved price")


def production_envelope(draft, *, task_id=None, today=None):
    profile = load_production_profile(today=today)
    boundary = draft["task_boundary"]
    if boundary is None or draft["status"] != "AWAITING_TASK_BOUNDARY_CONFIRMATION":
        raise ValueError("Resolve the research question before preparing production scope")
    identity = packet_sha256(boundary)
    return TaskModelEnvelope(
        task_id=task_id or "research_" + identity[:20], boundary_sha256=identity,
        pricing_sha256=packet_sha256(profile), model=profile["model"],
        stages=("scientific_review", *SCIENTIFIC_CONTRACTS),
        cost_ceiling_usd=boundary["cost_ceiling_usd"],
        input_price_per_million=profile["reservation_input_usd_per_million"],
        output_price_per_million=profile["reservation_output_usd_per_million"],
        max_attempts=boundary["max_attempts"],
    )


def validate_production_envelope(envelope, profile):
    validate_profile(profile)
    if (envelope.pricing_sha256 != packet_sha256(profile) or envelope.model != profile["model"]
            or envelope.input_price_per_million != profile["reservation_input_usd_per_million"]
            or envelope.output_price_per_million != profile["reservation_output_usd_per_million"]
            or set(envelope.stages) != {"scientific_review", *SCIENTIFIC_CONTRACTS}
            or envelope.cost_control_semantics != "TOKEN_PRICED_PRE_REQUEST_RESERVATION"):
        raise ValueError("Confirmed envelope differs from the pinned production profile")


def profile_summary(profile, config):
    return {"profile_id": profile["profile_id"], "pricing_sha256": packet_sha256(profile),
            "model": profile["model"], "verified_on": profile["verified_on"],
            "refresh_after": profile["refresh_after"], "cost_meaning": profile["cost_meaning"],
            "input_bound_method": "DOCUMENTED_MODEL_MAXIMUM_NOT_PROMPT_ESTIMATE",
            "input_token_ceiling": profile["maximum_input_tokens"],
            "maximum_reserved_usd_per_call": calculated_token_cost(
                input_tokens=profile["maximum_input_tokens"], output_tokens=config.max_output_tokens,
                input_price=profile["reservation_input_usd_per_million"],
                output_price=profile["reservation_output_usd_per_million"]),
            "excluded_costs": profile["excluded_costs"], "sources": profile["sources"]}


class DocumentedModelInputBound:
    def __init__(self, profile):
        validate_profile(profile)
        self.profile = json.loads(json.dumps(profile))

    def __call__(self, request):
        validate_profile(self.profile)
        body = request["request_body"]
        if (set(body) != {"model", "instructions", "input", "reasoning", "max_output_tokens", "text",
                         "store", "truncation", "service_tier", "prompt_cache_options"}
                or body["model"] != self.profile["model"] or body["service_tier"] != "default"
                or body["store"] is not False or body["truncation"] != "disabled"
                or body["prompt_cache_options"] != {"mode": "explicit"}
                or type(body["max_output_tokens"]) is not int
                or not 256 <= body["max_output_tokens"] <= self.profile["maximum_output_tokens"]):
            raise ValueError("Provider request differs from the no-cache bounded production profile")
        def rejects_breakpoints(value):
            if isinstance(value, dict):
                return "prompt_cache_breakpoint" in value or any(rejects_breakpoints(v) for v in value.values())
            return isinstance(value, list) and any(rejects_breakpoints(v) for v in value)
        if rejects_breakpoints(body):
            raise ValueError("Production cache breakpoints are not authorized")
        return self.profile["maximum_input_tokens"]
