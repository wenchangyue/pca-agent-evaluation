"""Opt-in subscription wiring; auth does not replace exact task confirmation."""
import os
import shutil
from dataclasses import replace
from pathlib import Path

from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
from pca_research_agent.coordinator.subscription_calls import SubscriptionScientificCaller
from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.coordinator.task_network_calls import TaskNetworkCaller
from pca_research_agent.coordinator.task_report_execution import execute_confirmed_research
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient
from pca_research_agent.providers.codex_subscription import (
    SEMANTICS,
    TRANSPORT,
    CodexSubscriptionTransport,
    SubscriptionConfig,
    SubscriptionTransportError,
    subscription_failure_result,
    subscription_readiness,
)
from pca_research_agent.providers.production_profile import (
    load_production_profile,
    production_envelope,
)
from pca_research_agent.providers.subscription_receipts import SubscriptionCallStore
from pca_research_agent.runtime.model_budget import calculated_token_cost


def subscription_profile(*, today=None):
    quote = load_production_profile(today=today)
    return {"transport": TRANSPORT, "model": quote["model"], "api_fallback": False,
            "model_identity_assurance": "HOST_CONFIGURED_ONLY",
            "usage_control": SEMANTICS, "timeout_seconds": 180,
            "max_task_calls": 24, "max_task_seconds": 3600,
            "retry_assurance": "NO_ADAPTER_RETRY_CLI_INTERNAL_RETRIES_NOT_ATTESTED",
            "max_output_tokens_soft_stop": 8192, "maximum_input_tokens_soft_stop": quote["maximum_input_tokens"],
            "billing": "CHATGPT_SUBSCRIPTION_AUTH_NO_PLATFORM_API_KEY",
            "credit_purchase": "ADAPTER_NEVER_PURCHASES_CREDITS_ACCOUNT_POLICY_NOT_VERIFIED",
            "quote_meaning": "API_EQUIVALENT_USAGE_ESTIMATE_NOT_SUBSCRIPTION_INVOICE",
            "comparison_quote": quote}


def subscription_envelope(draft, *, task_id=None, today=None):
    profile = subscription_profile(today=today)
    base = production_envelope(draft, task_id=task_id, today=today)
    return replace(base, task_id=task_id or "subscription_" + base.boundary_sha256[:20],
                   pricing_sha256=packet_sha256(profile), cost_control_semantics=SEMANTICS)


def validate_subscription_envelope(envelope, profile, *, boundary_version=None):
    quote = profile["comparison_quote"]
    from pca_research_agent.providers.scientific_contracts import SCIENTIFIC_CONTRACTS

    review_stage = "literature_scope_review" if boundary_version == "1.7.0" else "scientific_review"
    if (envelope.cost_control_semantics != SEMANTICS or envelope.model != profile["model"]
            or envelope.pricing_sha256 != packet_sha256(profile)
            or envelope.input_price_per_million != quote["reservation_input_usd_per_million"]
            or envelope.output_price_per_million != quote["reservation_output_usd_per_million"]
            or set(envelope.stages) != {review_stage, *SCIENTIFIC_CONTRACTS}):
        raise ValueError("Task is not bound to the subscription-only profile")


def subscription_task_readiness(*, runs_root, task_id):
    control = TaskBudgetControlStore(Path(runs_root))
    confirmation = control.confirmed_boundary(task_id)
    profile = subscription_profile()
    envelope = control.budget(task_id).envelope
    validate_subscription_envelope(envelope, profile, boundary_version=confirmation["packet"]["schema_version"])
    missing = []
    quote = profile["comparison_quote"]
    minimum = calculated_token_cost(input_tokens=profile["maximum_input_tokens_soft_stop"],
                                   output_tokens=profile["max_output_tokens_soft_stop"],
                                   input_price=quote["reservation_input_usd_per_million"],
                                   output_price=quote["reservation_output_usd_per_million"])
    if envelope.cost_ceiling_usd < minimum:
        missing.append("SUFFICIENT_API_EQUIVALENT_SOFT_ALLOWANCE_NOT_PAYMENT")
    executable = shutil.which("codex")
    if not executable:
        missing.append("CODEX_CLI")
    else:
        try:
            subscription_readiness(SubscriptionConfig(executable=executable))
        except (ValueError, OSError, TimeoutError):
            missing.append("CHATGPT_SUBSCRIPTION_LOGIN")
    email = os.environ.get("NCBI_EMAIL", "")
    if "@" not in email or any(c.isspace() for c in email):
        missing.append("NCBI_EMAIL")
    return {"status": "BLOCKED" if missing else "LOCAL_PREREQUISITES_PRESENT",
            "task_id": task_id, "missing": missing, "transport": TRANSPORT,
            "confirmation_packet_sha256": confirmation["packet_sha256"],
            "account_access_verified": False, "live_execution_started": False,
            "provider_profile": profile}


def execute_subscription_research(*, runs_root, task_id):
    readiness = subscription_task_readiness(runs_root=runs_root, task_id=task_id)
    if readiness["status"] == "BLOCKED":
        return readiness
    import httpx  # PubMed only; no OpenAI API client.

    root = Path(runs_root)
    profile = subscription_profile()
    config = SubscriptionConfig(executable=shutil.which("codex"))
    work = root.resolve() / task_id / "subscription_scratch"
    SubscriptionCallStore(root)._prepare_private_parent(work)
    caller = SubscriptionScientificCaller(
        runs_root=root, task_id=task_id, config=config,
        client=CodexSubscriptionTransport(config, workspace=work),
        authorize_request=ConfirmedScientificScope(runs_root=root, task_id=task_id),
        input_token_bound=lambda _: profile["maximum_input_tokens_soft_stop"],
    )
    with httpx.Client(trust_env=False, follow_redirects=False) as http:
        network = TaskNetworkCaller(
            runs_root=root, task_id=task_id,
            client=GlobalNCBIHTTPClient(runs_root=root, client=http),
            email=os.environ["NCBI_EMAIL"], api_key=os.environ.get("NCBI_API_KEY"),
        )
        try:
            return execute_confirmed_research(caller=caller, network=network)
        except SubscriptionTransportError as error:
            return subscription_failure_result(task_id, error)


def selected_entry(*, runs_root, task_id, execute=False):
    envelope = TaskBudgetControlStore(Path(runs_root)).budget(task_id).envelope
    if envelope.cost_control_semantics == SEMANTICS:
        handler = execute_subscription_research if execute else subscription_task_readiness
    else:
        from pca_research_agent.coordinator.production_research import (
            execute_production_research,
            production_readiness,
        )

        handler = execute_production_research if execute else production_readiness
    return handler(runs_root=runs_root, task_id=task_id)
