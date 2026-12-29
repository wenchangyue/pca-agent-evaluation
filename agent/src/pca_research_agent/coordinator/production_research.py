"""Opt-in production wiring over the confirmed native task; no implicit consent.

Environment credentials are kept in memory. Their presence is not permission.
No HTTP client is initialized until the exact confirmed envelope is checked.
"""

import inspect
import os
from contextlib import ExitStack
from pathlib import Path

from pca_research_agent.coordinator.scientific_calls import BudgetedScientificCaller
from pca_research_agent.coordinator.scientific_scope import ConfirmedScientificScope
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.coordinator.task_network_calls import TaskNetworkCaller
from pca_research_agent.coordinator.task_report_execution import execute_confirmed_research
from pca_research_agent.evidence.network_transport import GlobalNCBIHTTPClient
from pca_research_agent.providers.production_profile import (
    DocumentedModelInputBound,
    ProductionProviderConfig,
    load_production_profile,
    profile_summary,
    validate_production_envelope,
)


def production_readiness(*, runs_root, task_id, environ=None):
    """Offline check, never creates confirmation or proves account access."""
    control = TaskBudgetControlStore(Path(runs_root))
    confirmation = control.confirmed_boundary(task_id)
    profile = load_production_profile()
    envelope = control.budget(task_id).envelope
    validate_production_envelope(envelope, profile)
    config = ProductionProviderConfig(model=profile["model"], max_retries=0)
    env = os.environ if environ is None else environ
    missing = [name for name in ("OPENAI_API_KEY", "NCBI_EMAIL")
               if not isinstance(env.get(name), str) or not env[name].strip()]
    from openai.resources.responses.responses import Responses

    if "prompt_cache_options" not in inspect.signature(Responses.create).parameters:
        missing.append("OPENAI_SDK_PROMPT_CACHE_OPTIONS")
    if "NCBI_EMAIL" not in missing and ("@" not in env["NCBI_EMAIL"]
                                       or any(c.isspace() for c in env["NCBI_EMAIL"])):
        missing.append("VALID_NCBI_EMAIL")
    summary = profile_summary(profile, config)
    if envelope.cost_ceiling_usd < summary["maximum_reserved_usd_per_call"]:
        missing.append("SUFFICIENT_CONFIRMED_RESERVATION_CEILING")
    return {"status": "BLOCKED" if missing else "LOCAL_PREREQUISITES_PRESENT",
            "task_id": task_id, "missing": missing,
            "confirmation_packet_sha256": confirmation["packet_sha256"],
            "provider_profile": summary, "account_access_verified": False,
            "live_execution_started": False}


def execute_production_research(*, runs_root, task_id):
    """Resume the exact recorded boundary; exceptions retain native evidence."""
    root = Path(runs_root)
    readiness = production_readiness(runs_root=root, task_id=task_id)
    if readiness["status"] == "BLOCKED":
        return readiness
    # Imports/client construction are deliberately after offline authority checks.
    import httpx
    from openai import OpenAI

    profile = load_production_profile()
    config = ProductionProviderConfig(model=profile["model"], max_retries=0)
    with ExitStack() as stack:
        model_http = stack.enter_context(httpx.Client(trust_env=False, follow_redirects=False))
        sdk = stack.enter_context(OpenAI(
            api_key=os.environ["OPENAI_API_KEY"], base_url=profile["api_base_url"],
            max_retries=0, timeout=config.timeout_seconds, http_client=model_http,
            organization=None, project=None,
        ))
        network_http = stack.enter_context(httpx.Client(trust_env=False, follow_redirects=False))
        caller = BudgetedScientificCaller(
            runs_root=root, task_id=task_id, config=config, client=sdk,
            authorize_request=ConfirmedScientificScope(runs_root=root, task_id=task_id),
            input_token_bound=DocumentedModelInputBound(profile),
        )
        network = TaskNetworkCaller(
            runs_root=root, task_id=task_id,
            client=GlobalNCBIHTTPClient(runs_root=root, client=network_http),
            email=os.environ["NCBI_EMAIL"], api_key=os.environ.get("NCBI_API_KEY"),
        )
        return execute_confirmed_research(caller=caller, network=network)
