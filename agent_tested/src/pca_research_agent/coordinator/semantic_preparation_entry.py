"""Bounded subscription preparation entry; never starts literature retrieval."""
import json
import shutil
from dataclasses import asdict
from pathlib import Path

from pca_research_agent.coordinator.preparation_scope import (
    SourceBoundPreparationScope,
    preparation_scope,
    preparation_scope_sha256,
)
from pca_research_agent.coordinator.subscription_preparation import (
    RecordedPreparationClient,
    SubscriptionPreparationCaller,
)
from pca_research_agent.coordinator.subscription_research import subscription_profile
from pca_research_agent.coordinator.task_boundary_confirmation import packet_sha256
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.decomposition.preparation_profiles import PreparationScopeMismatch
from pca_research_agent.decomposition.strict_preparation import prepare_strict_research
from pca_research_agent.providers.codex_subscription import (
    SEMANTICS,
    CodexSubscriptionTransport,
    SubscriptionConfig,
    SubscriptionTransportError,
    subscription_failure_result,
    subscription_readiness,
)
from pca_research_agent.providers.subscription_receipts import SubscriptionCallStore
from pca_research_agent.runtime.model_budget import TaskModelEnvelope


def prepare_semantic_request(text, *, symbols, answer_rounds=None, cost_ceiling_usd=0,
                             today=None, preparation_profile=None, action_aware=False):
    scope = preparation_scope(text, symbols=symbols, answer_rounds=answer_rounds,
                              preparation_profile=preparation_profile, action_aware=action_aware)
    profile = subscription_profile(today=today)
    quote = profile["comparison_quote"]
    envelope = TaskModelEnvelope(
        task_id="semantic_" + preparation_scope_sha256(scope)[:20],
        boundary_sha256=preparation_scope_sha256(scope), pricing_sha256=packet_sha256(profile),
        model=profile["model"], stages=tuple(scope["operations"]),
        cost_ceiling_usd=cost_ceiling_usd,
        input_price_per_million=quote["reservation_input_usd_per_million"],
        output_price_per_million=quote["reservation_output_usd_per_million"],
        max_attempts=1, cost_control_semantics=SEMANTICS)
    return json.loads(json.dumps({
        "schema_version": "1.0.0", "mode": "SUBSCRIPTION_PREPARATION_REQUEST",
        "scope": scope, "model_envelope": asdict(envelope),
        "max_calls": len(scope["operations"]), "timeout_seconds": 180, "max_task_seconds": 420,
        "research_execution_authorized": False, "provider_profile": profile,
    }))


def execute_semantic_request(*, packet, expected_sha256, operator_id, runs_root, symbols):
    """Explicit execution only; scope confirmation is not scientific approval."""
    if not isinstance(operator_id, str) or not operator_id.strip():
        raise ValueError("Preparation operator identity is required")
    if packet_sha256(packet) != expected_sha256:
        raise ValueError("Preparation request hash mismatch")
    scope = packet["scope"]
    replay = prepare_semantic_request(scope["raw_text"], symbols=symbols,
        answer_rounds=scope["answer_rounds"], cost_ceiling_usd=packet["model_envelope"]["cost_ceiling_usd"],
        preparation_profile=scope.get("preparation_profile"), action_aware=scope.get("action_aware", False))
    if replay != packet:
        raise ValueError("Preparation request differs from current pinned sources/profile")
    executable = shutil.which("codex")
    if not executable:
        raise ValueError("Codex subscription CLI is unavailable")
    config = SubscriptionConfig(executable=executable, model=packet["model_envelope"]["model"],
        timeout_seconds=packet["timeout_seconds"], max_task_calls=packet["max_calls"],
        max_task_seconds=packet["max_task_seconds"])
    subscription_readiness(config)
    values = dict(packet["model_envelope"])
    values["stages"] = tuple(values["stages"])
    envelope = TaskModelEnvelope(**values)
    root, task_id = Path(runs_root), envelope.task_id
    control = TaskBudgetControlStore(root)
    control.start_session(task_id=task_id, raw_request=scope["raw_text"])
    control.bind_envelope(task_id, envelope)
    control._persist(task_id, "preparation_authorization", {
        "packet": packet, "packet_sha256": expected_sha256, "operator_id": operator_id,
        "authority_source": "EXPLICIT_OPERATOR_ATTESTATION_NOT_SCIENTIFIC_APPROVAL"})
    work = root.resolve() / task_id / "subscription_scratch"
    SubscriptionCallStore(root)._prepare_private_parent(work)
    caller = SubscriptionPreparationCaller(runs_root=root, task_id=task_id, config=config,
        client=CodexSubscriptionTransport(config, workspace=work),
        authorize_request=SourceBoundPreparationScope(runs_root=root, task_id=task_id,
                                                       scope=scope, symbols=symbols),
        input_token_bound=lambda _: packet["provider_profile"]["maximum_input_tokens_soft_stop"])
    client = RecordedPreparationClient(caller)
    try:
        candidate = prepare_strict_research(scope["raw_text"], symbols=symbols,
            answer_rounds=scope["answer_rounds"], intent_client=client, graph_client=client,
            preparation_profile=scope.get("preparation_profile"),
            action_client=client if scope.get("action_aware") else None)
    except SubscriptionTransportError as error:
        # The native caller already saved the diagnostic. Never create a
        # recorded_preparation artifact, candidate or approval from this output.
        return subscription_failure_result(task_id, error)
    except PreparationScopeMismatch as error:
        # The intent receipt is already settled. This is a routing mismatch,
        # not a failed model call, graph candidate or permission to retry.
        return {
            "status": "PREPARATION_SCOPE_REVIEW_REQUIRED",
            "task_id": task_id, "request_packet_sha256": expected_sha256,
            "preparation_profile": error.profile,
            "issues": list(error.issues), "research_intent": error.research_intent,
            "next_action": "Review the requested use against the preserved intent and selected profile; "
                           "a corrected route requires a separately confirmed exact boundary.",
            "automatic_retry": False, "research_execution_authorized": False,
            "research_task_completed": False,
        }
    if candidate["status"] != "SEMANTIC_CANDIDATE_REQUIRES_RECORDED_BINDING":
        return {"status": candidate["status"], "candidate": candidate,
                "automatic_retry": False, "research_execution_authorized": False,
                "research_task_completed": False}
    reference = {"task_id": task_id, "scope": scope}
    artifact = control._persist(task_id, "recorded_preparation", reference)
    return {"status": candidate["status"], "candidate": candidate,
            "recorded_preparation": reference, "recorded_preparation_artifact": artifact,
            "research_execution_authorized": False}
