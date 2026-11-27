"""Read-only scoped source projection over native confirmation and receipts.

Not an approved decomposition bundle: legacy bundle loaders never accept these
IDs. No new source store or copied graph is created. Artifact references point
to the actual provider request/response/receipt containing the bound sources.
"""
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

from pca_research_agent.coordinator.literature_scope_review import (
    confirmed_literature_review_request,
)
from pca_research_agent.providers.openai_responses import ProviderCallStore
from pca_research_agent.providers.subscription_receipts import source_model, source_output
from pca_research_agent.review.literature_scope import validate_literature_scope_review
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

_SOURCE_PREFIX = ContextVar("scoped_literature_source_prefix", default=None)


@contextmanager
def evidence_source_prefix(*, root, task_id, confirmation, budget):
    """Borrow the journal owner's verified prefix for nested artifact reads.

    This is not an approval cache: each read still verifies the receipt, exact
    confirmation and settled review. Reset on all exits; never reopen this task's
    journal while its owner holds the lock or is replaying an earlier prefix.
    """
    token = _SOURCE_PREFIX.set((Path(root).resolve(), task_id, confirmation, budget))
    try:
        yield
    finally:
        _SOURCE_PREFIX.reset(token)


@dataclass(frozen=True)
class ScopedLiteratureSource:
    decomposition_bundle_id: str
    question_graph: dict
    scientific_review: dict
    manifest: dict
    manifest_artifact: dict
    artifact_index_artifact: dict
    included_literature_nodes: tuple
    source_type: str = "SCOPED_LITERATURE_RECEIPT"


def scoped_source_id(call_id):
    prefix = "provider_call_subscription_"
    if not call_id.startswith(prefix) or not re.fullmatch(r"[0-9a-f]{32}", call_id[len(prefix):]):
        raise ValueError("Scoped source requires a native subscription call ID")
    return "scope_source_" + call_id[len(prefix):]


def verified_scoped_source(*, root, task_id, source_id, confirmation, budget):
    if not re.fullmatch(r"scope_source_[0-9a-f]{32}", source_id):
        raise ValueError("Invalid scoped source ID")
    request = confirmed_literature_review_request(confirmation, runs_root=root)
    if confirmation["task_id"] != task_id:
        raise ValueError("Scoped source belongs to another task")
    call_id = "provider_call_subscription_" + source_id.removeprefix("scope_source_")
    provider = ProviderCallStore(root).load(task_id=task_id, call_id=call_id)

    def encoded(value):
        return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid scoped source")

    rows = [r for r in budget.settlements if r.receipt_sha256 == provider.receipt_artifact["sha256"]]
    if (len(rows) != 1 or rows[0].outcome != "SUCCESS" or rows[0].breaches
            or rows[0].reservation.stage != "literature_scope_review"
            or rows[0].reservation.work_unit_id != request["target_sha256"]
            or provider.receipt.operation != "literature_scope_review" or provider.receipt.status != "SUCCESS"
            or encoded(provider.request["input_payload"]) != encoded(request)
            or source_model(provider) != provider.receipt.model_requested
            or encoded(source_output(provider)) != encoded(provider.outcome["parsed_output"])):
        raise ValueError("Scoped source lacks an exact settled independent review")
    packet = confirmation["packet"]
    graph, scope = packet["front_door"]["research_question_graph"], packet["delivery_scope"]
    review = validate_literature_scope_review(graph, scope, provider.outcome["parsed_output"],
                                             task_boundary=packet["front_door"]["task_boundary"])
    if review["status"] != "APPROVE_SCOPED_LITERATURE":
        raise ValueError("Literature scope was not approved")
    review = {**review, "graph_id": graph["graph_id"], "review_id": "lsr_" + request["target_sha256"][:16]}
    return ScopedLiteratureSource(source_id, graph, review,
        {"kind": "SCOPED_LITERATURE_RECEIPT_PROJECTION",
         "research_question_graph": {"artifact": {**provider.receipt.request_artifact, "media_type": "application/json"}},
         "scientific_review": {"artifact": {**provider.receipt.outcome_artifact, "media_type": "application/json"}}},
        provider.receipt_artifact, provider.receipt_artifact, tuple(scope["included_literature_nodes"]))


def load_evidence_question_source(*, runs_root, task_id, source_id):
    if not source_id.startswith("scope_source_"):
        from pca_research_agent.decomposition.store import TaskDecompositionBundleStore

        return TaskDecompositionBundleStore(runs_root).load(task_id=task_id, decomposition_bundle_id=source_id)
    prefix = _SOURCE_PREFIX.get()
    if prefix is not None:
        root, owner, confirmation, budget = prefix
        if root != Path(runs_root).resolve() or owner != task_id:
            raise ValueError("Scoped evidence source differs from the verified prefix owner")
        return verified_scoped_source(root=root, task_id=task_id, source_id=source_id,
                                      confirmation=confirmation, budget=budget)
    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore

    control = TaskBudgetControlStore(runs_root)
    return verified_scoped_source(root=runs_root, task_id=task_id, source_id=source_id,
                                  confirmation=control.confirmed_boundary(task_id), budget=control.budget(task_id))
