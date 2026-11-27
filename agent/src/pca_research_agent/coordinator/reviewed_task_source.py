"""Verify reviewed task sources using an already projected accounting prefix.

Journal replay must not recursively open the same Coordinator journal.
"""

from pathlib import Path

from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.providers.openai_responses import ProviderCallStore
from pca_research_agent.review.prompts import (
    confirmed_review_context,
    scientific_review_provider_input_payload,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def verified_reviewed_bundle(*, root: Path, task_id: str, confirmation: dict,
                            decomposition_bundle_id: str, budget, require_open_budget: bool = True):
    if confirmation["packet"]["schema_version"] == "1.7.0":
        from pca_research_agent.coordinator.scoped_literature_source import verified_scoped_source

        source = verified_scoped_source(root=root, task_id=task_id, source_id=decomposition_bundle_id,
                                        confirmation=confirmation, budget=budget)
        if require_open_budget:
            budget.assert_can_continue()
        return source
    bundle = TaskDecompositionBundleStore(root).load(
        task_id=task_id, decomposition_bundle_id=decomposition_bundle_id,
    )
    graph = confirmation["packet"]["front_door"]["research_question_graph"]
    receipt = bundle.scientific_review_provider_call_receipt

    def encoded(value):
        return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid reviewed source")

    if (bundle.source_type is not DecompositionBundleSourceType.LIVE_PIPELINE
            or encoded(bundle.question_graph) != encoded(graph)
            or bundle.scientific_review["status"] != "APPROVED"
            or not bundle.scientific_review["can_proceed_to_capability_retrieval"]
            or receipt is None):
        raise ValueError("Scientific execution requires a provider-reviewed exact confirmed graph")
    # The native bundle loader verifies its exact provider receipt, including
    # request and graph. Match that receipt to the settled prefix, not a label.
    provider = ProviderCallStore(root).load(task_id=task_id, call_id=receipt["call_id"])
    if encoded(provider.request["input_payload"]) != encoded(scientific_review_provider_input_payload(
            graph, confirmed_delivery_context=confirmed_review_context(
                confirmation["packet"], confirmation=confirmation))):
        raise ValueError("Reviewed delivery context differs from the confirmed task")
    rows = [row for row in budget.settlements
            if row.receipt_sha256 == provider.receipt_artifact["sha256"]]
    if (len(rows) != 1 or rows[0].reservation.stage != "scientific_review"
            or rows[0].reservation.work_unit_id != graph["graph_id"]
            or rows[0].outcome != "SUCCESS" or rows[0].breaches):
        raise ValueError("Graph review is not settled in the confirmed task budget")
    if require_open_budget:
        budget.assert_can_continue()
    return bundle
