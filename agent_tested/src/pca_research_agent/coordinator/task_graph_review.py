"""Review the confirmed graph and bind the real provider receipt natively."""

from pca_research_agent.coordinator.scientific_calls import BudgetedScientificCaller
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.planning.focus import research_question_graph_from_payload
from pca_research_agent.review.models import ScientificReviewStatus
from pca_research_agent.review.prompts import (
    confirmed_review_context,
    scientific_review_request_payload,
)
from pca_research_agent.review.service import ScientificReviewer, ScientificReviewError


def inspect_recorded_graph_review(*, runs_root, task_id):
    """Read settled native evidence without model calls, settlement or approval.

    Unlike execute/recover, this path cannot issue a missing review or write a
    decomposition bundle. Invalid model output remains invalid scientific output.
    """
    from pca_research_agent.coordinator.scientific_calls import _bytes
    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
    from pca_research_agent.providers.openai_responses import ProviderCallStore
    from pca_research_agent.providers.subscription_receipts import source_model, source_output
    from pca_research_agent.review.prompts import scientific_review_provider_input_payload

    control = TaskBudgetControlStore(runs_root)
    confirmation = control.confirmed_boundary(task_id)
    graph = research_question_graph_from_payload(
        confirmation["packet"]["front_door"]["research_question_graph"],
    )
    rows = [r for r in control.model_calls(task_id)
            if r["reservation"]["stage"] == "scientific_review"]
    result = {"task_id": task_id, "graph_id": graph.graph_id,
              "confirmation_packet_sha256": confirmation["packet_sha256"],
              "read_only": True, "live_execution_started": False,
              "report_authorized": False, "research_task_completed": False,
              "automatic_retry": False, "recorded_review_calls": len(rows)}
    if not rows:
        return {**result, "status": "NO_RECORDED_REVIEW"}
    if any(r["settlement"] is None for r in rows):
        return {**result, "status": "UNRESOLVED_REVIEW_CALL",
                "next_action": "Inspect the pending native receipt; do not retry."}
    successful = [r for r in rows if r["settlement"]["outcome"] == "SUCCESS"
                  and not r["settlement"]["breaches"]]
    if len(successful) != 1:
        raise ValueError("Review inspection requires exactly one successful settled receipt")
    row = successful[0]
    call_id = row["request"]["call_id"]
    bundle = ProviderCallStore(runs_root).load(task_id=task_id, call_id=call_id)
    expected = scientific_review_provider_input_payload(
        graph.to_dict(), confirmed_delivery_context=confirmed_review_context(
            confirmation["packet"], confirmation=confirmation),
    )
    if (row["reservation"]["work_unit_id"] != graph.graph_id
            or bundle.receipt_artifact != row["receipt_artifact"]
            or _bytes(bundle.request) != _bytes(row["request"])
            or _bytes(bundle.request["input_payload"]) != _bytes(expected)
            or bundle.receipt.operation != "scientific_review"
            or bundle.receipt.status != "SUCCESS"
            or source_model(bundle) != bundle.receipt.model_requested
            or _bytes(source_output(bundle)) != _bytes(bundle.outcome["parsed_output"])):
        raise ValueError("Recorded review differs from confirmed source evidence")

    class RecordedCandidate:
        def review_question_graph(self, payload):
            return bundle.outcome["parsed_output"]

    result.update(provider_call_id=call_id, provider_receipt_artifact=bundle.receipt_artifact)
    try:
        review = ScientificReviewer(RecordedCandidate()).review(graph)
    except ScientificReviewError as error:
        return {**result, "status": "INVALID_SCIENTIFIC_REVIEW_OUTPUT",
                "validation_error": str(error), "scientific_verdict_valid": False,
                "next_action": "Resolve the review contract failure; do not treat raw output as approval."}
    return {**result, "status": review.status.value, "scientific_verdict_valid": True,
            "scientific_review": review.to_dict()}


def review_confirmed_task_graph(caller: BudgetedScientificCaller) -> dict:
    confirmation = caller.control.confirmed_boundary(caller.task_id)
    graph = research_question_graph_from_payload(
        confirmation["packet"]["front_door"]["research_question_graph"],
    )
    result = caller.execute("scientific_review", scientific_review_request_payload(
        graph.to_dict(), confirmed_delivery_context=confirmed_review_context(
            confirmation["packet"], confirmation=confirmation)))

    class RecordedCandidate:
        def review_question_graph(self, payload):
            return result.output.payload

    try:
        review = ScientificReviewer(RecordedCandidate()).review(graph)
    except ScientificReviewError as error:
        # A settled provider call is not an accepted scientific verdict. Keep
        # its receipt for inspection/replay without synthesizing a correction.
        return {"status": "INVALID_SCIENTIFIC_REVIEW_OUTPUT",
                "validation_error": str(error), "provider_call_id": result.call_id,
                "provider_receipt_artifact": result.output.receipt_artifact,
                "decomposition_bundle_id": None, "bundle_manifest_artifact": None,
                "can_enter_claim_ledger": False, "report_authorized": False,
                "automatic_retry": False, "research_task_completed": False}
    response = {"status": review.status.value, "scientific_review": review.to_dict(),
                "provider_call_id": result.call_id,
                "provider_receipt_artifact": result.output.receipt_artifact,
                "decomposition_bundle_id": None, "bundle_manifest_artifact": None,
                "can_enter_claim_ledger": False, "report_authorized": False}
    if review.status is not ScientificReviewStatus.APPROVED:
        return response
    bundle = TaskDecompositionBundleStore(caller.root).persist(
        task_id=caller.task_id, intent=graph.intent, question_graph=graph,
        scientific_review=review, source_type=DecompositionBundleSourceType.LIVE_PIPELINE,
        scientific_review_provider_call_id=result.call_id, allow_existing=True,
    )
    response["decomposition_bundle_id"] = bundle.decomposition_bundle_id
    response["bundle_manifest_artifact"] = bundle.manifest_artifact
    return response
