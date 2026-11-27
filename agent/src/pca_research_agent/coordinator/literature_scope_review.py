"""Exact native boundary binding for D-249, without full-graph approval."""

from pca_research_agent.coordinator.task_boundary_confirmation import (
    validate_confirmation,
)
from pca_research_agent.review.literature_scope import (
    literature_scope_review_request,
    validate_literature_scope_review,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def confirmed_literature_review_request(confirmation, *, runs_root):
    validate_confirmation(confirmation, runs_root=runs_root)
    packet = confirmation["packet"]
    if packet["schema_version"] != "1.7.0":
        raise ValueError("Literature-only review requires an explicit new confirmed boundary")
    request = literature_scope_review_request(
        packet["front_door"]["research_question_graph"], packet["delivery_scope"],
        task_boundary=packet["front_door"]["task_boundary"],
    )
    request["confirmation_binding"] = {
        "task_id": confirmation["task_id"], "packet_sha256": confirmation["packet_sha256"],
        "researcher_id": confirmation["researcher_id"], "decision": confirmation["decision"],
    }
    return request


def review_confirmed_literature_scope(caller):
    confirmation = caller.control.confirmed_boundary(caller.task_id)
    request = confirmed_literature_review_request(confirmation, runs_root=caller.root)
    result = caller.execute("literature_scope_review", request)
    return load_confirmed_literature_review(runs_root=caller.root, task_id=caller.task_id,
                                           call_id=result.call_id)


def load_confirmed_literature_review(*, runs_root, task_id, call_id):
    """Read one settled exact native review; never issue or repair a model call."""
    from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
    from pca_research_agent.providers.openai_responses import ProviderCallStore
    from pca_research_agent.providers.subscription_receipts import source_model, source_output

    control = TaskBudgetControlStore(runs_root)
    confirmation = control.confirmed_boundary(task_id)
    request = confirmed_literature_review_request(confirmation, runs_root=runs_root)
    rows = [row for row in control.model_calls(task_id) if row["request"]["call_id"] == call_id]
    if len(rows) != 1 or rows[0]["settlement"] is None:
        raise ValueError("Scoped review requires one settled native call")
    row = rows[0]
    bundle = ProviderCallStore(runs_root).load(task_id=task_id, call_id=call_id)

    def encoded(value):
        return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid scoped receipt")

    if (row["settlement"]["outcome"] != "SUCCESS" or row["settlement"]["breaches"]
            or row["reservation"]["stage"] != "literature_scope_review"
            or row["reservation"]["work_unit_id"] != request["target_sha256"]
            or row["receipt_artifact"] != bundle.receipt_artifact
            or encoded(row["request"]) != encoded(bundle.request)
            or encoded(bundle.request["input_payload"]) != encoded(request)
            or bundle.receipt.operation != "literature_scope_review"
            or bundle.receipt.status != "SUCCESS"
            or source_model(bundle) != bundle.receipt.model_requested
            or encoded(source_output(bundle)) != encoded(bundle.outcome["parsed_output"])):
        raise ValueError("Scoped review receipt differs from its confirmed native sources")
    packet = confirmation["packet"]
    verdict = validate_literature_scope_review(
        packet["front_door"]["research_question_graph"], packet["delivery_scope"], bundle.outcome["parsed_output"],
        task_boundary=packet["front_door"]["task_boundary"],
    )
    return {**verdict, "provider_call_id": call_id,
            "provider_receipt_artifact": bundle.receipt_artifact,
            "confirmation_packet_sha256": confirmation["packet_sha256"]}
