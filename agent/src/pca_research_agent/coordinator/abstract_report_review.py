"""Native budgeted report review; no model-authored researcher approval."""

from datetime import datetime

from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.providers.openai_responses import ProviderCallStore
from pca_research_agent.providers.scientific_contracts import (
    RUNTIME_FIELDS,
    scientific_provider_input,
)
from pca_research_agent.providers.scientific_receipts import materialize_scientific_output
from pca_research_agent.runtime.events import RunEventOutcome, RunStage
from pca_research_agent.task_completion.abstract_report_review import (
    _request_from_verified_packet,
    _validate_candidate_for_request,
    build_review_request,
)
from pca_research_agent.task_completion.report_workflow import (
    ResearchTaskReportWorkflow,
    _verify_stage_event,
)

OPERATION = "abstract_report_review"
ARTIFACT = "abstract_report_scientific_review"
STAGE = RunStage.FULL_RESEARCH_TASK_REPORT_INDEPENDENTLY_REVIEWED


def verify_review_source(*, root, task_id, workflow_id, payload):
    """Reconstruct exact report, model receipt and budget settlement on every read."""
    owner = ResearchTaskReportWorkflow(root)
    prepared = owner.load_abstract_review(task_id=task_id, workflow_id=workflow_id)
    request = _request_from_verified_packet(prepared)
    rows = [row for row in TaskBudgetControlStore(root).model_calls(task_id)
            if row["reservation"]["stage"] == OPERATION
            and row["reservation"]["work_unit_id"] == workflow_id]
    if not rows or any(row["settlement"] is None or row["settlement"]["breaches"] for row in rows):
        raise ValueError("Report review has unresolved or breached model accounting")
    successful = [row for row in rows if row["settlement"]["outcome"] == "SUCCESS"]
    if len(successful) != 1:
        raise ValueError("Report review requires exactly one successful native receipt")
    row = successful[0]
    store = ProviderCallStore(root)
    bundle = store.load(task_id=task_id, call_id=row["request"]["call_id"])
    if (encoded(bundle.request) != encoded(row["request"])
            or bundle.receipt_artifact != row["receipt_artifact"]
            or encoded(bundle.request["input_payload"]) != encoded(scientific_provider_input(OPERATION, request))
            or datetime.fromisoformat(bundle.receipt.started_at_utc)
            < datetime.fromisoformat(prepared["packet"]["prepared_at_utc"])):
        raise ValueError("Report review differs from exact source or preparation order")
    output = materialize_scientific_output(store, task_id=task_id, call_id=bundle.receipt.call_id)
    if (encoded(payload) != encoded(output.payload)
            or output.independence_assurance != "STATELESS_REVIEW_OF_DETERMINISTIC_REPORT"
            or output.proposal_receipt_artifact is not None):
        raise ValueError("Report review differs from stateless provider output")
    _validate_candidate_for_request(
        {key: value for key, value in payload.items() if key not in RUNTIME_FIELDS}, request,
    )
    return bundle.receipt_artifact, bundle.receipt.completed_at_utc


def load_review(owner, *, task_id, workflow_id):
    payload = owner.store.load_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=ARTIFACT)
    source, completed_at = verify_review_source(root=owner.store.root, task_id=task_id, workflow_id=workflow_id, payload=payload)
    ref = owner.store.reference(owner.store.stage_path(task_id=task_id, workflow_id=workflow_id,
                                                       artifact_type=ARTIFACT), artifact_type=ARTIFACT)
    event = _verify_stage_event(owner._events, task_id=task_id, workflow_id=workflow_id,
                                stage=STAGE, expected_sha256=ref["sha256"])
    if datetime.fromisoformat(event.occurred_at_utc) < datetime.fromisoformat(completed_at):
        raise ValueError("Report review event precedes its actual provider receipt")
    return {"status": "AWAITING_RESEARCHER_REPORT_REVIEW" if payload["action"] == "APPROVE"
                      else "REPORT_REVIEW_" + payload["action"],
            "workflow_id": workflow_id, "review": payload, "review_artifact": ref,
            "provider_receipt_artifact": source,
            "report_authorized": False, "research_task_completed": False}


def review_abstract_report(caller, *, plan_id):
    owner = ResearchTaskReportWorkflow(caller.root)
    prepared = owner.prepare_abstract_review(task_id=caller.task_id, plan_id=plan_id)
    if prepared["status"] == "NO_REPORT_AWAITING_RESEARCHER_REVIEW":
        return prepared
    wid = prepared["packet"]["workflow_id"]
    request = build_review_request(owner, task_id=caller.task_id, workflow_id=wid)
    result = caller.execute(OPERATION, request)
    payload = result.output.payload
    ref = owner.store.write_stage(task_id=caller.task_id, workflow_id=wid,
                                  artifact_type=ARTIFACT, payload=payload)
    owner._events.append(task_id=caller.task_id, workflow_id=wid, stage=STAGE,
                          # PASS records successful review processing, not scientific approval.
                          outcome=RunEventOutcome.PASS,
                          idempotency_key=f"{wid}:abstract:independent-review", payload_sha256=ref["sha256"])
    return load_review(owner, task_id=caller.task_id, workflow_id=wid)
