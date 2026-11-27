"""Typed abstract report inputs persisted by the existing report workflow.

This adapter records preparation and deterministic checks only. Independent
review and the researcher's final decision cannot be synthesized by this code.
"""

import hashlib

from pca_research_agent.coordinator.scientific_receipt_audit import encoded
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.reporting.abstract_report_view import (
    _render,
    build_abstract_report_view,
)
from pca_research_agent.runtime.events import RunEventOutcome, RunStage

ARTIFACT = "abstract_report_review_packet"
CHECKS = ["NATIVE_SOURCE_RECONSTRUCTION", "CONTROLLED_CLASSIFICATIONS_ONLY",
          "COMPLETE_EXCLUSIONS_AND_SCOPE", "SOURCE_TEXT_ESCAPED"]


def _identity(view, markdown):
    basis = {"contract": "ABSTRACT_REPORT_REVIEW_V1", "view": view, "markdown": markdown}
    return "research_task_report_workflow_" + hashlib.sha256(encoded(basis)).hexdigest()[:16]


def _build(*, root, task_id, plan_id, reference, prepared_at):
    from pca_research_agent.task_completion.report_workflow import _parse_utc

    prepared = _parse_utc(prepared_at)
    view = build_abstract_report_view(runs_root=root, task_id=task_id, plan_id=plan_id,
                                      ledger_reference=reference)
    if any(prepared < _parse_utc(row["admitted_at_utc"]) for row in view["classifications"]):
        raise ValueError("Report preparation precedes verified ledger admission")
    with TaskBudgetControlStore(root).read_state(task_id) as state:
        times = {event.event_id: _parse_utc(event.occurred_at_utc) for event in state.events}
    if any(prepared < times[row["event_id"]] for row in view["coverage"]["outcome_sources"]):
        raise ValueError("Report preparation precedes its journal-bound outcomes")
    # This view was reconstructed above, in this call; do not repeat the same
    # source traversal. Public arbitrary-view rendering still revalidates it.
    markdown = _render(view)
    return {"schema_version": "1.0.0", "task_id": task_id, "plan_id": plan_id,
            "workflow_id": _identity(view, markdown), "prepared_at_utc": prepared_at,
            "view": view, "markdown": markdown,
            "deterministic_checks": [{"check_id": name, "status": "PASS"} for name in CHECKS],
            "report_authorized": False, "task_completion_authorized": False}


def validate_packet(root, packet):
    """Exact source reconstruction is required at both native write and read."""
    expected = _build(root=root, task_id=packet["task_id"], plan_id=packet["plan_id"],
                      reference=packet["view"]["ledger_artifact"], prepared_at=packet["prepared_at_utc"])
    if encoded(packet) != encoded(expected):
        raise ValueError("Abstract review packet differs from current native sources")


def _stages(packet):
    stages = [RunStage.REPORT_WRITING_INPUTS_VERIFIED]
    if packet["view"]["classifications"]:
        stages += [RunStage.FULL_RESEARCH_TASK_REPORT_PROPOSED,
                   RunStage.FULL_RESEARCH_TASK_REPORT_SEMANTICALLY_CHECKED]
    return stages


def load_packet(owner, *, task_id, workflow_id):
    """Read source-verified input and verify each native preparation event."""
    from pca_research_agent.task_completion.report_workflow import (
        ResearchTaskReportWorkflowError,
        _parse_utc,
        _verify_stage_event,
    )

    packet = owner.store.load_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=ARTIFACT)
    if packet["task_id"] != task_id or packet["workflow_id"] != workflow_id:
        raise ResearchTaskReportWorkflowError("Abstract packet identity differs from its native path")
    ref = owner.store.reference(owner.store.stage_path(task_id=task_id, workflow_id=workflow_id,
                                                       artifact_type=ARTIFACT), artifact_type=ARTIFACT)
    for stage in _stages(packet):
        event = _verify_stage_event(owner._events, task_id=task_id, workflow_id=workflow_id,
                                    stage=stage, expected_sha256=ref["sha256"])
        if _parse_utc(event.occurred_at_utc) < _parse_utc(packet["prepared_at_utc"]):
            raise ResearchTaskReportWorkflowError("Report event precedes its source packet")
    return {"packet": packet, "packet_artifact": ref,
            "run_state": owner._events.state(task_id=task_id, workflow_id=workflow_id).to_dict(),
            "status": ("AWAITING_INDEPENDENT_REPORT_REVIEW" if packet["view"]["classifications"]
                       else "NO_REPORT_AWAITING_RESEARCHER_REVIEW"),
            "report_authorized": False, "research_task_completed": False}


def prepare_packet(owner, *, task_id, plan_id):
    """Idempotently capture a controlled proposal in the native report owner."""
    from pca_research_agent.task_completion.report_workflow import _timestamp

    preview = owner.preview_abstract_report(task_id=task_id, plan_id=plan_id)
    # Display-only explanations must not change the persisted report identity.
    # _build uses this same canonical body; old packets retain their identity.
    workflow_id = _identity(preview["view"], _render(preview["view"]))
    path = owner.store.stage_path(task_id=task_id, workflow_id=workflow_id, artifact_type=ARTIFACT)
    if path.exists() or path.is_symlink():
        # load_stage refuses a malformed or linked artifact; never overwrite it.
        packet = owner.store.load_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=ARTIFACT)
    else:
        packet = _build(root=owner.store.root, task_id=task_id, plan_id=plan_id,
                        reference=preview["view"]["ledger_artifact"], prepared_at=_timestamp(owner._now()))
    ref = owner.store.write_stage(task_id=task_id, workflow_id=workflow_id,
                                  artifact_type=ARTIFACT, payload=packet)
    for stage in _stages(packet):
        owner._events.append(task_id=task_id, workflow_id=workflow_id, stage=stage,
                             outcome=RunEventOutcome.PASS,
                             idempotency_key=f"{workflow_id}:abstract:{stage.value}",
                             payload_sha256=ref["sha256"])
    return load_packet(owner, task_id=task_id, workflow_id=workflow_id)
