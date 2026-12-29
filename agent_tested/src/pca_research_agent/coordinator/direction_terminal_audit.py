"""Read-only source reconstruction for task-route direction terminals."""

import hashlib

from pca_research_agent.evidence.claim_direction import (
    ClaimDirectionWorkflowStore,
    PubMedClaimDirectionWorkflow,
    _payload_sha256,
    _validate_proposal,
    _validate_review,
    final_direction_records,
)
from pca_research_agent.evidence.claim_direction_models import (
    ClaimDirectionManifest,
    ClaimDirectionProposal,
    ClaimDirectionScientificReview,
)
from pca_research_agent.runtime.events import RunEventOutcome, RunEventStore, RunStage


def verify_native_terminal(*, root, payload, kind):
    """Require an exact finalized native event, not a pre-terminal disk artifact."""
    status = payload["status"]
    if kind == "RELEVANCE":
        from pca_research_agent.evidence.relevance import _payload_sha256 as native_hash
    elif kind in {"EXPLICIT_CLAIMS", "CLAIM_DIRECTION"}:
        native_hash = _payload_sha256
    else:
        raise ValueError("Unsupported native scientific terminal kind")
    if status not in {"APPROVED", "APPROVED_WITH_EXCLUSIONS", "BLOCKED"}:
        raise ValueError("Unsupported native scientific terminal status")
    store = RunEventStore(root)
    task, workflow = payload["task_id"], payload["workflow_id"]
    events = store.events(task_id=task, workflow_id=workflow)
    terminal = [e for e in events if e.stage in {RunStage.APPROVED, RunStage.BLOCKED}
                and e.outcome is RunEventOutcome.PASS]
    expected_stage = RunStage.BLOCKED if status == "BLOCKED" else RunStage.APPROVED
    expected_path = store._event_log_path(task, workflow).relative_to(root).as_posix()
    if (len(terminal) != 1 or terminal[0].stage is not expected_stage
            or terminal[0].payload_sha256 != native_hash(payload)
            or payload["run_event_log_relative_path"] != expected_path):
        raise ValueError("Scientific terminal differs from its native completion event")


def verify_task_direction_terminal(*, root, manifest):
    manifest = ClaimDirectionManifest.from_dict(manifest.to_dict())
    if manifest.schema_version != "1.2.0":
        raise ValueError("Task outcome requires quantity-audited direction v1.2")
    task, workflow = manifest.task_id, manifest.workflow_id
    store = ClaimDirectionWorkflowStore(root)
    context = PubMedClaimDirectionWorkflow(runs_root=root)._load_context(task_id=task, workflow_id=workflow)
    stages = {
        "claim_direction_context": RunStage.EXPLICIT_CLAIM_APPROVED,
        "claim_direction_proposal": RunStage.CLAIM_DIRECTION_PROPOSED,
        "claim_direction_check": RunStage.CLAIM_DIRECTION_CHECKED,
        "claim_direction_scientific_review": RunStage.CLAIM_DIRECTION_REVIEWED,
    }
    events = RunEventStore(root).events(task_id=task, workflow_id=workflow)
    payloads, matched = {}, {}
    for kind, stage in stages.items():
        payload = store.load_stage(task_id=task, workflow_id=workflow, artifact_type=kind)
        matches = [e for e in events if e.stage is stage and e.outcome is RunEventOutcome.PASS]
        if len(matches) != 1 or matches[0].payload_sha256 != _payload_sha256(payload):
            raise ValueError("Direction terminal differs from native stage events")
        payloads[kind], matched[kind] = payload, matches[0]
    proposal = ClaimDirectionProposal.from_dict(payloads["claim_direction_proposal"])
    review = ClaimDirectionScientificReview.from_dict(payloads["claim_direction_scientific_review"])
    _validate_proposal(context, proposal)
    _validate_review(context, proposal, review)
    expected_id = "direction_screening_" + hashlib.sha256(
        f"{workflow}:{_payload_sha256(review.to_dict())}".encode(),
    ).hexdigest()[:16]
    if (manifest.records != final_direction_records(context, proposal, review)
            or manifest.direction_screening_id != expected_id
            or manifest.proposal_model_provenance != proposal.model_provenance
            or manifest.review_model_provenance != review.model_provenance
            or manifest.reviewed_at_utc != matched["claim_direction_scientific_review"].occurred_at_utc):
        raise ValueError("Direction terminal does not reconstruct from reviewed source records")
    verify_native_terminal(root=root, payload=manifest.to_dict(), kind="CLAIM_DIRECTION")
