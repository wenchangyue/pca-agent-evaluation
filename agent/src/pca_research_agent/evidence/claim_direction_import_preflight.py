"""Read-only historical source audit, never scientific-result admission.

The supported source is a real managed Proposal followed by a bound Review
failure. No approved-result content mapping or coverage credit is inferred.
Current Registry compatibility and downstream admission remain separate gates.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any

# Bootstrap the normal Coordinator import path before its evidence child Stores.
from pca_research_agent.coordinator import ResearchTaskControlStore
from pca_research_agent.coordinator.models import ControlAction
from pca_research_agent.coordinator.store import control_event_sha256
from pca_research_agent.evidence.managed_claim_direction_attempts import (
    ClaimDirectionRejectedAttemptBundle,
)
from pca_research_agent.evidence.managed_claim_direction_failure import (
    build_claim_direction_failure_terminal,
)
from pca_research_agent.evidence.managed_claim_direction_results import (
    ManagedClaimDirectionProposalBundleStore,
)


class ClaimDirectionImportPreflightError(ValueError):
    """Source cannot support even the bounded, non-admitting readiness audit."""


def inspect_failed_claim_direction_source(runs_root: Path, task_id: str) -> dict[str, Any]:
    """Verify one closed source chain and record zero contribution to coverage.

    Does not write a WorkNode event, coverage epoch, ClaimLedger or report. The
    returned accounting describes this source's import contribution only; it is
    not a replacement for the task's native coverage adjudication.
    """
    root = runs_root.expanduser().resolve()
    verified: dict[str, str] = {}

    def read_reference(reference: dict[str, Any]) -> Any:
        relative = Path(reference["relative_path"])
        if (not relative.parts or relative.is_absolute() or ".." in relative.parts
                or relative.parts[0] != task_id):
            raise ClaimDirectionImportPreflightError("Cross-task or unsafe source path")
        path = root
        for component in relative.parts:
            path /= component
            if path.is_symlink():
                raise ClaimDirectionImportPreflightError("Source path contains a symlink")
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(descriptor, "rb") as handle:
            metadata = os.fstat(handle.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
                raise ClaimDirectionImportPreflightError("Source must be a single-link regular file")
            content = handle.read()
        digest = hashlib.sha256(content).hexdigest()
        if (digest != reference["sha256"] or len(content) != reference["byte_size"]
                or reference.get("media_type") != "application/json"):
            raise ClaimDirectionImportPreflightError("Source artifact hash or size differs")
        verified[relative.as_posix()] = digest
        return json.loads(content)

    def verify_references(value: Any) -> None:
        if isinstance(value, dict):
            if {"relative_path", "sha256", "byte_size"}.issubset(value):
                read_reference(value)
            for item in value.values():
                verify_references(item)
        elif isinstance(value, list):
            for item in value:
                verify_references(item)

    # Hold the authoritative control read lock across the entire source audit.
    with ResearchTaskControlStore(root).read_state(task_id) as state:
        failure_bindings = [event for event in state.events
                            if event.child_result_type == "claim_direction_attempt_failure_terminal"]
        if (len(failure_bindings) != 1 or state.pending_action_intent is not None
                or failure_bindings[0] != state.events[-1]):
            raise ClaimDirectionImportPreflightError(
                "Requires one closed Review failure; approved-result mapping is unimplemented"
            )
        failure_binding = failure_bindings[0]
        failure = read_reference(failure_binding.child_artifact)
        if failure["source_action_type"] != ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value:
            raise ClaimDirectionImportPreflightError("Source is not a managed Review failure")
        proposal_id = failure["claim_direction_proposal_bundle_id"]
        proposal_bindings = [event for event in state.events
                             if event.child_result_id == proposal_id
                             and event.child_result_type == "managed_claim_direction_proposal_bundle"]
        if len(proposal_bindings) != 1:
            raise ClaimDirectionImportPreflightError("Missing exact Proposal control binding")
        proposal_intents = [event for event in state.events
                            if event.event_id == proposal_bindings[0].source_action_intent_event_id
                            and event.action_type is ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL]
        if len(proposal_intents) != 1:
            raise ClaimDirectionImportPreflightError("Proposal binding lacks its exact intent")
        read_reference(proposal_bindings[0].child_artifact)
        stored = ManagedClaimDirectionProposalBundleStore(root).load(
            task_id=task_id, bundle_id=proposal_id,
        )
        if stored.artifact_index_artifact != proposal_bindings[0].child_artifact:
            raise ClaimDirectionImportPreflightError("Proposal source index binding differs")
        proposal = stored.bundle
        proposal_intent = proposal_intents[0]
        if (
            proposal["source_action_intent_event_id"] != proposal_intent.event_id
            or proposal["source_action_intent_sha256"] != control_event_sha256(proposal_intent)
            or proposal["action_key_sha256"] != proposal_intent.action_key_sha256
            or proposal["model_action_request_artifact"] != proposal_intent.model_action_request_artifact
        ):
            raise ClaimDirectionImportPreflightError("Proposal provenance differs from its intent")
        read_reference(stored.bundle_artifact)
        verify_references(proposal)
        verify_references(failure)
        intents = [event for event in state.events
                   if event.event_id == failure["source_action_intent_event_id"]]
        if len(intents) != 1:
            raise ClaimDirectionImportPreflightError("Missing exact Review intent")
        request = read_reference(failure["model_action_request_artifact"])
        rejections = [ClaimDirectionRejectedAttemptBundle(
            read_reference(row["rejection_artifact"]),
            row["rejection_artifact"], row["output_artifact"],
        ) for row in failure["rejected_attempt_index"]]
        rebuilt = build_claim_direction_failure_terminal(
            source_action_intent=intents[0], request=request,
            request_artifact=failure["model_action_request_artifact"],
            inner_direction_workflow_ids=failure["inner_direction_workflow_ids"],
            rejected_attempts=rejections, failure_class=failure["failure_class"],
            failure_reason=failure["failure_reason"], confirmation=failure["confirmation"],
            recorded_at_utc=failure["recorded_at_utc"],
        )
        if rebuilt != failure:
            raise ClaimDirectionImportPreflightError("Review failure differs from native reconstruction")
        for key in (
            "task_id", "control_session_id", "claim_direction_entry_id",
            "claim_direction_access_decision_id", "claim_direction_execution_release_sha256",
            "batch_digest", "inner_direction_workflow_ids", "claim_direction_proposal_bundle_id",
        ):
            if proposal[key] != failure[key]:
                raise ClaimDirectionImportPreflightError(f"Proposal/Review binding differs: {key}")
        if proposal["control_session_id"] != state.session.control_session_id:
            raise ClaimDirectionImportPreflightError("Source belongs to another control session")
        if any(proposal[key] is not False or failure[key] is not False for key in (
            "can_enter_claim_ledger", "claim_direction_executed", "truth_assessed",
        )):
            raise ClaimDirectionImportPreflightError("Unapproved source claims scientific authority")
        return {
            "status": "PENDING_REAL_CLAIM_DIRECTION",
            "scope": "HISTORICAL_SOURCE_AUDIT_NOT_RUNTIME_ADMISSION",
            "task_id": task_id,
            "control_revision": state.control_revision,
            "control_head_sha256": control_event_sha256(state.events[-1]),
            "proposal_artifact": stored.bundle_artifact,
            "failure_artifact": failure_binding.child_artifact,
            "proposal_attempt_id": proposal["claim_direction_attempt_id"],
            "review_attempt_id": failure["claim_direction_attempt_id"],
            "proposal_model_provenance": proposal["proposal_model_provenance"],
            "proposal_host_assertion": proposal["proposal_host_assertion"],
            "observed_pair_count": proposal["pair_count"],
            "observed_inner_workflow_count": len(proposal["inner_direction_workflow_ids"]),
            "verified_reference_sha256": verified,
            "source_integrity_verified": True,
            "current_registry_admission_verified": False,
            "approved_happy_path_available": False,
            "coverage_accounting": {
                "admitted_result_count": 0,
                "credited_work_node_ids": [], "credited_delivery_keys": [],
                "native_coverage_modified": False,
                "blocker": "PENDING_REAL_CLAIM_DIRECTION",
            },
            "permissions": {
                "import_into_claim_ledger": False, "import_into_report": False,
                "complete_work_node": False, "complete_research_task": False,
            },
        }
