"""Reconstruct scientific model inputs from native, hash-verified artifacts.

Source integrity is distinct from graph/scope approval and transport authority.
The task-level caller must still enforce those before starting a live request.
"""

from pathlib import Path

from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.claim_direction import PubMedClaimDirectionWorkflow
from pca_research_agent.evidence.explicit_claim import PubMedExplicitClaimBindingWorkflow
from pca_research_agent.evidence.relevance import (
    PubMedRelevanceWorkflow,
    relevance_blind_review_model_request,
    relevance_proposal_model_request,
)
from pca_research_agent.evidence.relevance_models import RelevanceAbstractSnapshot
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def validate_native_scientific_request(*, runs_root: Path, task_id: str,
                                       operation: str, request: dict) -> RelevanceAbstractSnapshot:
    workflow_id = request["task_context"]["workflow_id"]
    relevance_id = workflow_id
    if operation in {"pubmed_relevance_proposal", "pubmed_relevance_blind_review"}:
        snapshot = PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(runs_root)).prepared_snapshot(
            task_id=task_id, workflow_id=workflow_id,
        )
        expected = (relevance_proposal_model_request(snapshot) if operation == "pubmed_relevance_proposal"
                    else relevance_blind_review_model_request(snapshot))
    elif operation in {"explicit_claim_proposal", "explicit_claim_review"}:
        workflow = PubMedExplicitClaimBindingWorkflow(runs_root=runs_root)
        method = workflow.prepare_proposal_request if operation == "explicit_claim_proposal" else workflow.prepare_review_request
        expected = method(task_id=task_id, workflow_id=workflow_id)["model_request"]
        relevance_id = workflow.source_relevance_workflow_id(task_id=task_id, workflow_id=workflow_id)
    elif operation in {"pubmed_claim_direction_proposal", "pubmed_claim_direction_review"}:
        workflow = PubMedClaimDirectionWorkflow(runs_root=runs_root)
        expected = workflow.prepared_model_request(
            task_id=task_id, workflow_id=workflow_id, review=operation == "pubmed_claim_direction_review",
        )
        relevance_id = workflow.source_relevance_workflow_id(task_id=task_id, workflow_id=workflow_id)
    else:
        raise ValueError("Unsupported native scientific operation")

    def encoded(value):
        return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid scientific request")

    if encoded(expected) != encoded(request):
        raise ValueError("Scientific request differs from its verified native sources")
    return PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(runs_root)).prepared_snapshot(
        task_id=task_id, workflow_id=relevance_id,
    )
