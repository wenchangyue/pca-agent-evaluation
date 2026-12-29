"""Read-only scientific receipt audit; not plan completion or report authority."""

from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.claim_direction import (
    ClaimDirectionWorkflowStore,
    PubMedClaimDirectionWorkflow,
)
from pca_research_agent.evidence.explicit_claim import (
    ExplicitClaimBindingStore,
    PubMedExplicitClaimBindingWorkflow,
)
from pca_research_agent.evidence.relevance import (
    PubMedRelevanceWorkflow,
    RelevanceWorkflowStore,
    relevance_blind_review_model_request,
    relevance_proposal_model_request,
)
from pca_research_agent.evidence.relevance_blind_assessment import (
    RelevanceBlindScientificAssessment,
    map_blind_assessment_to_scientific_review,
    validate_blind_assessment,
)
from pca_research_agent.evidence.relevance_models import RelevanceProposal
from pca_research_agent.providers.openai_responses import ProviderCallStore
from pca_research_agent.providers.scientific_contracts import scientific_provider_input
from pca_research_agent.providers.scientific_receipts import materialize_scientific_output
from pca_research_agent.runtime.store_primitives import canonical_json_bytes

PAIRS = {
    "RELEVANCE": ("pubmed_relevance_proposal", "pubmed_relevance_blind_review"),
    "EXPLICIT_CLAIMS": ("explicit_claim_proposal", "explicit_claim_review"),
    "CLAIM_DIRECTION": ("pubmed_claim_direction_proposal", "pubmed_claim_direction_review"),
}


def encoded(value):
    return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid audit input")


def audit_from_journal(*, root, task_id, workflow_id, stage):
    return audit_pair(root=root, task_id=task_id, workflow_id=workflow_id, stage=stage,
                      model_rows=TaskBudgetControlStore(root).model_calls(task_id))


def audit_pair(*, root, task_id, workflow_id, stage, model_rows):
    """Caller must supply rows from a verified native journal prefix.

    Reconstruct exact native inputs and outputs, including blind-review mapping.
    Does not decide scientific validity, terminal completion or future permission.
    """
    providers = ProviderCallStore(root)
    expected, native_store, proposal_type, review_type, snapshot = _native(root, task_id, workflow_id, stage)
    outputs, references, attempts = [], [], {}
    proposal_id = None
    for operation, native_request in zip(PAIRS[stage], expected, strict=True):
        rows = [r for r in model_rows if r["reservation"]["stage"] == operation
                and r["reservation"]["work_unit_id"] == workflow_id]
        if not rows or any(r["settlement"] is None or r["settlement"]["breaches"] for r in rows):
            raise ValueError("Stage receipt is unresolved or breached")
        successful = [r for r in rows if r["settlement"]["outcome"] == "SUCCESS"]
        if len(successful) != 1:
            raise ValueError("Stage requires exactly one successful receipt per operation")
        row = successful[0]
        call_id = row["request"]["call_id"]
        bundle = providers.load(task_id=task_id, call_id=call_id)
        if (bundle.receipt_artifact != row["receipt_artifact"]
                or encoded(bundle.request) != encoded(row["request"])
                or encoded(bundle.request["input_payload"]) != encoded(scientific_provider_input(operation, native_request))):
            raise ValueError("Stage request or receipt differs from its exact native source")
        output = materialize_scientific_output(providers, task_id=task_id, call_id=call_id,
                                              proposal_call_id=proposal_id)
        outputs.append(output.payload)
        references.append(output.receipt_artifact)
        attempts[operation] = len(rows)
        proposal_id = call_id
    if stage == "RELEVANCE":
        # The native workflow persists its typed proposal (e.g. confidence 1
        # becomes 1.0). Reconstruct that exact representation, not raw JSON.
        # Provider request/receipt bytes above remain strictly verified.
        outputs[0] = RelevanceProposal.from_dict(outputs[0]).to_dict()
        assessment = RelevanceBlindScientificAssessment.from_dict(outputs[1])
        validate_blind_assessment(snapshot=snapshot, assessment=assessment)
        outputs[1] = map_blind_assessment_to_scientific_review(
            proposal=RelevanceProposal.from_dict(outputs[0]), assessment=assessment,
        ).to_dict()
    for artifact_type, output in zip((proposal_type, review_type), outputs, strict=True):
        stored = native_store.load_stage(task_id=task_id, workflow_id=workflow_id, artifact_type=artifact_type)
        if encoded(stored) != encoded(output):
            raise ValueError("Native scientific stage differs from recorded provider output")
    return {"stage": stage, "workflow_id": workflow_id, "receipt_artifacts": references,
            "operation_attempt_counts": attempts, "status": "EXACT_PROVIDER_SOURCE_MATCH",
            "scientific_validity_assessed": False, "plan_completion_authorized": False,
            "report_authorized": False}


def _native(root, task, workflow_id, stage):
    if stage == "RELEVANCE":
        workflow = PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(root))
        snapshot = workflow.prepared_snapshot(task_id=task, workflow_id=workflow_id)
        return ((relevance_proposal_model_request(snapshot), relevance_blind_review_model_request(snapshot)),
                RelevanceWorkflowStore(root), "relevance_proposal", "scientific_review", snapshot)
    if stage == "EXPLICIT_CLAIMS":
        workflow = PubMedExplicitClaimBindingWorkflow(runs_root=root)
        return ((workflow.prepare_proposal_request(task_id=task, workflow_id=workflow_id)["model_request"],
                 workflow.prepare_review_request(task_id=task, workflow_id=workflow_id)["model_request"]),
                ExplicitClaimBindingStore(root), "explicit_claim_proposal", "explicit_claim_review", None)
    if stage == "CLAIM_DIRECTION":
        workflow = PubMedClaimDirectionWorkflow(runs_root=root)
        return ((workflow.prepared_model_request(task_id=task, workflow_id=workflow_id),
                 workflow.prepared_model_request(task_id=task, workflow_id=workflow_id, review=True)),
                ClaimDirectionWorkflowStore(root), "claim_direction_proposal", "claim_direction_scientific_review", None)
    raise ValueError("Unsupported scientific stage")
