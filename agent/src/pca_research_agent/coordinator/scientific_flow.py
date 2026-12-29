"""Native relevance -> explicit claim -> direction flow under a task caller.

This adapter is not a task entry, a search grant, a plan completion or report
admission. Search/citation, confirmed scope, graph review and caller authorization
remain upstream. Native immutable artifacts and events own all scientific state.
"""

from __future__ import annotations

from pathlib import Path

from pca_research_agent.coordinator.scientific_calls import BudgetedScientificCaller
from pca_research_agent.coordinator.scientific_receipt_audit import audit_from_journal
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.claim_direction import PubMedClaimDirectionWorkflow
from pca_research_agent.evidence.explicit_claim import PubMedExplicitClaimBindingWorkflow
from pca_research_agent.evidence.relevance import (
    PubMedRelevanceWorkflow,
    normalize_research_question,
    relevance_blind_review_model_request,
)
from pca_research_agent.evidence.relevance_blind_assessment import (
    RelevanceBlindScientificAssessment,
    map_blind_assessment_to_scientific_review,
    validate_blind_assessment,
)
from pca_research_agent.evidence.relevance_models import RelevanceProposal
from pca_research_agent.evidence.scientific_requests import validate_native_scientific_request


class ScientificLiteratureFlow:
    """Run or resume native scientific stages; never create researcher decisions."""

    def __init__(self, *, runs_root: Path, caller: BudgetedScientificCaller):
        if runs_root.resolve() != caller.root.resolve():
            raise ValueError("Scientific flow and model caller use different roots")
        self.root = runs_root
        self.caller = caller

    def run(self, *, evidence_manifest_id: str, citation_verification_id: str,
            research_question_graph_id: str, research_question_node_id: str,
            research_question: str, task_literature_admission_artifact: dict | None = None) -> dict:
        task_id = self.caller.task_id
        self.caller.control.confirmed_boundary(task_id)
        exclusions = []
        if task_literature_admission_artifact is not None:
            bound = self.caller.control.literature_admission(task_id, task_literature_admission_artifact)
            admission = bound["admission"]
            if (bound["evidence_manifest_id"] != evidence_manifest_id
                    or bound["citation_verification_id"] != citation_verification_id
                    or admission["graph_id"] != research_question_graph_id
                    or admission["node_id"] != research_question_node_id
                    or normalize_research_question(admission["research_question"]) != normalize_research_question(research_question)):
                raise ValueError("Scientific flow differs from its admitted source")
            exclusions = [row for row in admission["records"] if not row["eligible"]]
            if not admission["eligible_pmids"]:
                return {"status": "NO_ELIGIBLE_CITATIONS", "relevance": None, "explicit_claims": None,
                        "directions": [], "model_calls": [], "excluded_citations": exclusions,
                        "excluded_relevance_records": [], "scientific_receipt_audits": [],
                        "task_literature_admission_artifact": task_literature_admission_artifact,
                        "can_enter_claim_ledger": False, "report_authorized": False,
                        "task_completion_authorized": False}
        relevance = PubMedRelevanceWorkflow(evidence_store=EvidenceArtifactStore(self.root))
        prepared = relevance.prepare(
            task_id=task_id, evidence_manifest_id=evidence_manifest_id,
            citation_verification_id=citation_verification_id,
            research_question_graph_id=research_question_graph_id,
            research_question_node_id=research_question_node_id, research_question=research_question,
            task_literature_admission_artifact=task_literature_admission_artifact,
        )
        workflow_id = prepared["model_request"]["task_context"]["workflow_id"]
        snapshot = relevance.prepared_snapshot(task_id=task_id, workflow_id=workflow_id)
        # Validate that this is a prospective, blind-review-compatible source
        # before any model call, rather than discovering it after paying for one.
        blind_request = relevance_blind_review_model_request(snapshot)
        calls = []
        audits = []

        def audit(stage, stage_workflow_id):
            audits.append(audit_from_journal(
                root=self.root, task_id=task_id, workflow_id=stage_workflow_id, stage=stage,
            ))

        def call(operation, request, proposal=None):
            validate_native_scientific_request(runs_root=self.root, task_id=task_id,
                                              operation=operation, request=request)
            result = self.caller.execute(operation, request, proposal_call_id=proposal)
            calls.append({"operation": operation, "call_id": result.call_id,
                          "receipt_artifact": result.output.receipt_artifact,
                          "proposal_receipt_artifact": result.output.proposal_receipt_artifact,
                          "independence_assurance": result.output.independence_assurance})
            return result

        proposal = call("pubmed_relevance_proposal", prepared["model_request"])
        relevance.submit_proposal(task_id=task_id, workflow_id=workflow_id,
                                  relevance_proposal=proposal.output.payload)
        blind = call("pubmed_relevance_blind_review", blind_request, proposal.call_id)
        assessment = RelevanceBlindScientificAssessment.from_dict(blind.output.payload)
        validate_blind_assessment(snapshot=snapshot, assessment=assessment)
        mapped = map_blind_assessment_to_scientific_review(
            proposal=RelevanceProposal.from_dict(proposal.output.payload), assessment=assessment,
        )
        screened = relevance.finalize_review(task_id=task_id, workflow_id=workflow_id,
                                             scientific_review=mapped.to_dict())
        manifest = screened["relevance_screening_manifest"]
        audit("RELEVANCE", workflow_id)
        result = {"status": "NO_DIRECTION_CANDIDATES", "relevance": manifest,
                  "explicit_claims": None, "directions": [], "model_calls": calls,
                  "excluded_citations": exclusions, "scientific_receipt_audits": audits,
                  "task_literature_admission_artifact": task_literature_admission_artifact,
                  "can_enter_claim_ledger": False, "report_authorized": False,
                  "task_completion_authorized": False}
        result["excluded_relevance_records"] = [
            {"pmid": row["pmid"], "reason": (
                "RELEVANCE_REVIEW_BLOCKED" if row["review_action"] == "BLOCK"
                else row["final_decision"]), "rationale": row["review_rationale"]}
            for row in manifest["records"] if row["final_decision"] != "RELEVANT"
        ]
        if not manifest["can_proceed_to_claim_direction_screening"]:
            return result
        binding = PubMedExplicitClaimBindingWorkflow(runs_root=self.root)
        prepared = binding.prepare(task_id=task_id, relevance_workflow_id=workflow_id,
                                   relevance_screening_id=manifest["screening_id"])
        binding_id = prepared["model_request"]["task_context"]["workflow_id"]
        proposed = call("explicit_claim_proposal", prepared["model_request"])
        review_input = binding.submit_proposal(task_id=task_id, workflow_id=binding_id,
                                                explicit_claim_proposal=proposed.output.payload)
        reviewed = call("explicit_claim_review", review_input["model_request"], proposed.call_id)
        claims = binding.finalize_review(task_id=task_id, workflow_id=binding_id,
                                         explicit_claim_review=reviewed.output.payload)["explicit_claim_binding_manifest"]
        result["explicit_claims"] = claims
        audit("EXPLICIT_CLAIMS", binding_id)
        direction = PubMedClaimDirectionWorkflow(runs_root=self.root)
        for claim in claims["claims"]:
            if claim["claim_id"] is None:
                continue  # Retain the rejected formulation in the binding manifest.
            prepared = direction.prepare(task_id=task_id, claim_binding_workflow_id=binding_id,
                                         claim_binding_id=claims["claim_binding_id"], claim_id=claim["claim_id"])
            direction_id = prepared["model_request"]["task_context"]["workflow_id"]
            proposed = call("pubmed_claim_direction_proposal", prepared["model_request"])
            review_input = direction.submit_proposal(
                task_id=task_id, workflow_id=direction_id, claim_direction_proposal=proposed.output.payload,
            )
            reviewed = call("pubmed_claim_direction_review", review_input["model_request"], proposed.call_id)
            final = direction.finalize_review(task_id=task_id, workflow_id=direction_id,
                                              scientific_review=reviewed.output.payload)
            audit("CLAIM_DIRECTION", direction_id)
            result["directions"].append(final["claim_direction_manifest"])
        if result["directions"]:
            result["status"] = "DIRECTION_SCREENING_RECORDED"
        return result
