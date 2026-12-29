"""Bind native scientific sources to one confirmed and reviewed task scope.

This is a deterministic scope guard, not provider readiness, network execution,
claim admission or an input-token bound. It does not create researcher decisions.
"""

import json
from dataclasses import asdict
from pathlib import Path

from pca_research_agent.coordinator.reviewed_task_source import verified_reviewed_bundle
from pca_research_agent.coordinator.task_boundary_confirmation import validate_confirmation_packet
from pca_research_agent.coordinator.task_budget_store import TaskBudgetControlStore
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.citation_models import CitationVerificationStatus
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationMode,
    compile_query_semantic_contract,
    evaluate_query_semantics,
    extract_pubmed_query_diagnostics,
    require_prospective_query_semantic_pass,
)
from pca_research_agent.evidence.relevance import (
    _extract_abstract_records,
    normalize_research_question,
)
from pca_research_agent.evidence.scientific_requests import validate_native_scientific_request
from pca_research_agent.review.prompts import (
    confirmed_review_context,
    scientific_review_request_payload,
)
from pca_research_agent.runtime.store_primitives import canonical_json_bytes


def _bytes(value):
    return canonical_json_bytes(value, error_type=ValueError, error_message="Invalid scientific scope")


class ConfirmedScientificScope:
    """Source-and-boundary callback for BudgetedScientificCaller.

    Before the graph review, decomposition_bundle_id may be absent. All evidence
    operations require the reviewed bundle and its settled native provider receipt.
    """

    def __init__(self, *, runs_root: Path, task_id: str, decomposition_bundle_id: str | None = None):
        self.root = runs_root
        self.task_id = task_id
        self.decomposition_bundle_id = decomposition_bundle_id
        self.control = TaskBudgetControlStore(runs_root)

    def _confirmation(self, supplied=None):
        actual = self.control.confirmed_boundary(self.task_id)
        validate_confirmation_packet(actual["packet"], runs_root=self.root)
        if supplied is not None and _bytes(supplied) != _bytes(actual):
            raise ValueError("Scientific scope requires the exact recorded confirmation")
        return actual

    def __call__(self, confirmation: dict, operation: str, request: dict) -> None:
        actual = self._confirmation(confirmation)
        graph = actual["packet"]["front_door"]["research_question_graph"]
        if operation == "literature_scope_review":
            from pca_research_agent.coordinator.literature_scope_review import (
                confirmed_literature_review_request,
            )

            if _bytes(request) != _bytes(confirmed_literature_review_request(actual, runs_root=self.root)):
                raise ValueError("Literature review differs from the exact confirmed scope")
            return
        if operation == "scientific_review":
            if actual["packet"]["schema_version"] == "1.7.0":
                raise ValueError("Literature-only boundary cannot use the full-graph review route")
            if _bytes(request) != _bytes(scientific_review_request_payload(
                    graph, confirmed_delivery_context=confirmed_review_context(
                        actual["packet"], confirmation=actual))):
                raise ValueError("Scientific review differs from the confirmed graph")
            return
        self.reviewed_bundle(actual)
        if operation == "pubmed_query_plan":
            from pca_research_agent.coordinator.task_query_planning import validate_query_request

            validate_query_request(runs_root=self.root, task_id=self.task_id, request=request)
            return
        if operation == "abstract_report_review":
            from pca_research_agent.task_completion.abstract_report_review import (
                validate_review_request,
            )
            from pca_research_agent.task_completion.report_workflow import (
                ResearchTaskReportWorkflow,
            )

            validate_review_request(
                ResearchTaskReportWorkflow(self.root), task_id=self.task_id,
                workflow_id=request["task_context"]["workflow_id"], request=request,
            )
            return
        snapshot = validate_native_scientific_request(
            runs_root=self.root, task_id=self.task_id, operation=operation, request=request,
        )
        evidence = self.validate_evidence_source(
            evidence_manifest_id=snapshot.evidence_manifest_id,
            research_question_graph_id=snapshot.research_question_graph_id,
            research_question_node_id=snapshot.research_question_node_id,
            research_question=snapshot.research_question,
        )
        if snapshot.schema_version in {"3.0.0", "3.1.0"}:
            bound = self.control.literature_admission(self.task_id, snapshot.task_literature_admission_artifact)
            admission = bound["admission"]
            if (bound["evidence_manifest_id"] != snapshot.evidence_manifest_id
                    or bound["citation_verification_id"] != snapshot.citation_verification_id
                    or admission["graph_id"] != snapshot.research_question_graph_id
                    or admission["node_id"] != snapshot.research_question_node_id
                    or normalize_research_question(admission["research_question"]) != snapshot.research_question):
                raise ValueError("Scientific snapshot differs from task literature admission")
            store = EvidenceArtifactStore(self.root)
            citation = store.load_citation_manifest(
                task_id=self.task_id, evidence_manifest_id=snapshot.evidence_manifest_id,
                verification_id=snapshot.citation_verification_id,
            )
            expected = _extract_abstract_records(
                store.read_verified_artifact(citation.source_artifact), evidence,
                eligible_pmids=tuple(admission["eligible_pmids"]),
            )
            if (snapshot.records != expected or snapshot.source_verified_at_utc != citation.verified_at_utc
                    or snapshot.source_response_sha256 != citation.source_response_sha256):
                raise ValueError("Scientific snapshot differs from admitted original abstracts")
            return
        if snapshot.schema_version != "2.0.0":
            raise ValueError("Scientific execution requires prospective query-semantic proof")
        proof = require_prospective_query_semantic_pass(runs_root=self.root, search=evidence)
        if proof.report_artifact != snapshot.query_semantic_validation_artifact:
            raise ValueError("Scientific snapshot differs from its query-semantic proof")
        citation = EvidenceArtifactStore(self.root).load_citation_manifest(
            task_id=self.task_id, evidence_manifest_id=snapshot.evidence_manifest_id,
            verification_id=snapshot.citation_verification_id,
        )
        if (citation.status is not CitationVerificationStatus.VERIFIED
                or not citation.can_proceed_to_relevance_screening
                or citation.verified_at_utc != snapshot.source_verified_at_utc
                or citation.source_response_sha256 != snapshot.source_response_sha256):
            raise ValueError("Citation source differs from the verified scientific snapshot")

    def reviewed_bundle(self, confirmation=None):
        actual = self._confirmation(confirmation)
        if self.decomposition_bundle_id is None:
            raise ValueError("Scientific execution requires a reviewed decomposition bundle")
        self.control.assert_scientific_can_continue(self.task_id)
        return verified_reviewed_bundle(
            root=self.root, task_id=self.task_id, confirmation=actual,
            decomposition_bundle_id=self.decomposition_bundle_id,
            budget=self.control.budget(self.task_id),
        )

    def validate_evidence_source(self, *, evidence_manifest_id: str,
                                 research_question_graph_id: str,
                                 research_question_node_id: str,
                                 research_question: str):
        """Check original search provenance, not caller-authored snapshot labels."""
        actual = self._confirmation()
        bundle = self.reviewed_bundle(actual)
        boundary = actual["packet"]["front_door"]["task_boundary"]
        if (boundary["network_scope"] != ["NCBI_EUTILS"]
                or boundary["data_scope"] != {
                    "allowed_sources": ["PUBMED_METADATA_AND_ABSTRACTS"],
                    "public_dataset_download": False, "public_dataset_analysis": False,
                    "dataset_passport_required": False,
                }):
            raise ValueError("Scientific source is outside the literature-only boundary")
        graph = bundle.question_graph
        nodes = [node for node in graph["nodes"] if node["node_id"] == research_question_node_id]
        if (research_question_graph_id != graph["graph_id"] or len(nodes) != 1
                or normalize_research_question(nodes[0]["question"]) != normalize_research_question(research_question)):
            raise ValueError("Scientific source question differs from the confirmed graph")
        evidence = EvidenceArtifactStore(self.root).load_evidence_manifest(
            task_id=self.task_id, manifest_id=evidence_manifest_id,
        )
        provenance = evidence.execution_provenance
        if (provenance is None
                or provenance.source_decomposition_bundle_id != bundle.decomposition_bundle_id
                or provenance.research_question_graph_id != research_question_graph_id
                or provenance.research_question_node_id != research_question_node_id):
            raise ValueError("Search provenance differs from the reviewed scientific source")
        limits = boundary["retrieval_limits"]
        if (evidence.requested_retmax > limits["retmax"]
                or evidence.total_count > limits["maximum_unbounded_total_count"]
                or len(evidence.records) > limits["max_records"]):
            raise ValueError("Search exceeds the confirmed retrieval limits")
        return evidence

    def inspect_search_semantics(self, **source) -> dict:
        """Inspect verified ESearch bytes before citation, without legacy grants.

        The task executor must persist/bind this projection in its native
        journal. This method neither starts network work nor creates that proof.
        """
        evidence = self.validate_evidence_source(**source)
        store = EvidenceArtifactStore(self.root)
        raw_sources = [ref for ref in evidence.raw_response_artifacts
                       if ref.artifact_type == "ncbi_esearch_response"]
        if len(raw_sources) != 1 or raw_sources[0].media_type != "application/json":
            raise ValueError("Search must bind exactly one JSON ESearch source")
        raw = json.loads(store.read_verified_artifact(raw_sources[0]))
        if not isinstance(raw, dict):
            raise TypeError("ESearch source must be an object")
        contract = compile_query_semantic_contract(
            evidence.query, validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
        )
        diagnostics = extract_pubmed_query_diagnostics(raw, raw_esearch_artifact=asdict(raw_sources[0]))
        assessment = evaluate_query_semantics(
            contract=contract, diagnostics=diagnostics,
            search_manifest_query_translation=evidence.query_translation,
        )
        return {
            "schema_version": "0.1.0", "task_id": self.task_id,
            "source_decomposition_bundle_id": self.decomposition_bundle_id,
            "search_manifest_artifact": asdict(store.evidence_manifest_reference(evidence)),
            "contract": contract.to_dict(), "diagnostics": diagnostics.to_dict(),
            "assessment": {**asdict(assessment), "status": assessment.status.value},
            "network_execution_authorized": False, "durable_execution_proof": False,
        }
