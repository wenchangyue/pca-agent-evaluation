from __future__ import annotations

from dataclasses import replace

import pytest

from pca_research_agent.capabilities.retriever import CapabilityRetriever
from pca_research_agent.decomposition.service import ScientificDecomposer
from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundle,
)
from pca_research_agent.dispatcher.models import DispatchRequest
from pca_research_agent.dispatcher.service import Dispatcher
from pca_research_agent.evidence.entry import (
    EVIDENCE_ENTRY_REVIEW_DIMENSIONS,
    EvidenceEntryCandidateError,
    EvidenceEntryEligibilityError,
    EvidenceEntryReviewError,
    EvidenceEntryReviewIndependence,
    EvidenceEntryReviewStatus,
    build_evidence_entry_candidate,
    build_evidence_entry_scientific_review,
    evidence_entry_runtime_eligible_lanes,
    validate_evidence_entry_candidate_identity,
)
from pca_research_agent.review.prompts import SCIENTIFIC_REVIEW_DIMENSIONS
from pca_research_agent.review.service import ScientificReviewer


class _ReviewClient:
    def __init__(self, graph) -> None:
        self._graph = graph

    def review_question_graph(self, payload):
        del payload
        return {
            "overall_recommendation": "APPROVE",
            "dimension_results": [
                {
                    "dimension": dimension,
                    "verdict": "PASS",
                    "rationale": "The graph is bounded and scientifically reviewable.",
                    "affected_node_ids": [],
                }
                for dimension in SCIENTIFIC_REVIEW_DIMENSIONS
            ],
            "node_reviews": [
                {
                    "node_id": node.node_id,
                    "verdict": "KEEP",
                    "rationale": "The node is relevant to the research question.",
                    "revised_question": None,
                }
                for node in self._graph.nodes
            ],
            "missing_questions": [],
            "clarification_questions": [],
            "critical_issues": [],
            "warnings": [],
            "revision_instructions": [],
            "summary": "The graph may proceed to Capability retrieval.",
        }


def _nepc_inputs(text: str = "神经内分泌前列腺癌到底有什么特征？"):
    request = DispatchRequest(raw_text=text)
    graph = ScientificDecomposer().decompose(request, Dispatcher().dispatch(request))
    review = ScientificReviewer(_ReviewClient(graph)).review(graph)
    retrieval = CapabilityRetriever().retrieve(graph, review)
    return graph, review, retrieval


def _source_bundle(graph, review, task_id="nepc-entry-test"):
    artifact = {
        "artifact_type": "task_decomposition_bundle_artifact_index",
        "relative_path": f"{task_id}/decomposition/source/artifact_index.json",
        "sha256": "a" * 64,
        "byte_size": 100,
        "media_type": "application/json",
    }
    return TaskDecompositionBundle(
        task_id=task_id,
        decomposition_bundle_id="decomposition_0123456789abcdef",
        source_type=DecompositionBundleSourceType.CODEX_HOST_HANDOFF,
        intent=graph.intent.to_dict(),
        question_graph=graph.to_dict(),
        scientific_review=review.to_dict(),
        research_intent_provider_call_receipt=None,
        question_graph_provider_call_receipt=None,
        scientific_review_provider_call_receipt=None,
        host_model_action_source_binding=None,
        manifest={},
        artifact_index={},
        manifest_artifact={},
        artifact_index_artifact=artifact,
    )


def _candidate(
    host_source_binding_extra: dict[str, object] | None = None,
    *,
    query: str | None = None,
    entity_query_clause: str = '"prostatic neoplasms"[MeSH Terms]',
):
    graph, review, retrieval = _nepc_inputs()
    lane = evidence_entry_runtime_eligible_lanes(graph, review, retrieval)[0]
    task_id = "nepc-entry-test"
    action_key = "1" * 64
    host_source_binding = {
        "task_id": task_id,
        "action_type": "AUTHOR_EVIDENCE_ENTRY",
        "expected_action_key_sha256": action_key,
    }
    host_source_binding.update(host_source_binding_extra or {})
    return build_evidence_entry_candidate(
        task_id=task_id,
        control_session_id="research_task_session_0123456789abcdef",
        action_key_sha256=action_key,
        model_executor_identity_sha256="2" * 64,
        source_bundle=_source_bundle(graph, review, task_id),
        graph=graph,
        review=review,
        retrieval=retrieval,
        eligible_lane=lane,
        query=query
        or (
            '"prostatic neoplasms"[MeSH Terms] AND '
            '("neuroendocrine prostate cancer"[Title/Abstract] OR NEPC[Title/Abstract])'
        ),
        retmax=20,
        sort="relevance",
        query_rationale="Capture the disease definition and terminology literature.",
        entity_query_clause=entity_query_clause,
        included_concepts=("prostate cancer", "NEPC"),
        explicit_exclusions=("non-prostate neuroendocrine tumors",),
        unresolved_context_handling=(
            "Keep de novo and treatment-emergent contexts unresolved and visible."
        ),
        host_model_action_source_binding=host_source_binding,
    )


def _review_payload():
    return {
        "overall_recommendation": "APPROVE",
        "dimension_results": [
            {
                "dimension": dimension,
                "verdict": "PASS",
                "rationale": "The candidate preserves this boundary.",
            }
            for dimension in EVIDENCE_ENTRY_REVIEW_DIMENSIONS
        ],
        "critical_issues": [],
        "warnings": [],
        "revision_instructions": [],
        "summary": "The proposed entry may proceed to researcher decision.",
    }


def test_nepc_playbook_exposes_exactly_two_complete_evidence_lanes() -> None:
    graph, review, retrieval = _nepc_inputs()

    lanes = evidence_entry_runtime_eligible_lanes(graph, review, retrieval)

    assert [lane.node_id for lane in lanes] == [
        "disease_entity_nepc_characteristics__definition_context",
        "disease_entity_nepc_characteristics__pathology_phenotype",
    ]
    assert all(len(lane.node_sha256) == 64 for lane in lanes)
    assert all(lane.declared_execution_constraints == () for lane in lanes)


def test_data_analysis_prohibition_is_visible_but_does_not_block_literature() -> None:
    graph, review, retrieval = _nepc_inputs("不要做数据分析，只研究神经内分泌前列腺癌有什么特征。")

    lanes = evidence_entry_runtime_eligible_lanes(graph, review, retrieval)

    assert len(lanes) == 2
    assert "DATA_ANALYSIS_PROHIBITED" in lanes[0].declared_execution_constraints


def test_retrieval_identity_drift_fails_closed() -> None:
    graph, review, retrieval = _nepc_inputs()
    drifted = replace(retrieval, selection_policy_registry_sha256="0" * 64)

    with pytest.raises(EvidenceEntryEligibilityError, match="selection-policy"):
        evidence_entry_runtime_eligible_lanes(graph, review, drifted)


def test_live_retrieval_must_contain_both_exact_capability_versions() -> None:
    graph, review, retrieval = _nepc_inputs()
    first = retrieval.node_matches[0]
    without_citation = replace(
        first,
        candidates=tuple(
            candidate
            for candidate in first.candidates
            if candidate.capability_id != "pca.evidence.pubmed_citation_verification"
        ),
    )
    changed = replace(
        retrieval,
        node_matches=(without_citation, *retrieval.node_matches[1:]),
    )

    lanes = evidence_entry_runtime_eligible_lanes(graph, review, changed)

    assert first.node_id not in {lane.node_id for lane in lanes}


def test_candidate_freezes_exact_question_bound_request_without_network_authority() -> None:
    candidate = _candidate()

    validate_evidence_entry_candidate_identity(candidate)
    assert candidate.candidate_id.startswith("evidence_entry_candidate_")
    assert (
        candidate.question_bound_pubmed_search_request["research_question_node_id"]
        == "disease_entity_nepc_characteristics__definition_context"
    )
    assert candidate.pubmed_search_execution_request["query"] == candidate.query
    assert candidate.network_execution_authorized is False
    assert candidate.full_scope_claim is False
    assert (
        "EVIDENCE_SYNTHESIS"
        in candidate.visible_omissions["downstream_evidence_stages_not_authorized"]
    )


def test_candidate_rejects_entity_clause_not_present_in_query() -> None:
    candidate = _candidate()
    graph, review, retrieval = _nepc_inputs()
    lane = evidence_entry_runtime_eligible_lanes(graph, review, retrieval)[0]

    with pytest.raises(EvidenceEntryCandidateError, match="exact component"):
        build_evidence_entry_candidate(
            task_id=candidate.task_id,
            control_session_id=candidate.control_session_id,
            action_key_sha256=candidate.action_key_sha256,
            model_executor_identity_sha256=candidate.model_executor_identity_sha256,
            source_bundle=_source_bundle(graph, review, candidate.task_id),
            graph=graph,
            review=review,
            retrieval=retrieval,
            eligible_lane=lane,
            query="NEPC[Title/Abstract]",
            retmax=20,
            sort="relevance",
            query_rationale="Search the definition literature.",
            entity_query_clause='"prostatic neoplasms"[MeSH Terms]',
            included_concepts=("NEPC",),
            explicit_exclusions=(),
            unresolved_context_handling="Keep unresolved contexts visible.",
            host_model_action_source_binding={
                "task_id": candidate.task_id,
                "action_type": "AUTHOR_EVIDENCE_ENTRY",
                "expected_action_key_sha256": candidate.action_key_sha256,
            },
        )


def test_candidate_rejects_windows_local_path() -> None:
    with pytest.raises(EvidenceEntryCandidateError, match="credential marker or local path"):
        _candidate(
            query=r"NEPC[Title/Abstract] AND C:\Users\researcher\query.txt",
            entity_query_clause="NEPC[Title/Abstract]",
        )


def test_candidate_tamper_invalidates_content_identity() -> None:
    candidate = _candidate()

    with pytest.raises(EvidenceEntryCandidateError, match="identity drifted"):
        validate_evidence_entry_candidate_identity(replace(candidate, query="tampered query"))


def test_same_session_review_is_approved_but_not_claimed_independent() -> None:
    candidate = _candidate()

    review = build_evidence_entry_scientific_review(
        candidate=candidate,
        payload=_review_payload(),
        reviewer_session_id=candidate.control_session_id,
        reviewer_model_executor_identity_sha256=(candidate.model_executor_identity_sha256),
    )

    assert review.status is EvidenceEntryReviewStatus.APPROVED
    assert review.can_enter_researcher_decision is True
    assert review.independence is EvidenceEntryReviewIndependence.SAME_SESSION_NOT_INDEPENDENT


def test_review_cannot_approve_with_missing_dimension_or_fail() -> None:
    candidate = _candidate()
    missing = _review_payload()
    missing["dimension_results"] = missing["dimension_results"][:-1]
    with pytest.raises(EvidenceEntryReviewError, match="incomplete"):
        build_evidence_entry_scientific_review(
            candidate=candidate,
            payload=missing,
            reviewer_session_id="review-session",
            reviewer_model_executor_identity_sha256="3" * 64,
        )

    failed = _review_payload()
    failed["dimension_results"][0]["verdict"] = "FAIL"
    with pytest.raises(EvidenceEntryReviewError, match="APPROVE conflicts"):
        build_evidence_entry_scientific_review(
            candidate=candidate,
            payload=failed,
            reviewer_session_id="review-session",
            reviewer_model_executor_identity_sha256="3" * 64,
        )

    malformed = _review_payload()
    malformed["warnings"] = "not-an-array"
    with pytest.raises(EvidenceEntryReviewError, match="warnings must be a list"):
        build_evidence_entry_scientific_review(
            candidate=candidate,
            payload=malformed,
            reviewer_session_id="review-session",
            reviewer_model_executor_identity_sha256="3" * 64,
        )
