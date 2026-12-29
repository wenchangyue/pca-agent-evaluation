from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.decomposition.store import (
    DecompositionBundleSourceType,
    TaskDecompositionBundleStore,
)
from pca_research_agent.evidence.artifacts import (
    EvidenceArtifactIntegrityError,
    EvidenceArtifactStore,
)
from pca_research_agent.evidence.citations import PubMedCitationVerifier
from pca_research_agent.evidence.entry import (
    build_evidence_entry_candidate,
    build_evidence_entry_scientific_review,
    evidence_entry_runtime_eligible_lanes,
)
from pca_research_agent.evidence.entry_store import EvidenceEntryBundleStore
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
from pca_research_agent.evidence.network_attempt import (
    EvidenceNetworkAttemptStore,
    build_evidence_network_attempt_context,
)
from pca_research_agent.evidence.network_decision import (
    EVIDENCE_NETWORK_CONFIRMATIONS,
    EvidenceNetworkDecisionStore,
    build_evidence_network_researcher_decision,
)
from pca_research_agent.evidence.network_release import (
    EvidenceNetworkReleaseStore,
    build_evidence_network_execution_release,
)
from pca_research_agent.evidence.pubmed import PubMedEUtilitiesAdapter
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeClient,
    _FakeResponse,
)
from tests.unit.test_evidence_entry import _nepc_inputs, _review_payload

TASK_ID = "m4g-v3-manifest-test"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _authority(
    root: Path,
    *,
    enable_query_semantic_gate: bool = False,
    maximum_total_count_for_citation: int | None = None,
    source_bundle=None,
):
    if source_bundle is None:
        graph, review, retrieval = _nepc_inputs()
        source = TaskDecompositionBundleStore(root).persist(
            task_id=TASK_ID, intent=graph.intent, question_graph=graph,
            scientific_review=review, source_type=DecompositionBundleSourceType.MIGRATED_SOURCE,
        )
    else:
        # Optional real native bundle for scope-binding tests. Query/abstract
        # and reviewer answers below are still synthetic, not scientific evidence.
        from pca_research_agent.capabilities.retriever import CapabilityRetriever
        from pca_research_agent.planning.focus import (
            research_question_graph_from_payload,
            scientific_review_from_payload,
        )

        source = source_bundle
        graph = research_question_graph_from_payload(source.question_graph)
        review = scientific_review_from_payload(source.scientific_review)
        retrieval = CapabilityRetriever().retrieve(graph, review)
    lane = evidence_entry_runtime_eligible_lanes(graph, review, retrieval)[0]
    action_key = "1" * 64
    session_id = "control_session_0123456789abcdef"
    candidate = build_evidence_entry_candidate(
        task_id=TASK_ID,
        control_session_id=session_id,
        action_key_sha256=action_key,
        model_executor_identity_sha256="2" * 64,
        source_bundle=source,
        graph=graph,
        review=review,
        retrieval=retrieval,
        eligible_lane=lane,
        query=(
            '"prostatic neoplasms"[MeSH Terms] AND '
            '("neuroendocrine prostate cancer"[Title/Abstract] OR NEPC[Title/Abstract])'
        ),
        retmax=20,
        sort="relevance",
        query_rationale="Retrieve the bounded NEPC definition literature.",
        entity_query_clause='"prostatic neoplasms"[MeSH Terms]',
        included_concepts=("prostate cancer", "NEPC"),
        explicit_exclusions=("non-prostate neuroendocrine tumors",),
        unresolved_context_handling=(
            "Keep de novo and treatment-emergent contexts unresolved and visible."
        ),
        host_model_action_source_binding={
            "task_id": TASK_ID,
            "action_type": "AUTHOR_EVIDENCE_ENTRY",
            "expected_action_key_sha256": action_key,
        },
    )
    scientific_review = build_evidence_entry_scientific_review(
        candidate=candidate,
        payload=_review_payload(),
        reviewer_session_id=session_id,
        reviewer_model_executor_identity_sha256=(candidate.model_executor_identity_sha256),
    )
    entry = EvidenceEntryBundleStore(root).persist(
        task_id=TASK_ID,
        candidate=candidate,
        scientific_review=scientific_review,
    )
    decision = build_evidence_network_researcher_decision(
        entry=entry,
        action="APPROVE",
        researcher_id="researcher-local-1",
        decision_reason="Approve only this exact mock network request.",
        confirmations={key: True for key in EVIDENCE_NETWORK_CONFIRMATIONS},
        decided_at_utc="2026-08-13T20:00:00+00:00",
    )
    decision_bundle = EvidenceNetworkDecisionStore(root).persist(
        entry=entry,
        decision=decision,
    )
    release = build_evidence_network_execution_release(
        entry=entry,
        decision_bundle=decision_bundle,
        source_control_revision=7,
        source_control_event_sha256="a" * 64,
        contact_email_configured=True,
        api_key_configured=False,
        enable_query_semantic_gate=enable_query_semantic_gate,
        maximum_total_count_for_citation=maximum_total_count_for_citation,
    )
    release_bundle = EvidenceNetworkReleaseStore(root).persist(release)
    context = build_evidence_network_attempt_context(
        release_bundle=release_bundle,
        source_action_intent_event_id="control_event_1234567890abcdef",
        source_action_key_sha256="b" * 64,
        started_at_utc="2026-08-13T20:00:01+00:00",
    )
    attempt = EvidenceNetworkAttemptStore(root).start(context)
    return candidate, context, attempt


def _binding(context, attempt, operation_kind: str) -> dict[str, object]:
    return {
        "control_session_id": context.control_session_id,
        "source_control_action_intent_event_id": (context.source_action_intent_event_id),
        "source_control_action_key_sha256": context.source_action_key_sha256,
        "evidence_entry_bundle_id": context.evidence_entry_bundle_id,
        "evidence_network_decision_id": context.decision_id,
        "evidence_execution_release_sha256": context.execution_release_sha256,
        "evidence_network_attempt_id": context.attempt_id,
        "operation_kind": operation_kind,
        "generation": 1,
        "attempt_context_artifact": attempt.context_artifact,
    }


def test_v3_search_citation_have_stable_ids_and_deep_provenance(tmp_path: Path) -> None:
    candidate, context, attempt = _authority(tmp_path)
    store = EvidenceArtifactStore(tmp_path)
    request = QuestionBoundPubMedSearchRequest(**candidate.question_bound_pubmed_search_request)
    raw_search = _esearch("111")
    raw_summary = _esummary("111")
    search = PubMedEUtilitiesAdapter(
        email="researcher@example.org",
        client=_FakeClient(
            [
                _FakeResponse(200, payload=raw_search),
                _FakeResponse(200, payload=raw_summary),
            ]
        ),
        enforce_rate_limit=False,
    ).search(
        request,
        artifact_store=store,
        task_id=TASK_ID,
        coordinator_binding=_binding(context, attempt, "SEARCH"),
    )
    citation = PubMedCitationVerifier(
        PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=_FakeClient([_FakeResponse(200, content=_efetch_xml("111"))]),
            enforce_rate_limit=False,
        )
    ).verify(
        search,
        artifact_store=store,
        coordinator_binding=_binding(context, attempt, "CITATION"),
    )

    search_provenance = search.execution_provenance
    citation_provenance = citation.execution_provenance
    assert search.schema_version == "3.0.0"
    assert citation.schema_version == "4.0.0"
    assert citation.publication_integrity_status == "CLEAR"
    assert citation.publication_integrity_clear_count == 1
    assert citation.publication_integrity_blocked_count == 0
    assert citation.records[0].publication_integrity is not None
    assert citation.records[0].publication_integrity.can_support_claim is True
    assert search_provenance is not None and search_provenance.schema_version == "2.0.0"
    assert citation_provenance is not None and citation_provenance.schema_version == "2.0.0"
    expected_search_identity = {
        "task_id": TASK_ID,
        "evidence_network_attempt_id": context.attempt_id,
        "generation": 1,
        "operation_kind": "SEARCH",
        "execution_request_sha256": search_provenance.execution_request_sha256,
    }
    assert search.manifest_id == (
        "evidence_"
        + hashlib.sha256(json.dumps(expected_search_identity, sort_keys=True).encode()).hexdigest()[
            :16
        ]
    )
    expected_citation_identity = {
        "task_id": TASK_ID,
        "evidence_network_attempt_id": context.attempt_id,
        "generation": 1,
        "operation_kind": "CITATION",
        "search_manifest_sha256": store.evidence_manifest_reference(search).sha256,
    }
    assert citation.verification_id == (
        "citation_"
        + hashlib.sha256(
            json.dumps(expected_citation_identity, sort_keys=True).encode()
        ).hexdigest()[:16]
    )
    assert "COORDINATOR_ATTEMPT_BINDING_VERIFIED" in store.verify(search)
    assert "COORDINATOR_ATTEMPT_BINDING_VERIFIED" in store.verify_citation(citation)
    for schema_name, payload in (
        ("evidence_search_manifest.schema.json", search.to_dict()),
        ("citation_verification_manifest.schema.json", citation.to_dict()),
    ):
        schema = json.loads((PROJECT_ROOT / "schemas" / schema_name).read_text())
        Draft202012Validator(schema).validate(payload)

    forged_search = search.to_dict()
    forged_search["returned_count"] = search.returned_count + 1
    with pytest.raises(ValueError, match="returned_count differs"):
        type(search).from_dict(forged_search)

    with pytest.raises(
        EvidenceArtifactIntegrityError,
        match="target contains different bytes",
    ):
        store.persist_pubmed_execution(
            task_id=TASK_ID,
            manifest=replace(
                search,
                retrieved_at_utc="2026-08-13T20:05:00+00:00",
            ),
            raw_payloads=(("esearch", raw_search), ("esummary", raw_summary)),
        )
    assert (
        tmp_path / TASK_ID / "evidence" / search.manifest_id / "evidence_manifest.json"
    ).is_file()


@pytest.mark.parametrize(
    (
        "publication_types",
        "correction_references",
        "expected_status",
        "expected_gate",
    ),
    [
        (("Retracted Publication",), (), "RETRACTED", False),
        (("Retraction of Publication",), (), "RETRACTION_NOTICE", False),
        (
            ("Journal Article",),
            (("ErratumIn", "222", "Linked correction"),),
            "CORRECTION_REVIEW_REQUIRED",
            False,
        ),
        (
            ("Journal Article",),
            (("CommentIn", "333", "Linked commentary"),),
            "CLEAR",
            True,
        ),
    ],
)
def test_v4_citation_classifies_publication_integrity(
    tmp_path: Path,
    publication_types: tuple[str, ...],
    correction_references: tuple[tuple[str, str | None, str | None], ...],
    expected_status: str,
    expected_gate: bool,
) -> None:
    candidate, context, attempt = _authority(tmp_path)
    store = EvidenceArtifactStore(tmp_path)
    request = QuestionBoundPubMedSearchRequest(**candidate.question_bound_pubmed_search_request)
    search = PubMedEUtilitiesAdapter(
        email="researcher@example.org",
        client=_FakeClient(
            [
                _FakeResponse(200, payload=_esearch("111")),
                _FakeResponse(200, payload=_esummary("111")),
            ]
        ),
        enforce_rate_limit=False,
    ).search(
        request,
        artifact_store=store,
        task_id=TASK_ID,
        coordinator_binding=_binding(context, attempt, "SEARCH"),
    )
    citation = PubMedCitationVerifier(
        PubMedEUtilitiesAdapter(
            email="researcher@example.org",
            client=_FakeClient(
                [
                    _FakeResponse(
                        200,
                        content=_efetch_xml(
                            "111",
                            publication_types=publication_types,
                            correction_references=correction_references,
                        ),
                    )
                ]
            ),
            enforce_rate_limit=False,
        )
    ).verify(
        search,
        artifact_store=store,
        coordinator_binding=_binding(context, attempt, "CITATION"),
    )

    integrity = citation.records[0].publication_integrity
    assert citation.schema_version == "4.0.0"
    assert citation.status.value == "VERIFIED"
    assert citation.can_proceed_to_relevance_screening is expected_gate
    assert citation.publication_integrity_status == ("CLEAR" if expected_gate else "BLOCKED")
    assert citation.publication_integrity_clear_count == int(expected_gate)
    assert citation.publication_integrity_blocked_count == int(not expected_gate)
    assert integrity is not None and integrity.status.value == expected_status
    assert integrity.can_support_claim is expected_gate
    assert (
        store.load_citation_manifest(
            task_id=TASK_ID,
            evidence_manifest_id=search.manifest_id,
            verification_id=citation.verification_id,
        )
        == citation
    )
