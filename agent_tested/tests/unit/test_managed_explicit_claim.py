from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pytest

from pca_research_agent.coordinator.store import control_event_sha256
from pca_research_agent.evidence.explicit_claim import (
    ExplicitClaimBindingStore,
    PubMedExplicitClaimBindingWorkflow,
    explicit_claim_workflow_id,
)
from pca_research_agent.evidence.managed_explicit_claim import (
    ManagedExplicitClaimEntryStore,
    ManagedExplicitClaimError,
    build_managed_explicit_claim_entry,
    managed_explicit_claim_contract,
)
from pca_research_agent.evidence.managed_explicit_claim_access import (
    EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS,
    ExplicitClaimAccessStore,
    build_explicit_claim_execution_release,
    build_explicit_claim_model_access_decision,
)
from pca_research_agent.evidence.relevance import RelevanceWorkflowStore
from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryStore,
)
from pca_research_agent.evidence.relevance_result_bundle import (
    RelevanceResultBundleStore,
)
from pca_research_agent.evidence.relevance_result_decision import (
    RelevanceResultResearcherDecisionStore,
)
from tests.unit.test_research_task_coordinator_m4i import (
    _blind_assessment,
    _prepared_blind_review,
    _result_decision,
    _review_host_assertion,
)


def _accepted_source(tmp_path: Path, task_id: str):
    with patch(
        "tests.unit.test_relevance_entry_source._efetch_xml",
        _efetch_with_abstract,
    ):
        coordinator, _, prepared = _prepared_blind_review(tmp_path, task_id)
    coordinator.record_research_task_relevance_scientific_review_result(
        task_id=task_id,
        blind_assessment_output=_blind_assessment(prepared),
        host_assertion=_review_host_assertion(),
    )
    accepted = coordinator.decide_research_task_relevance_result(
        task_id=task_id,
        researcher_decision=_result_decision("ACCEPT"),
    )
    state = coordinator._control.state(task_id)
    delegated = accepted["delegated_state"]
    result_payload = delegated["relevance_result_bundle"]
    result = RelevanceResultBundleStore(tmp_path).load(
        task_id=task_id,
        result_id=str(result_payload["relevance_result_bundle_id"]),
    )
    decision = RelevanceResultResearcherDecisionStore(tmp_path).load(result_bundle=result)
    entry = RelevanceScreeningEntryStore(tmp_path).load(
        task_id=task_id,
        relevance_entry_id=str(result_payload["relevance_entry_id"]),
    )
    return coordinator, state, entry, result, decision


def _efetch_with_abstract(pmid: str, **_: object) -> bytes:
    root = ET.Element("PubmedArticleSet")
    article = ET.SubElement(root, "PubmedArticle")
    citation = ET.SubElement(article, "MedlineCitation")
    ET.SubElement(citation, "PMID").text = pmid
    article_node = ET.SubElement(citation, "Article")
    ET.SubElement(article_node, "ArticleTitle").text = "The role of AR in prostate cancer"
    publication_types = ET.SubElement(article_node, "PublicationTypeList")
    ET.SubElement(publication_types, "PublicationType").text = "Journal Article"
    abstract = ET.SubElement(article_node, "Abstract")
    ET.SubElement(abstract, "AbstractText").text = (
        "This study evaluates the role of androgen receptor signaling in "
        "prostate cancer and reports its association with tumor behavior."
    )
    pubmed_data = ET.SubElement(article, "PubmedData")
    identifiers = ET.SubElement(pubmed_data, "ArticleIdList")
    ET.SubElement(identifiers, "ArticleId", IdType="pubmed").text = pmid
    ET.SubElement(identifiers, "ArticleId", IdType="doi").text = "10.1000/abc.1"
    ET.SubElement(identifiers, "ArticleId", IdType="pmc").text = "pmc111"
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def test_managed_entry_reuses_exact_m4i_source_and_is_idempotent(
    tmp_path: Path,
) -> None:
    task_id = "m4j-entry"
    _, state, relevance_entry, result, decision = _accepted_source(tmp_path, task_id)
    result_payload = result.bundle
    attempt_label = "m4j-managed-initial"
    expected_workflow_id = explicit_claim_workflow_id(
        task_id=task_id,
        relevance_workflow_id=str(result_payload["relevance_workflow_id"]),
        relevance_screening_id=str(result_payload["screening_id"]),
        attempt_label=attempt_label,
    )
    prepared = PubMedExplicitClaimBindingWorkflow(runs_root=tmp_path).prepare(
        task_id=task_id,
        relevance_workflow_id=str(result_payload["relevance_workflow_id"]),
        relevance_screening_id=str(result_payload["screening_id"]),
        attempt_label=attempt_label,
    )
    assert prepared["model_request"]["task_context"]["workflow_id"] == expected_workflow_id
    inner_store = ExplicitClaimBindingStore(tmp_path)
    context = inner_store.load_stage(
        task_id=task_id,
        workflow_id=expected_workflow_id,
        artifact_type="explicit_claim_context",
    )
    context_artifact = inner_store.write_stage(
        task_id=task_id,
        workflow_id=expected_workflow_id,
        artifact_type="explicit_claim_context",
        payload=context,
    )
    context_artifact = asdict(context_artifact)
    snapshot = RelevanceWorkflowStore(tmp_path).load_stage(
        task_id=task_id,
        workflow_id=str(result_payload["relevance_workflow_id"]),
        artifact_type="abstract_snapshot",
    )
    head = state.events[-1]
    entry = build_managed_explicit_claim_entry(
        task_id=task_id,
        source_control_revision=state.control_revision,
        control_session_id=state.session.control_session_id,
        control_head_event_id=head.event_id,
        control_head_event_sha256=control_event_sha256(head),
        relevance_entry_bundle=relevance_entry,
        relevance_result_bundle=result,
        relevance_result_decision_bundle=decision,
        inner_context=context,
        inner_context_artifact=context_artifact,
        abstract_snapshot=snapshot,
    )
    assert entry["record_count"] == 1
    assert entry["ordered_relevant_pmids"] == context["relevant_pmids"]
    assert entry["managed_contract"] == managed_explicit_claim_contract()
    assert entry["can_request_explicit_claim_model_access"] is True
    assert entry["can_execute_claim_direction"] is False
    store = ManagedExplicitClaimEntryStore(tmp_path)
    first = store.persist(entry)
    second = store.persist(entry)
    assert first == second
    assert first.entry_artifact["artifact_type"] == "managed_explicit_claim_entry"

    model_plan = {
        "ExplicitClaimProposal": [
            {
                "model_provider_label": "OpenAI",
                "model_name_label": "GPT-5.6",
                "host_client_label": "Codex",
            }
        ],
        "ExplicitClaimFormulationReview": [
            {
                "model_provider_label": "OpenAI",
                "model_name_label": "GPT-5.6",
                "host_client_label": "Codex",
            }
        ],
    }
    access = build_explicit_claim_model_access_decision(
        entry_bundle=first,
        action="APPROVE",
        researcher_id="researcher-local-1",
        decision_reason="Approve only this exact claim-formulation input.",
        confirmations={key: True for key in EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS},
        model_plan=model_plan,
        decided_at_utc="2026-08-14T12:00:00+00:00",
    )
    access_store = ExplicitClaimAccessStore(tmp_path)
    access_bundle = access_store.persist_decision(
        entry_bundle=first,
        decision=access,
    )
    release = build_explicit_claim_execution_release(
        entry_bundle=first,
        decision_bundle=access_bundle,
        source_control_revision=state.control_revision + 2,
        source_control_event_sha256="a" * 64,
    )
    release_bundle = access_store.persist_release(
        entry_bundle=first,
        decision_bundle=access_bundle,
        release=release,
    )
    assert release_bundle.release["release_is_two_leg"] is True
    assert set(release_bundle.release["stage_legs"]) == {
        "ExplicitClaimProposal",
        "ExplicitClaimFormulationReview",
    }
    assert (
        release_bundle.release["stage_legs"]["ExplicitClaimFormulationReview"][
            "proposal_artifact_binding_required"
        ]
        is True
    )
    assert len(access["allowlist_overlap_executor_sha256"]) == 1

    snapshot["records"][0]["abstract_text"] = "tampered"
    with pytest.raises(ManagedExplicitClaimError, match="abstract hash drifted"):
        build_managed_explicit_claim_entry(
            task_id=task_id,
            source_control_revision=state.control_revision,
            control_session_id=state.session.control_session_id,
            control_head_event_id=head.event_id,
            control_head_event_sha256=control_event_sha256(head),
            relevance_entry_bundle=relevance_entry,
            relevance_result_bundle=result,
            relevance_result_decision_bundle=decision,
            inner_context=context,
            inner_context_artifact=context_artifact,
            abstract_snapshot=snapshot,
        )
