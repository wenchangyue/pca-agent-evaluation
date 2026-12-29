from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.coordinator import ResearchTaskCoordinator
from pca_research_agent.evidence.relevance_source import (
    RelevanceEntrySourceError,
    verify_relevance_entry_source,
)
from tests.fixtures.non_recipe_registry import legacy_registry_kwargs
from tests.unit.test_citation_verification import (
    _efetch_xml,
    _esearch,
    _esummary,
    _FakeResponse,
)
from tests.unit.test_research_task_coordinator_m4g import (
    _AdapterFactory,
    _decision,
    _m4f_task,
    _semantic_esearch,
)


def _coordinator(
    root: Path,
    *,
    task_id: str,
    semantic_pass: bool = True,
    execute: bool = True,
) -> tuple[ResearchTaskCoordinator, _AdapterFactory]:
    reviewed, adopted = _m4f_task(root, task_id=task_id)
    esearch = _semantic_esearch("111") if semantic_pass else _esearch("111")
    factory = _AdapterFactory(
        [
            _FakeResponse(200, payload=esearch),
            _FakeResponse(200, payload=_esummary("111")),
            _FakeResponse(200, content=_efetch_xml("111")),
        ]
    )
    coordinator = ResearchTaskCoordinator(
        root,
        **legacy_registry_kwargs(root),
        evidence_network_adapter_factory=factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True,
            "api_key_configured": False,
        },
    )
    approved = coordinator.decide_research_task_evidence_network(
        task_id=task_id,
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=reviewed["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )
    if execute:
        release = approved["delegated_state"]["execution_release"]
        coordinator.execute_research_task_evidence_search_citation(
            task_id=task_id,
            expected_control_revision=approved["control_revision"],
            expected_execution_release_sha256=release["release_sha256"],
        )
    return coordinator, factory


def test_source_verifier_projects_exact_current_m4h_chain_read_only(
    tmp_path: Path,
) -> None:
    task_id = "m4i-source-pass"
    _, factory = _coordinator(tmp_path, task_id=task_id)
    files_before = {
        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()
    }

    source = verify_relevance_entry_source(
        runs_root=tmp_path,
        task_id=task_id,
    )

    files_after = {
        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()
    }
    assert files_after == files_before
    assert source.control_state.control_revision == 9
    assert source.research_question == source.research_question_node["question"]
    assert source.search_manifest.returned_count == 1
    assert source.citation_manifest.verified_count == 1
    assert source.citation_manifest.schema_version == "4.0.0"
    assert source.citation_manifest.publication_integrity_status == "CLEAR"
    assert source.citation_manifest.publication_integrity_blocked_count == 0
    assert source.query_semantic_validation.report.status.value == "PASS"
    assert set(source.source_artifacts()) == {
        "control_session",
        "evidence_entry_index",
        "network_decision",
        "network_release",
        "network_attempt_context",
        "network_terminal",
        "search_manifest",
        "query_semantic_report",
        "citation_manifest",
        "research_question_graph",
    }
    assert factory.construction_count == 1
    assert len(factory.client.calls) == 3


def test_source_verifier_rejects_preterminal_network_state(
    tmp_path: Path,
) -> None:
    task_id = "m4i-source-pending"
    _, factory = _coordinator(tmp_path, task_id=task_id, execute=False)

    with pytest.raises(
        RelevanceEntrySourceError,
        match="missing a required bound action",
    ):
        verify_relevance_entry_source(runs_root=tmp_path, task_id=task_id)

    assert factory.construction_count == 0
    assert factory.client.calls == []


def test_source_verifier_rejects_query_semantic_blocked_terminal(
    tmp_path: Path,
) -> None:
    task_id = "m4i-source-semantic-block"
    _, factory = _coordinator(
        tmp_path,
        task_id=task_id,
        semantic_pass=False,
    )

    with pytest.raises(
        RelevanceEntrySourceError,
        match="not a clean prospective terminal",
    ):
        verify_relevance_entry_source(runs_root=tmp_path, task_id=task_id)

    assert factory.construction_count == 1
    assert len(factory.client.calls) == 2
