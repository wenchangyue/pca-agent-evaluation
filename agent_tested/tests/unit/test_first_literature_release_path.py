"""Offline M5 request/release rehearsal; never an approval for a live task.

Exercise the production Coordinator rather than directly constructing a release.
Only the HTTP transport and model outputs are synthetic.
"""

from pathlib import Path

import pytest

from pca_research_agent.coordinator import (
    ResearchTaskCoordinator,
    ResearchTaskCoordinatorActionError,
)
from tests.fixtures.non_recipe_registry import legacy_registry_kwargs
from tests.unit.test_citation_verification import _efetch_xml, _esummary, _FakeResponse
from tests.unit.test_research_task_coordinator_m4g import (
    _AdapterFactory,
    _decision,
    _m4f_task,
    _semantic_esearch,
)


@pytest.mark.parametrize("total_count", [19, 20, 21])
def test_m5_release_enforces_untruncated_count_before_citation(
    tmp_path: Path, total_count: int,
) -> None:
    task_id = f"offline-first-release-{total_count}"
    entry, adopted = _m4f_task(
        tmp_path, task_id=task_id, contract_version="m5-0.3.0",
    )
    search = _semantic_esearch("111")
    # Only one PMID is returned: the limit must use total Count, not len(idlist).
    search["esearchresult"]["count"] = str(total_count)
    responses = [
        _FakeResponse(200, payload=search),
        _FakeResponse(200, payload=_esummary("111")),
    ]
    if total_count <= 20:
        responses.append(_FakeResponse(200, content=_efetch_xml("111")))
    factory = _AdapterFactory(responses)
    coordinator = ResearchTaskCoordinator(
        tmp_path,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_adapter_factory=factory,
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True, "api_key_configured": False,
        },
    )
    approved = coordinator.decide_research_task_evidence_network(
        task_id=task_id,
        expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=entry["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )
    assert approved["status"] == "READY_FOR_EVIDENCE_NETWORK_EXECUTION"
    assert factory.construction_count == 0
    release = approved["delegated_state"]["execution_release"]
    with pytest.raises(ResearchTaskCoordinatorActionError):
        coordinator.execute_research_task_evidence_search_citation(
            task_id=task_id,
            expected_control_revision=approved["control_revision"],
            expected_execution_release_sha256="0" * 64,
        )
    assert factory.construction_count == 0
    assert coordinator.inspect(task_id=task_id)["control_revision"] == approved["control_revision"]
    terminal = coordinator.execute_research_task_evidence_search_citation(
        task_id=task_id,
        expected_control_revision=approved["control_revision"],
        expected_execution_release_sha256=release["release_sha256"],
    )
    result = terminal["delegated_state"]["terminal"]
    assert result["terminal_class"] == (
        "SEARCH_CITATION_COMPLETE" if total_count <= 20
        else "SEARCH_RESULT_SET_LIMIT_BLOCKED"
    )
    assert result["request_count"] == (3 if total_count <= 20 else 2)
    assert len(factory.client.calls) == result["request_count"]
    assert factory.construction_count == 1
    if total_count > 20:
        assert result["citation_manifest_artifact"] is None
    assert not terminal["delegated_state"]["can_proceed_to_relevance_screening"]
    replay = coordinator.execute_research_task_evidence_search_citation(
        task_id=task_id,
        expected_control_revision=terminal["control_revision"],
        expected_execution_release_sha256=release["release_sha256"],
    )
    assert replay == terminal
    assert factory.construction_count == 1
    assert len(factory.client.calls) == result["request_count"]


@pytest.mark.parametrize("publication_type", ["Retracted Publication", "Retraction of Publication"])
def test_m5_integrity_block_cannot_be_bypassed_by_preparing_relevance(
    tmp_path: Path, publication_type: str,
) -> None:
    task_id = "offline-first-release-integrity"
    entry, adopted = _m4f_task(
        tmp_path, task_id=task_id, contract_version="m5-0.3.0",
    )
    factory = _AdapterFactory([
        _FakeResponse(200, payload=_semantic_esearch("111")),
        _FakeResponse(200, payload=_esummary("111")),
        _FakeResponse(200, content=_efetch_xml("111", publication_types=(publication_type,))),
    ])
    coordinator = ResearchTaskCoordinator(
        tmp_path, evidence_network_adapter_factory=factory,
        **legacy_registry_kwargs(tmp_path),
        evidence_network_credential_status=lambda: {
            "contact_email_configured": True, "api_key_configured": False,
        },
    )
    approved = coordinator.decide_research_task_evidence_network(
        task_id=task_id, expected_control_revision=adopted["control_revision"],
        evidence_entry_bundle_id=entry["evidence_entry_bundle_id"],
        researcher_decision=_decision("APPROVE"),
    )
    terminal = coordinator.execute_research_task_evidence_search_citation(
        task_id=task_id, expected_control_revision=approved["control_revision"],
        expected_execution_release_sha256=(
            approved["delegated_state"]["execution_release"]["release_sha256"]
        ),
    )
    assert not terminal["delegated_state"]["can_proceed_to_relevance_screening"]
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(ResearchTaskCoordinatorActionError):
        coordinator.prepare_research_task_relevance_entry(task_id=task_id)
    after = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert after == before
    assert len(factory.client.calls) == 3
    assert factory.construction_count == 1
