from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from pca_research_agent.evidence.entry_store import EvidenceEntryBundleStore
from pca_research_agent.evidence.network_decision import (
    EVIDENCE_NETWORK_CONFIRMATIONS,
    EvidenceNetworkDecisionStore,
    build_evidence_network_researcher_decision,
)
from pca_research_agent.evidence.network_release import (
    EvidenceNetworkReleaseError,
    EvidenceNetworkReleaseStore,
    build_evidence_network_execution_release,
)
from tests.unit.test_evidence_entry_store import _approved_pair


def _sources(tmp_path: Path):
    candidate, review = _approved_pair()
    entry = EvidenceEntryBundleStore(tmp_path).persist(
        task_id=candidate.task_id,
        candidate=candidate,
        scientific_review=review,
    )
    decision = build_evidence_network_researcher_decision(
        entry=entry,
        action="APPROVE",
        researcher_id="researcher-local-1",
        decision_reason="Approve only the exact reviewed network request.",
        confirmations={key: True for key in EVIDENCE_NETWORK_CONFIRMATIONS},
        decided_at_utc="2026-08-13T18:00:00+00:00",
    )
    decision_bundle = EvidenceNetworkDecisionStore(tmp_path).persist(
        entry=entry,
        decision=decision,
    )
    return entry, decision_bundle


def _release(
    tmp_path: Path,
    *,
    email: bool = True,
    enable_query_semantic_gate: bool = False,
    maximum_total_count_for_citation: int | None = None,
):
    entry, decision = _sources(tmp_path)
    return build_evidence_network_execution_release(
        entry=entry,
        decision_bundle=decision,
        source_control_revision=7,
        source_control_event_sha256="a" * 64,
        contact_email_configured=email,
        api_key_configured=False,
        enable_query_semantic_gate=enable_query_semantic_gate,
        maximum_total_count_for_citation=maximum_total_count_for_citation,
    )


def test_release_freezes_conservative_network_policy_and_replays(tmp_path: Path) -> None:
    release = _release(tmp_path)
    store = EvidenceNetworkReleaseStore(tmp_path)
    first = store.persist(release)
    second = store.persist(release)
    loaded = store.load(task_id=release.task_id, release_id=release.release_id)

    assert first == second == loaded
    assert release.release_status == "READY_FOR_NETWORK_EXECUTION"
    assert release.network_policy["follow_redirects"] is False
    assert release.network_policy["global_minimum_interval_seconds"] == 0.34
    assert release.network_policy["task_lock_budget_diagnostic_seconds"] == 225.0
    assert release.network_policy["tool_email_registration_status"] == "UNVERIFIED"
    assert release.credential_preflight == {
        "contact_email_configured": True,
        "api_key_configured": False,
    }


def test_release_blocks_before_adapter_when_contact_email_is_missing(tmp_path: Path) -> None:
    release = _release(tmp_path, email=False)
    assert release.release_status == "BLOCKED"
    assert release.blocker_codes == ("NCBI_CONTACT_EMAIL_NOT_CONFIGURED",)


def test_release_rejects_identity_tamper(tmp_path: Path) -> None:
    release = _release(tmp_path)
    forged = replace(release, source_control_event_sha256="b" * 64)
    with pytest.raises(EvidenceNetworkReleaseError, match="identity drifted"):
        EvidenceNetworkReleaseStore(tmp_path).persist(forged)


def test_v0_3_release_freezes_unbounded_result_set_limit(tmp_path: Path) -> None:
    release = _release(
        tmp_path,
        enable_query_semantic_gate=True,
        maximum_total_count_for_citation=20,
    )
    loaded = EvidenceNetworkReleaseStore(tmp_path).persist(release).release

    assert loaded.schema_version == "0.3.0"
    assert loaded.result_set_policy == {
        "schema_version": "0.1.0",
        "maximum_unbounded_total_count": 20,
        "on_exceed": "STOP_BEFORE_CITATION",
        "silent_truncation_allowed": False,
        "query_refinement_predecessor_artifacts": [],
    }


def test_result_set_limit_requires_query_semantic_gate(tmp_path: Path) -> None:
    with pytest.raises(
        EvidenceNetworkReleaseError,
        match="requires the prospective query semantic gate",
    ):
        _release(
            tmp_path,
            maximum_total_count_for_citation=20,
        )
