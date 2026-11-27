from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from pca_research_agent.coordinator import ResearchTaskControlStore
from pca_research_agent.evidence.managed_policy import (
    CoordinatorManagedEvidencePolicy,
    CoordinatorManagedEvidencePolicyError,
)
from pca_research_agent.evidence.relevance import RelevanceWorkflowStore
from pca_research_agent.host_bridge import CodexHostBridge


def _managed(root: Path, task_id: str = "managed-evidence-task") -> None:
    ResearchTaskControlStore(root).start_session(
        task_id=task_id,
        raw_request="Study NEPC evidence.",
    )


def test_legacy_task_without_control_directory_is_allowed(tmp_path: Path) -> None:
    CoordinatorManagedEvidencePolicy(tmp_path).assert_direct_access_allowed(
        task_id="legacy-evidence-task",
        artifact_store_root=tmp_path,
    )


def test_managed_and_corrupt_control_records_fail_closed(tmp_path: Path) -> None:
    _managed(tmp_path)
    policy = CoordinatorManagedEvidencePolicy(tmp_path)
    with pytest.raises(
        CoordinatorManagedEvidencePolicyError,
        match="cannot use direct Evidence tools",
    ):
        policy.assert_direct_access_allowed(
            task_id="managed-evidence-task",
            artifact_store_root=tmp_path,
        )

    events = tmp_path / "managed-evidence-task" / "control" / "events.jsonl"
    events.write_bytes(b"corrupt\n")
    with pytest.raises(
        CoordinatorManagedEvidencePolicyError,
        match="invalid control record",
    ):
        policy.assert_direct_access_allowed(
            task_id="managed-evidence-task",
            artifact_store_root=tmp_path,
        )


def test_artifact_and_control_root_mismatch_fails_closed(tmp_path: Path) -> None:
    other = tmp_path / "other-runs"
    other.mkdir()
    with pytest.raises(
        CoordinatorManagedEvidencePolicyError,
        match="roots differ",
    ):
        CoordinatorManagedEvidencePolicy(tmp_path).assert_direct_access_allowed(
            task_id="legacy-evidence-task",
            artifact_store_root=other,
        )


@pytest.mark.parametrize(
    ("method", "arguments"),
    (
        ("search_pubmed", ("NEPC", "managed-evidence-task")),
        ("verify_pubmed_citations", ("managed-evidence-task", "evidence_0123456789abcdef")),
        (
            "prepare_pubmed_relevance_screening",
            (
                "managed-evidence-task",
                "evidence_0123456789abcdef",
                "citation_0123456789abcdef",
                "rqg_1",
                "node_1",
                "What defines NEPC?",
            ),
        ),
        (
            "submit_pubmed_relevance_proposal",
            ("managed-evidence-task", "relevance_0123456789abcdef", {}),
        ),
        (
            "finalize_pubmed_relevance_review",
            ("managed-evidence-task", "relevance_0123456789abcdef", {}),
        ),
    ),
)
def test_host_bridge_direct_evidence_boundaries_reject_managed_task(
    tmp_path: Path,
    method: str,
    arguments: tuple[str, ...],
) -> None:
    _managed(tmp_path)
    bridge = CodexHostBridge(e2n_runs_root=tmp_path)
    with pytest.raises(
        CoordinatorManagedEvidencePolicyError,
        match="cannot use direct Evidence tools",
    ):
        getattr(bridge, method)(*arguments)


def test_unmanaged_caller_cannot_launder_a_managed_snapshot_owner(
    tmp_path: Path,
) -> None:
    _managed(tmp_path, "managed-owner")
    workflow_id = "relevance_0123456789abcdef"
    RelevanceWorkflowStore(tmp_path).write_stage(
        task_id="legacy-caller",
        workflow_id=workflow_id,
        artifact_type="abstract_snapshot",
        payload={
            "schema_version": "1.0.0",
            "workflow_id": workflow_id,
            "task_id": "managed-owner",
            "evidence_manifest_id": "evidence_0123456789abcdef",
            "citation_verification_id": "citation_0123456789abcdef",
            "research_question_graph_id": "rqg_1",
            "research_question_node_id": "node_1",
            "research_question": "What defines NEPC?",
            "source_verified_at_utc": "2026-08-13T00:00:00Z",
            "source_response_sha256": "1" * 64,
            "trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
            "records": [
                {
                    "pmid": "1",
                    "title": "Example",
                    "publication_types": ["Journal Article"],
                    "availability": "PRESENT",
                    "sections": [
                        {"label": None, "nlm_category": None, "text": "Text."}
                    ],
                    "abstract_text": "Text.",
                    "abstract_text_sha256": (
                        "f06dce27b84e18ccb3c7e94a0679c279cd42027da23bcf1e1ca1f94e365ea420"
                    ),
                    "instruction_like_text_detected": False,
                }
            ],
        },
    )

    with pytest.raises(
        CoordinatorManagedEvidencePolicyError,
        match="owner differs",
    ):
        CoordinatorManagedEvidencePolicy(
            tmp_path
        ).assert_relevance_workflow_access_allowed(
            task_id="legacy-caller",
            workflow_id=workflow_id,
            artifact_store_root=tmp_path,
        )


def test_unmanaged_caller_cannot_use_managed_manifest_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "pca_research_agent.evidence.managed_policy.EvidenceArtifactStore."
        "load_evidence_manifest",
        lambda *_args, **_kwargs: SimpleNamespace(
            execution_provenance=SimpleNamespace(
                schema_version="2.0.0",
                control_session_id="control_session_0123456789abcdef",
                source_control_action_intent_event_id="control_event_0123456789abcdef",
            )
        ),
    )
    monkeypatch.setattr(
        "pca_research_agent.evidence.managed_policy.EvidenceArtifactStore."
        "load_citation_manifest",
        lambda *_args, **_kwargs: object(),
    )

    with pytest.raises(
        CoordinatorManagedEvidencePolicyError,
        match="managed Evidence provenance",
    ):
        CoordinatorManagedEvidencePolicy(tmp_path).assert_relevance_prepare_allowed(
            task_id="legacy-caller",
            artifact_store_root=tmp_path,
            evidence_manifest_id="evidence_0123456789abcdef",
            citation_verification_id="citation_0123456789abcdef",
        )
