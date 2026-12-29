from __future__ import annotations

from pathlib import Path

import pytest

from pca_research_agent.evidence.managed_explicit_claim_policy import (
    CoordinatorManagedClaimLineagePolicy,
    CoordinatorManagedClaimLineagePolicyError,
)
from pca_research_agent.host_bridge import CodexHostBridge
from tests.unit.test_claim_direction_screening import _approved_relevance
from tests.unit.test_managed_explicit_claim import _accepted_source


def test_public_explicit_claim_prepare_rejects_managed_m4i_source_before_write(
    tmp_path: Path,
) -> None:
    task_id = "m4j-public-boundary"
    _, _, _, result, _ = _accepted_source(tmp_path, task_id)
    payload = result.bundle

    with pytest.raises(
        CoordinatorManagedClaimLineagePolicyError,
        match="cannot use public direct tools",
    ):
        CodexHostBridge(e2n_runs_root=tmp_path).prepare_pubmed_explicit_claim_binding(
            task_id,
            str(payload["relevance_workflow_id"]),
            str(payload["screening_id"]),
        )

    direct_workflows = list(
        (tmp_path / task_id / "workflows").glob("claim_binding_*/explicit_claim_context.json")
    )
    assert direct_workflows == []
    copied_reference = {
        **result.bundle["screening_manifest_artifact"],
        "relative_path": (
            "different-caller/workflows/relevance_0000000000000000/final/"
            "screening_0000000000000000/relevance_screening_manifest.json"
        ),
    }

    with pytest.raises(
        CoordinatorManagedClaimLineagePolicyError,
        match="cannot use public direct tools",
    ):
        CoordinatorManagedClaimLineagePolicy(tmp_path)._assert_sources_unmanaged(
            (copied_reference,)
        )


def test_unmanaged_legacy_source_remains_available_through_public_bridge(
    tmp_path: Path,
) -> None:
    task_id = "legacy-public-claim"
    relevance_workflow_id, screening_id = _approved_relevance(
        tmp_path,
        task_id=task_id,
    )

    prepared = CodexHostBridge(e2n_runs_root=tmp_path).prepare_pubmed_explicit_claim_binding(
        task_id,
        relevance_workflow_id,
        screening_id,
    )

    assert prepared["status"] == "EXPLICIT_CLAIM_PROPOSAL_REQUIRED"
