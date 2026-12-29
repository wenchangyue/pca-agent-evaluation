from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pca_research_agent.coordinator import ResearchTaskCoordinator
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationStore,
    audit_persisted_search_query_semantics,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = PROJECT_ROOT / "runs"
GOLDEN_PATH = (
    PROJECT_ROOT / "tests" / "fixtures" / "m4h_nepc_query_semantic_golden.json"
)
LEGACY_PERMISSIONS_PATH = (
    PROJECT_ROOT / "tests" / "fixtures" / "m4h_nepc_legacy_inspect_permissions.json"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_real_nepc_frozen_legacy_view_is_exact_and_added_permissions_are_closed() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    task_id = str(golden["task_id"])
    run_root = RUNS_ROOT / task_id
    if not run_root.exists():
        pytest.skip("real NEPC evidence-entry pilot run is not present")

    for relative_path, expected_sha256 in golden["legacy_file_sha256"].items():
        assert _sha256(run_root / relative_path) == expected_sha256

    expected_report = golden["retrospective_report"]
    bundle = QuerySemanticValidationStore(RUNS_ROOT).load(
        task_id=task_id,
        validation_id=expected_report["validation_id"],
    )
    assert bundle.report.validation_sha256 == expected_report["validation_sha256"]
    assert bundle.report_artifact["sha256"] == expected_report["artifact_sha256"]
    assert (
        bundle.artifact_index_artifact["sha256"]
        == expected_report["artifact_index_sha256"]
    )
    assert bundle.report.status.value == expected_report["status"]
    assert list(bundle.report.reason_codes) == expected_report["reason_codes"]
    assert list(bundle.report.leaf_results) == expected_report["leaf_results"]
    assert bundle.report.can_proceed_to_citation_verification is False
    assert bundle.report.can_support_managed_relevance_entry is False

    rebuilt = audit_persisted_search_query_semantics(
        runs_root=RUNS_ROOT,
        task_id=task_id,
        attempt_id=golden["attempt_id"],
        generation=golden["generation"],
        validation_mode="RETROSPECTIVE_AUDIT",
    )
    assert rebuilt == bundle

    projection = ResearchTaskCoordinator(RUNS_ROOT).inspect(task_id=task_id)
    legacy_contract = json.loads(LEGACY_PERMISSIONS_PATH.read_text(encoding="utf-8"))
    legacy_keys = legacy_contract["legacy_permission_keys"]
    assert len(legacy_keys) == len(set(legacy_keys)) == 24
    assert set(legacy_keys) <= projection["permissions"].keys()
    added_permissions = projection["permissions"].keys() - set(legacy_keys)
    assert all(projection["permissions"][key] is False for key in added_permissions)
    # Freeze the historical view, not the expanded current inspect response.
    # The original golden bytes/hash and all nine artifact hashes stay unchanged.
    legacy_view = {
        **projection,
        "permissions": {key: projection["permissions"][key] for key in legacy_keys},
    }
    canonical = json.dumps(
        legacy_view,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    expected_inspect = golden["coordinator_inspect"]
    assert len(canonical) == expected_inspect["canonical_byte_size"]
    assert hashlib.sha256(canonical).hexdigest() == expected_inspect["canonical_sha256"]
    assert projection["delegated_state"]["can_proceed_to_relevance_screening"] is (
        expected_inspect["can_proceed_to_relevance_screening"]
    )
