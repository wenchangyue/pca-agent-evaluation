"""Real failed-review fixture: portable, hash-pinned and never promoted."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pca_research_agent.coordinator.store import ResearchTaskControlStoreError
from pca_research_agent.evidence.claim_direction_import_preflight import (
    ClaimDirectionImportPreflightError,
    inspect_failed_claim_direction_source,
)

PROJECT = Path(__file__).resolve().parents[2]
FIXTURE = PROJECT / "tests/fixtures/claim_direction_failed_review_20260813"
TASK = "nepc-definition-query-semantic-pilot-20260813"


def _hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def source(tmp_path):
    expected = json.loads((FIXTURE / "manifest.json").read_text())["files"]
    assert _hashes(FIXTURE / "source") == expected
    root = tmp_path / "runs"
    shutil.copytree(FIXTURE / "source", root)
    root.chmod(0o700)
    for path in root.rglob("*"):
        path.chmod(0o700 if path.is_dir() else 0o600)
    assert _hashes(root) == expected
    return root


def test_real_source_preserves_provenance_and_zero_coverage_credit(source):
    before = _hashes(source)
    result = inspect_failed_claim_direction_source(source, TASK)
    assert _hashes(source) == before
    assert result["status"] == "PENDING_REAL_CLAIM_DIRECTION"
    assert result["observed_pair_count"] == 130
    assert result["observed_inner_workflow_count"] == 10
    assert len(result["verified_reference_sha256"]) == 35
    assert result["proposal_attempt_id"] != result["review_attempt_id"]
    proposal = json.loads((source / result["proposal_artifact"]["relative_path"]).read_text())
    assert result["proposal_model_provenance"] == proposal["proposal_model_provenance"]
    assert result["proposal_host_assertion"] == proposal["proposal_host_assertion"]
    assert not any(result["permissions"].values())
    assert not result["current_registry_admission_verified"]
    assert not result["approved_happy_path_available"]
    assert result["coverage_accounting"] == {
        "admitted_result_count": 0, "credited_work_node_ids": [], "credited_delivery_keys": [],
        "native_coverage_modified": False, "blocker": "PENDING_REAL_CLAIM_DIRECTION",
    }
    assert not list(source.rglob("*coverage*"))
    assert not list(source.rglob("*claim_ledger*"))


@pytest.mark.parametrize("damage", ["bytes", "symlink", "hardlink", "parent_symlink"])
def test_real_source_faults_fail_closed_without_repair(source, tmp_path, damage):
    path = next(source.rglob("claim_direction_failure_terminal_*.json"))
    content = path.read_bytes()
    outside = tmp_path / "outside.json"
    outside.write_bytes(content)
    outside.chmod(0o600)
    if damage == "bytes":
        path.write_bytes(content + b" ")
    elif damage == "parent_symlink":
        directory = path.parent
        moved = tmp_path / "moved"
        directory.rename(moved)
        directory.symlink_to(moved, target_is_directory=True)
    else:
        path.unlink()
        if damage == "symlink":
            path.symlink_to(outside)
        else:
            os.link(outside, path)
    before = _hashes(source)
    # The native control verifier can reject before the preflight's own reader.
    with pytest.raises((ClaimDirectionImportPreflightError, ResearchTaskControlStoreError)):
        inspect_failed_claim_direction_source(source, TASK)
    assert _hashes(source) == before
    assert outside.read_bytes() == content


def test_cli_exit_zero_is_audit_only_not_admission(source):
    before = _hashes(source)
    command = [sys.executable, str(PROJECT / "scripts/check_claim_direction_import_readiness.py"),
               "--runs-root", str(source), "--task-id", TASK]
    process = subprocess.run(command, text=True, capture_output=True, check=False)
    assert process.returncode == 0, process.stderr
    result = json.loads(process.stdout)
    assert result["status"] == "PENDING_REAL_CLAIM_DIRECTION"
    assert not any(result["permissions"].values())
    assert _hashes(source) == before


def test_cli_rejects_corrupted_source_with_no_import(source):
    path = next(source.rglob("claim_direction_failure_terminal_*.json"))
    path.write_bytes(path.read_bytes() + b" ")
    before = _hashes(source)
    process = subprocess.run(
        [sys.executable, str(PROJECT / "scripts/check_claim_direction_import_readiness.py"),
         "--runs-root", str(source), "--task-id", TASK],
        text=True, capture_output=True, check=False,
    )
    assert process.returncode == 2
    result = json.loads(process.stdout)
    assert result["status"] == "BLOCKED_INVALID_SOURCE"
    assert result["scientific_result_imported"] is False
    assert _hashes(source) == before
