from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from pca_research_agent.capabilities.registry import CapabilityRegistry
from tests.fixtures.legacy_evidence_registry import (
    SNAPSHOT,
    SNAPSHOT_SHA256,
    SOURCE_COMMIT,
    materialize_legacy_evidence_registry,
)

# Verified from candidate_snapshot.registry_binding in:
# runs/tp53-pfs-evidence-replay-20260811/evidence_plan_scientific_reviews/
# evidence_plan_candidate_1b768f86de0c69d3/evidence_plan_scientific_review_packet.json
# Packet SHA-256: ab9f992d327d5989f7396ccfc5a3d41bb6c2540f9e1eff8cafb5fcb4ad210dfa
SOURCE_REGISTRY_BINDING = {
    "capability_registry_sha256": "43d516b923561580b27c818de4517d21f6035a8e9f91e10a3202268abf65afec",
    "playbook_registry_sha256": "0c8e594e07be39589754cc0075c50e11f84fd1441964bf48c1e7b4ebb2df0bd4",
    "selection_policy_registry_sha256": "2cea512ae1267f623c17be0fb72c641272c1b093f9da094af6351a6b935973cf",
}


def test_frozen_registry_preserves_every_source_byte(tmp_path: Path) -> None:
    root = materialize_legacy_evidence_registry(tmp_path)
    payload = json.loads(SNAPSHOT.read_bytes())
    assert payload["source_commit"] == SOURCE_COMMIT
    assert hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest() == SNAPSHOT_SHA256
    assert len(payload["files"]) == 37
    assert {path.relative_to(root).as_posix() for path in root.rglob("*.json")} == {
        entry["path"] for entry in payload["files"]
    }
    for entry in payload["files"]:
        assert hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


def test_changed_snapshot_is_rejected_before_materialization(tmp_path: Path) -> None:
    snapshot = tmp_path / "changed.json"
    snapshot.write_bytes(SNAPSHOT.read_bytes() + b"\n")
    destination = tmp_path / "registry_root"
    with pytest.raises(ValueError, match="snapshot hash mismatch"):
        materialize_legacy_evidence_registry(destination, snapshot=snapshot)
    assert not destination.exists()


def test_scoped_default_registry_restores_current_authority(tmp_path: Path) -> None:
    previous_cwd = Path.cwd()
    current = CapabilityRegistry()
    root = materialize_legacy_evidence_registry(tmp_path)
    with pytest.MonkeyPatch.context() as scoped:
        scoped.chdir(root)
        historical = CapabilityRegistry()
        assert historical.registry_path == root / "registry" / "capabilities"
        assert historical.registry_sha256 == SOURCE_REGISTRY_BINDING["capability_registry_sha256"]
        assert (
            historical.playbook_registry_sha256
            == SOURCE_REGISTRY_BINDING["playbook_registry_sha256"]
        )
        assert (
            historical.selection_policy_registry_sha256
            == (SOURCE_REGISTRY_BINDING["selection_policy_registry_sha256"])
        )
        assert historical.playbook_registry_sha256 != current.playbook_registry_sha256
    assert Path.cwd() == previous_cwd
    assert CapabilityRegistry().registry_sha256 == current.registry_sha256
